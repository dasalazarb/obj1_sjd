#!/usr/bin/env python3
"""ITEM 1.4 — Baseline by subpopulation Pop1 / Pop2 / Pop3.

Classifies longitudinal visits using observed ESSDAI/ESSPRI rules only,
summarizes the baseline classifiable cohort by Pop1/Pop2/Pop3, and creates a swimmer plot for
longitudinal feasibility review. Outputs are written under the repository's
standard Block A output folders from ``common.py`` when available.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import common  # noqa: E402
from src._internal.block_A._01_pop_distribution.classification import (
    classify_pop,
    compute_esspri_from_components,
    DISPLAY,
    ESSDAI_TOTAL_CANDIDATES,
    ESSPRI_COMPONENTS,
    ESSPRI_OBSERVED_COMPONENTS,
    first_nonmissing,
    is_missing,
    label_visit,
    MISSING_STRINGS,
    MISSINGNESS_MARKERS,
    MISSINGNESS_ORDER,
    numeric_from_first_number,
    q,
    unclassifiable_reason,
    visit_missingness_label,
)
from src._internal.block_A._01_pop_distribution.datasets import (
    AGE_CANDIDATES,
    build_baseline_dataset,
    build_longitudinal_pop_dataset,
    CODEBOOK_COLUMN,
    codebook_columns,
    load_codebook,
    load_data,
    normalize_visit_level_dtypes,
    PATIENT_ID_COL,
    PROTOCOL_CANDIDATES,
    RACE_CANDIDATES,
    select_first_available,
    SEX_CANDIDATES,
    validate_columns,
)
from src._internal.block_A._01_pop_distribution.figures import make_pop_swimmer_plot, POP_COLORS
from src._internal.block_A._01_pop_distribution.qc import (
    build_by_visit_qc,
    describe_baseline_unclassifiable,
    describe_visit_unclassifiable,
)
from src._internal.block_A._01_pop_distribution.summaries import (
    distribution_by_visit,
    fmt_median_iqr,
    fmt_median_iqr_range,
    normalize_sex,
    POP_ORDER,
    run_stat_tests,
    summarize_table1_by_pop,
)
DEFAULT_INPUT = Path(common.CLINICAL_VISIT_SPINE_PARQUET)


def _common_path(name: str, fallback: Path) -> Path:
    return Path(getattr(common, name, fallback))


OUTPUTS_DIR = _common_path("OUTPUTS_DIR", PROJECT_ROOT / "outputs")
TABLES_DIR = _common_path("TABLES_DIR", OUTPUTS_DIR / "tables")
FIGURES_DIR = _common_path("FIGURES_DIR", OUTPUTS_DIR / "figures")
BLOCKA_TABLES_DIR = _common_path("BLOCKA_TABLES_DIR", TABLES_DIR / "block_A") / "01_pop_distribution"
BLOCKA_FIGURES_DIR = _common_path("BLOCKA_FIGURES_DIR", FIGURES_DIR / "block_A") / "01_pop_distribution"
BLOCKA_QC_DIR = OUTPUTS_DIR / "qc" / "block_A" / "01_pop_distribution"
INTERMEDIATE_DIR = _common_path("INTERMEDIATE_DATA_DIR", PROJECT_ROOT / "data" / "intermediate") / "01_pop_distribution"
DEFAULT_CODEBOOK = Path(getattr(common, "DEFAULT_CODEBOOK", PROJECT_ROOT / "metadata" / "Consolidated_Codebook_all_columns.xlsx"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ITEM 1.4 Pop1/Pop2/Pop3 baseline and longitudinal outputs.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--codebook", type=Path, default=DEFAULT_CODEBOOK)
    return parser.parse_args()


def write_parquet_with_csv(df: pd.DataFrame, parquet_path: Path) -> None:
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    normalize_visit_level_dtypes(df).to_parquet(parquet_path, index=False)
    df.to_csv(parquet_path.with_suffix(".csv"), index=False)

def write_outputs(
    table1: pd.DataFrame,
    longitudinal: pd.DataFrame,
    baseline: pd.DataFrame,
    baseline_unclassifiable: pd.DataFrame,
    distribution_visit: pd.DataFrame,
    visit_unclassifiable_counts: pd.DataFrame,
    visit_unclassifiable_rows: pd.DataFrame,
    by_visit_qc: dict,
    qc: dict,
    claim: str,
) -> None:
    BLOCKA_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    BLOCKA_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    BLOCKA_QC_DIR.mkdir(parents=True, exist_ok=True)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    write_parquet_with_csv(longitudinal, INTERMEDIATE_DIR / "01_visit_level_classification.parquet")
    write_parquet_with_csv(baseline, INTERMEDIATE_DIR / "01_baseline_classification.parquet")
    pop_baseline = longitudinal.loc[longitudinal["is_pop_baseline"]].copy()
    write_parquet_with_csv(pop_baseline, INTERMEDIATE_DIR / "01_pop_baseline_classification.parquet")
    discrepancy_columns = [
        "patient_id", "clinical_baseline_episode_id", "clinical_baseline_date",
        "clinical_baseline_pop_status", "clinical_baseline_pop_status_detailed",
        "pop_baseline_episode_id", "pop_baseline_date", "pop_baseline_status",
    ]
    discrepancy = longitudinal.sort_values(["patient_id", "clinical_anchor_date", "clinical_episode_id"]).drop_duplicates("patient_id")[discrepancy_columns].copy()
    discrepancy["same_episode"] = discrepancy["clinical_baseline_episode_id"].eq(discrepancy["pop_baseline_episode_id"]) & discrepancy["pop_baseline_episode_id"].notna()
    discrepancy["days_between_clinical_and_pop_baseline"] = (pd.to_datetime(discrepancy["pop_baseline_date"]) - pd.to_datetime(discrepancy["clinical_baseline_date"])).dt.days
    discrepancy.to_csv(BLOCKA_QC_DIR / "01_clinical_vs_pop_baseline.csv", index=False)
    detailed_counts = longitudinal["pop_status_detailed"].value_counts()
    clinical_status = discrepancy["clinical_baseline_pop_status"]
    migration_qc = {
        "n_patients": int(longitudinal["patient_id"].nunique()),
        "n_clinical_visits_input": int(qc["n_input_rows"]),
        "n_clinical_visits_output": int(len(longitudinal)),
        "n_unique_clinical_episode_ids": int(longitudinal["clinical_episode_id"].nunique()),
        "n_duplicate_patient_episode_ids": int(longitudinal.duplicated(["patient_id", "clinical_episode_id"]).sum()),
        "n_essdai_available": int(longitudinal["essdai_total"].notna().sum()),
        "n_esspri_dryness_available": int(longitudinal["esspri_dryness_observed"].notna().sum()),
        "n_esspri_fatigue_available": int(longitudinal["esspri_fatigue_observed"].notna().sum()),
        "n_esspri_pain_available": int(longitudinal["esspri_pain_observed"].notna().sum()),
        "n_esspri_complete": int(longitudinal["esspri_total_observed"].notna().sum()),
        "n_pop1": int(detailed_counts.get("Pop1", 0)), "n_pop2": int(detailed_counts.get("Pop2", 0)), "n_pop3": int(detailed_counts.get("Pop3", 0)),
        "n_unclassified_low_essdai_missing_esspri": int(detailed_counts.get("Unclassified_low_ESSDAI_missing_ESSPRI", 0)),
        "n_unclassified_missing_essdai": int(detailed_counts.get("Unclassified_missing_ESSDAI", 0)),
        "n_patients_with_clinical_baseline": int(discrepancy["clinical_baseline_episode_id"].notna().sum()),
        "n_patients_with_classifiable_clinical_baseline": int(clinical_status.isin(["Pop1", "Pop2", "Pop3"]).sum()),
        "n_patients_with_unclassifiable_clinical_baseline": int(clinical_status.eq("Unclassifiable").sum()),
        "n_patients_with_pop_baseline": int(discrepancy["pop_baseline_episode_id"].notna().sum()),
        "n_patients_without_pop_baseline": int(discrepancy["pop_baseline_episode_id"].isna().sum()),
        "n_patients_clinical_baseline_equals_pop_baseline": int(discrepancy["same_episode"].sum()),
        "n_patients_clinical_baseline_differs_from_pop_baseline": int((discrepancy["pop_baseline_episode_id"].notna() & ~discrepancy["same_episode"]).sum()),
        "n_invalid_essdai": int(qc.get("n_invalid_essdai", 0)),
        "n_invalid_esspri_components": int(qc.get("n_invalid_esspri_components", 0)),
    }
    pd.DataFrame([migration_qc]).to_csv(BLOCKA_QC_DIR / "01_pop_migration_qc.csv", index=False)
    with (BLOCKA_QC_DIR / "01_pop_migration_qc.json").open("w", encoding="utf-8") as f:
        json.dump(migration_qc, f, indent=2)
    table1.to_csv(BLOCKA_TABLES_DIR / "01_table1_by_pop.csv", index=False)
    longitudinal[["patient_id", "visit_id", "visit_date", "observed_baseline_date", "time_since_observed_baseline_days", "time_since_observed_baseline_years", "baseline_date", "event_date", "visit_date_clean", "visit_number", "baseline_pop_status", "baseline_pop_status_display", "time_since_baseline_days", "time_since_baseline_years", "time_years", "essdai_total", "esspri_total", "pop_status", "pop_status_display", "row_date_original", "row_date_min", "row_date_max"]].to_csv(BLOCKA_TABLES_DIR / "01_pop_longitudinal_status.csv", index=False)
    counts = longitudinal.groupby(["pop_status"]).size().reindex(POP_ORDER, fill_value=0).rename("n_visits").reset_index()
    baseline_counts = baseline["pop_status"].value_counts().reindex(POP_ORDER, fill_value=0).rename_axis("pop_status").reset_index(name="n_baseline_patients")
    baseline_unclassifiable.to_csv(BLOCKA_TABLES_DIR / "01_pop_unclassifiable_baseline_essdai_esspri_status.csv", index=False)
    (
        baseline_unclassifiable["unclassifiable_reason"]
        .value_counts()
        .rename_axis("unclassifiable_reason")
        .reset_index(name="n_baseline_patients")
        .to_csv(BLOCKA_TABLES_DIR / "01_pop_unclassifiable_baseline_reason_counts.csv", index=False)
    )
    counts.merge(baseline_counts, on="pop_status", how="outer").to_csv(BLOCKA_TABLES_DIR / "01_pop_distribution_counts.csv", index=False)
    distribution_visit.to_csv(BLOCKA_TABLES_DIR / "01_pop_distribution_by_visit.csv", index=False)
    visit_unclassifiable_counts.to_csv(BLOCKA_TABLES_DIR / "01_pop_unclassifiable_reason_counts_by_visit.csv", index=False)
    write_parquet_with_csv(visit_unclassifiable_rows, INTERMEDIATE_DIR / "01_unclassifiable_reasons_visit_level.parquet")
    (BLOCKA_TABLES_DIR / "01_pop_distribution_claim.txt").write_text(claim + "\n", encoding="utf-8")
    with (BLOCKA_QC_DIR / "01_pop_distribution_qc.json").open("w", encoding="utf-8") as f:
        json.dump(qc, f, indent=2, default=str)
    with (BLOCKA_QC_DIR / "01_pop_distribution_by_visit_qc.json").open("w", encoding="utf-8") as f:
        json.dump(by_visit_qc, f, indent=2, default=str)


def main() -> None:
    args = parse_args()
    df = load_data(args.input)
    codebook = load_codebook(args.codebook)
    selected = validate_columns(df)
    longitudinal, row_qc, warnings = build_longitudinal_pop_dataset(df, codebook)
    baseline = build_baseline_dataset(longitudinal)
    table1, selected_demo = summarize_table1_by_pop(baseline, codebook, warnings)
    baseline_unclassifiable = describe_baseline_unclassifiable(baseline)
    outside = make_pop_swimmer_plot(longitudinal, baseline, BLOCKA_FIGURES_DIR / "02_pop_distribution_plot.pdf", warnings)
    distribution_visit = distribution_by_visit(longitudinal)
    visit_unclassifiable_counts, visit_unclassifiable_rows = describe_visit_unclassifiable(longitudinal)
    n_total_patients = int(baseline["patient_id"].nunique())
    baseline_counts = baseline["pop_status"].value_counts().reindex(POP_ORDER, fill_value=0)
    n_classifiable = int(baseline_counts[["Pop1", "Pop2", "Pop3"]].sum())
    if int(baseline_counts["Pop1"] + baseline_counts["Pop2"] + baseline_counts["Pop3"]) != n_classifiable:
        raise AssertionError("Pop1 + Pop2 + Pop3 does not equal n_classifiable_baseline")
    pct = {pop: (100 * int(baseline_counts[pop]) / n_classifiable if n_classifiable else 0.0) for pop in ["Pop1", "Pop2", "Pop3"]}
    claim = (
        f"At baseline, {pct['Pop1']:.1f}% of classifiable patients were classified as Pop 1 (ESSDAI ≥5), "
        f"{pct['Pop2']:.1f}% as Pop 2 (ESSDAI <5 and ESSPRI ≥5), and "
        f"{pct['Pop3']:.1f}% as Pop 3 (ESSDAI <5 and ESSPRI <5). "
        f"{int(baseline_counts['Unclassifiable'])} patients were unclassifiable at baseline because of missing ESSDAI/ESSPRI components."
    )
    qc = {
        "n_total_rows": int(len(df)),
        "n_total_patients": n_total_patients,
        "n_patients_classifiable_baseline": n_classifiable,
        "n_pop1_baseline": int(baseline_counts["Pop1"]),
        "n_pop2_baseline": int(baseline_counts["Pop2"]),
        "n_pop3_baseline": int(baseline_counts["Pop3"]),
        "n_unclassifiable_baseline": int(baseline_counts["Unclassifiable"]),
        "unclassifiable_baseline_reason_counts": baseline_unclassifiable["unclassifiable_reason"]
        .value_counts()
        .to_dict(),
        "pct_pop1": pct["Pop1"],
        "pct_pop2": pct["Pop2"],
        "pct_pop3": pct["Pop3"],
        "pct_unclassifiable_baseline": (100 * int(baseline_counts["Unclassifiable"]) / n_total_patients if n_total_patients else 0.0),
        "selected_essdai_columns": selected["essdai"],
        "selected_esspri_component_columns": selected["esspri"],
        "missing_esspri_component_columns": selected.get("missing_esspri", []),
        **selected_demo,
        **row_qc,
        "n_plot_points_outside_xlim": outside,
        "warnings": warnings,
        "manuscript_claim": claim,
    }
    by_visit_qc = build_by_visit_qc(longitudinal, outside, warnings)
    write_outputs(
        table1,
        longitudinal,
        baseline,
        baseline_unclassifiable,
        distribution_visit,
        visit_unclassifiable_counts,
        visit_unclassifiable_rows,
        by_visit_qc,
        qc,
        claim,
    )
    print(claim)


if __name__ == "__main__":
    main()
