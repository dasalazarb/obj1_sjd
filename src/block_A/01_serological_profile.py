#!/usr/bin/env python3
"""Build the canonical patient/clinical-episode laboratory layer.

All clinical semantics and episode matching come from EDA steps 20 and 20b.
This module selects among already-matched observations; it never reads raw
BTRIS data, reconstructs visits, invents clinical thresholds, or imputes labs.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from time import perf_counter
import resource
from datetime import datetime
from pathlib import Path

import numpy as np
from typing import NamedTuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import common  # noqa: E402
from src._internal.block_A._01_serological_profile._serology_longitudinal_plots import run_longitudinal_pipeline  # noqa: E402

LOG = logging.getLogger(__name__)
from src._internal.block_A._01_serological_profile.datasets import build_wide, merge_baseline
from src._internal.block_A._01_serological_profile.figures import (
    build_slide_selection_qc,
    export_slide_priority_figures,
    FIGURE_PATH_COLUMNS,
    SLIDE_LAB_IDS,
)
from src._internal.block_A._01_serological_profile.harmonization import (
    ABNORMAL,
    CANONICAL_UNIT_MAP,
    classify_result_rows,
    _comparable_unit,
    harmonize_selected_units,
    HIGH,
    INVALID_MAPPING,
    INVALID_RESULT_TOKENS,
    _is_invalid_nonresult,
    _is_invalid_result_token,
    LOW,
    METHOD_DEPENDENT_ANALYTES,
    NEGATIVE,
    NORMAL,
    _normal_unit,
    _normalize_result_token,
    POSITIVE,
    _reference_status,
    _text,
    UNIT_ALIASES,
    UNIT_CONVERSIONS,
    _value_type,
)
from src._internal.block_A._01_serological_profile.outputs import write_episode_artifacts
from src._internal.block_A._01_serological_profile.qc import (
    _detail, build_invalid_result_tokens_qc, write_lab_coverage, write_unit_qc,
)
from src._internal.block_A._01_serological_profile.schema import (
    ANALYTE_KEY,
    BASELINE_FEATURES,
    _bool,
    _coerce_analyte_output_schema,
    _coerce_wide_output_schema,
    _column,
    KEY,
    LEGACY_QC_DETAIL,
    MATCH_KEY,
    _normalize_patient_id,
    _object_dtype_columns,
    QC_DETAIL,
    _slug,
    WIDE_SPINE_COLUMNS,
)
from src._internal.block_A._01_serological_profile.selection import (
    _add_lab_id,
    _deduplicate,
    eligible_matched_labs,
    _logical_id,
    _mapping_valid,
    select_episode_analytes,
    _semantic_signature,
    _signature,
)
from src._internal.block_A._01_serological_profile.serology_history import (
    derive_serology_history,
    _hla_consensus,
    _status_is_positive,
)
from src._internal.block_A._01_serological_profile.summaries import write_table1
DEFAULT_LABS = Path(
    "/data/salazarda/data/eda_sjd/data_analytic/BTRIS/20_btris_lab_records_long.parquet"
)
DEFAULT_BASELINE = Path(
    "/data/salazarda/data/eda_sjd/data_analytic/BTRIS/20b_baseline_labs_patient_level.parquet"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labs-long", type=Path, default=DEFAULT_LABS)
    parser.add_argument("--baseline-labs", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--all-spine", type=Path, default=common.EPISODE_SPINE_PARQUET)
    parser.add_argument(
        "--spine", type=Path, default=common.CLINICAL_VISIT_SPINE_PARQUET
    )
    parser.add_argument(
        "--analyte-output",
        type=Path,
        default=common.BLOCKA_INTERMEDIATE_DATA_DIR
        / "01_serological_profile"
        / "01_labs_episode_analyte_level.parquet",
    )
    parser.add_argument(
        "--wide-output",
        type=Path,
        default=common.BLOCKA_INTERMEDIATE_DATA_DIR / "01_serological_profile" / "01_labs_episode_wide.parquet",
    )
    parser.add_argument(
        "--serology-output",
        type=Path,
        default=common.BLOCKA_INTERMEDIATE_DATA_DIR
        / "01_serological_profile"
        / "01_serology_episode_level.parquet",
    )
    plots = parser.add_mutually_exclusive_group()
    plots.add_argument(
        "--make-longitudinal-plots",
        dest="make_longitudinal_plots",
        action="store_true",
    )
    plots.add_argument(
        "--skip-longitudinal-plots",
        dest="make_longitudinal_plots",
        action="store_false",
    )
    parser.set_defaults(make_longitudinal_plots=True)
    parser.add_argument("--plot-dpi", type=int, default=220)
    parser.add_argument("--plot-bootstrap-reps", type=int, default=500)
    parser.add_argument("--plot-min-repeats-per-group", type=int, default=10)
    parser.add_argument("--plot-include-time-facets", action="store_true")
    parser.add_argument("--plot-max-patients-per-lab", type=int)
    parser.add_argument(
        "--plot-labs", help="Comma-separated lab_id values for debugging"
    )
    parser.add_argument(
        "--plot-figures-dir", type=Path,
        default=common.OUTPUTS_DIR / "figures" / "block_A" / "01_serological_profile",
    )
    parser.add_argument("--plot-seed", type=int, default=42)
    return parser.parse_args(argv)


class EpisodeFeatures(NamedTuple):
    """Computed serology products and the evidence used by the existing QC."""
    wide: pd.DataFrame
    selected_all: pd.DataFrame
    all_spine: pd.DataFrame
    clinical_spine: pd.DataFrame
    labs: pd.DataFrame
    baseline: pd.DataFrame
    usable_all: pd.DataFrame
    usable_clinical: pd.DataFrame
    identifiable_usable: pd.DataFrame
    selected_clinical: pd.DataFrame
    patient_crosswalk: pd.DataFrame
    crosswalk_qc: pd.DataFrame
    obj1_by_normalized: pd.Series
    mapped: pd.Series
    matched: pd.Series
    ambiguous: pd.Series
    eligible: pd.Series
    normalization_collisions: int
    n_lab_rows_excluded_outside_authoritative_cohort: int
    rows_resolved_by_normalization: int
    unresolved_lab_rows: int
    missing_keys: pd.MultiIndex
    extra_keys: pd.MultiIndex
    future_violations: int
    conflict_record_ids: set[int]


def compute_episode_features(
    all_spine: pd.DataFrame, clinical_spine: pd.DataFrame, labs: pd.DataFrame, baseline: pd.DataFrame,
) -> EpisodeFeatures:
    """Derive the Step 10 inputs without writing any files."""
    all_spine, clinical_spine, labs, baseline = (
        frame.copy() for frame in (all_spine, clinical_spine, labs, baseline)
    )
    labs = _add_lab_id(labs)
    labs["_lab_record_id"] = pd.RangeIndex(start=0, stop=len(labs), step=1)
    if labs["_lab_record_id"].duplicated().any():
        raise AssertionError("Duplicate _lab_record_id")
    required_spine = set(KEY + ["clinical_anchor_date"])
    required_labs = {
        "patient_id",
        "canonical_analyte",
        "order_name_original",
        "cluster_name_original",
        "semantic_mapping_status",
        "result_valid_for_analysis",
        "matched_clinical_episode_id",
        "episode_match_ambiguous",
        "lab_date",
        "days_from_clinical_anchor",
    }
    for name, frame in (
        ("All-episode spine", all_spine),
        ("Clinical spine", clinical_spine),
    ):
        if required_spine - set(frame):
            raise ValueError(
                f"{name} missing required columns: "
                f"{sorted(required_spine - set(frame))}"
            )
    if required_labs - set(labs):
        raise ValueError(
            f"Labs missing required columns: {sorted(required_labs - set(labs))}"
        )
    for frame in (all_spine, clinical_spine, labs, baseline):
        frame["_patient_id_match"] = _normalize_patient_id(frame["patient_id"])

    patient_crosswalk = all_spine[["patient_id", "_patient_id_match"]].drop_duplicates()
    collision_counts = patient_crosswalk.groupby("_patient_id_match")[
        "patient_id"
    ].nunique()
    normalization_collisions = int(collision_counts.gt(1).sum())
    if normalization_collisions:
        raise AssertionError(
            "Patient-ID normalization creates collisions in authoritative spine"
        )
    if all_spine.duplicated(KEY).any():
        raise AssertionError(
            "Duplicate patient_id + clinical_episode_id in all-episode spine"
        )
    if clinical_spine.duplicated(KEY).any():
        raise AssertionError(
            "Duplicate patient_id + clinical_episode_id in clinical spine"
        )
    if (
        "clinical_visit" in clinical_spine
        and not _bool(clinical_spine["clinical_visit"]).all()
    ):
        raise AssertionError("Clinical spine contains clinical_visit != True")
    labs["lab_date"] = pd.to_datetime(labs.lab_date, errors="coerce")
    mapped = labs.canonical_analyte.notna() & _mapping_valid(labs)
    matched = labs.matched_clinical_episode_id.notna()
    ambiguous = _bool(labs.episode_match_ambiguous)
    eligible = eligible_matched_labs(labs)
    usable_all = labs[eligible].copy()
    usable_all["clinical_episode_id"] = usable_all.matched_clinical_episode_id

    # BTRIS was matched against the broader eda_sjd spine.  Patients removed
    # from the final obj1_sjd cohort are therefore expected here and must not
    # be treated as broken episode references.  For patients retained in the
    # authoritative spine, however, every matched episode must still resolve.
    authoritative_patient_ids = set(
        all_spine["_patient_id_match"].dropna().unique()
    )
    lab_rows_outside_authoritative_cohort = ~usable_all[
        "_patient_id_match"
    ].isin(authoritative_patient_ids)
    n_lab_rows_excluded_outside_authoritative_cohort = int(
        lab_rows_outside_authoritative_cohort.sum()
    )
    usable_all = usable_all.loc[~lab_rows_outside_authoritative_cohort].copy()

    all_spine_match_keys = pd.MultiIndex.from_frame(all_spine[MATCH_KEY])
    usable_all_match_keys = pd.MultiIndex.from_frame(usable_all[MATCH_KEY])
    resolved_lab_rows = usable_all_match_keys.isin(all_spine_match_keys)
    unresolved_lab_rows = int((~resolved_lab_rows).sum())
    if unresolved_lab_rows:
        raise AssertionError(
            "Matched lab episode is absent from authoritative all-episode spine "
            "after patient-ID normalization"
        )
    raw_spine_keys = pd.MultiIndex.from_frame(all_spine[KEY])
    raw_usable_keys = pd.MultiIndex.from_frame(usable_all[KEY])
    rows_resolved_by_normalization = int(
        (resolved_lab_rows & ~raw_usable_keys.isin(raw_spine_keys)).sum()
    )

    obj1_by_normalized = patient_crosswalk.set_index("_patient_id_match")["patient_id"]
    lab_patient_groups = labs.groupby("_patient_id_match", dropna=False)
    crosswalk_qc = lab_patient_groups.agg(
        patient_id_eda=("patient_id", "first"),
        n_lab_records=("patient_id", "size"),
    ).reset_index()
    matched_episode_counts = (
        usable_all.groupby("_patient_id_match")["clinical_episode_id"]
        .nunique()
        .rename("n_matched_episodes")
    )
    crosswalk_qc["patient_id_obj1"] = crosswalk_qc["_patient_id_match"].map(
        obj1_by_normalized
    )
    crosswalk_qc = crosswalk_qc.join(matched_episode_counts, on="_patient_id_match")
    crosswalk_qc["n_matched_episodes"] = (
        crosswalk_qc["n_matched_episodes"].fillna(0).astype(int)
    )
    crosswalk_qc = crosswalk_qc.rename(
        columns={"_patient_id_match": "patient_id_normalized"}
    ).reindex(
        columns=[
            "patient_id_obj1",
            "patient_id_normalized",
            "patient_id_eda",
            "n_lab_records",
            "n_matched_episodes",
        ]
    )

    # Episode metadata belongs to the authoritative spine.  Refuse collisions
    # rather than silently replacing similarly named lab-source columns.
    context_columns = [
        c
        for c in (
            "clinical_anchor_date",
            "clinical_visit",
            "visit_type",
            "episode_start_date",
            "episode_end_date",
            "clinical_baseline_episode_id",
            "clinical_baseline_date",
            "is_clinical_baseline",
        )
        if c in all_spine
    ]
    collisions = set(context_columns).intersection(usable_all.columns)
    usable_all = usable_all.rename(columns={c: f"{c}__lab_source" for c in collisions})
    usable_all = usable_all.rename(columns={"patient_id": "patient_id__eda_source"})
    usable_all = usable_all.merge(
        all_spine[MATCH_KEY + ["patient_id"] + context_columns],
        on=MATCH_KEY,
        how="left",
        validate="many_to_one",
    )
    if usable_all["patient_id"].isna().any():
        raise AssertionError(
            "Lab matched episode still cannot be resolved after patient-ID normalization"
        )
    for column in collisions:
        source = usable_all[f"{column}__lab_source"]
        authoritative = usable_all[column]
        if "date" in column:
            source = pd.to_datetime(source, errors="coerce")
            authoritative = pd.to_datetime(authoritative, errors="coerce")
        disagreement = (
            source.notna() & authoritative.notna() & ~source.eq(authoritative)
        )
        if disagreement.any():
            raise AssertionError(
                f"Lab-source {column} disagrees with authoritative all-episode spine"
            )
        usable_all = usable_all.drop(columns=f"{column}__lab_source")
    # A missing canonical mapping is valid: only records lacking both canonical
    # and complete BTRIS provenance lack a safe identity for analytical grouping.
    identifiable_usable = usable_all.loc[usable_all["lab_id"].notna()].copy()
    stage = perf_counter()
    LOG.info("Selecting analytes | records=%d | patients=%d", len(identifiable_usable),
             all_spine.patient_id.nunique())
    selected_all, conflict_record_ids = select_episode_analytes(
        identifiable_usable, all_spine
    )
    LOG.info("Analyte selection | seconds=%.2f | groups=%d", perf_counter()-stage, len(selected_all))
    selected_all = harmonize_selected_units(selected_all)
    if (
        "clinical_visit_number" in selected_all
        and str(selected_all["clinical_visit_number"].dtype) != "Int64"
    ):
        raise AssertionError(
            "clinical_visit_number did not retain nullable integer schema"
        )
    if not selected_all.empty and selected_all.duplicated(ANALYTE_KEY).any():
        raise AssertionError("Duplicate analyte-level keys")
    clinical_keys = pd.MultiIndex.from_frame(clinical_spine[KEY])
    usable_clinical = identifiable_usable.loc[
        _bool(identifiable_usable["clinical_visit"])
    ].copy()
    if selected_all.empty:
        selected_clinical = selected_all.copy()
    else:
        selected_all_index = pd.MultiIndex.from_frame(selected_all[KEY])
        selected_clinical = selected_all.loc[
            selected_all_index.isin(clinical_keys)
        ].copy()
    stage = perf_counter()
    wide, future_violations = build_wide(
        clinical_spine, selected_clinical, identifiable_usable
    )
    LOG.info("Wide and serology history | seconds=%.2f", perf_counter()-stage)
    unexpected_spine_columns = set(clinical_spine.columns) - set(WIDE_SPINE_COLUMNS)
    leaked_columns = [c for c in wide.columns if c in unexpected_spine_columns]
    if leaked_columns:
        raise AssertionError(
            "Lab wide accidentally inherited non-structural clinical-spine columns: "
            + ", ".join(leaked_columns[:50])
        )
    wide = merge_baseline(wide, baseline)
    wide_keys = pd.MultiIndex.from_frame(wide[KEY])
    missing_keys, extra_keys = (
        clinical_keys.difference(wide_keys),
        wide_keys.difference(clinical_keys),
    )
    if (
        wide.duplicated(KEY).any()
        or len(wide) != len(clinical_spine)
        or len(missing_keys)
        or len(extra_keys)
    ):
        raise AssertionError("Wide output does not exactly preserve the clinical spine")
    if future_violations:
        raise AssertionError(f"Detected {future_violations} future-leakage violations")

    # Reapply schemas after filtering and merging so every primary artifact has
    # deterministic Parquet types at its write boundary.
    selected_all = _coerce_analyte_output_schema(selected_all)
    wide = _coerce_wide_output_schema(wide)
    for name, frame in (("analyte-level", selected_all), ("wide", wide)):
        object_columns = _object_dtype_columns(frame)
        if object_columns:
            raise AssertionError(
                f"{name} contains ambiguous object columns: "
                + ", ".join(object_columns[:50])
            )

    return EpisodeFeatures(
        wide=wide,
        selected_all=selected_all,
        all_spine=all_spine,
        clinical_spine=clinical_spine,
        labs=labs,
        baseline=baseline,
        usable_all=usable_all,
        usable_clinical=usable_clinical,
        identifiable_usable=identifiable_usable,
        selected_clinical=selected_clinical,
        patient_crosswalk=patient_crosswalk,
        crosswalk_qc=crosswalk_qc,
        obj1_by_normalized=obj1_by_normalized,
        mapped=mapped,
        matched=matched,
        ambiguous=ambiguous,
        eligible=eligible,
        normalization_collisions=normalization_collisions,
        n_lab_rows_excluded_outside_authoritative_cohort=n_lab_rows_excluded_outside_authoritative_cohort,
        rows_resolved_by_normalization=rows_resolved_by_normalization,
        unresolved_lab_rows=unresolved_lab_rows,
        missing_keys=missing_keys,
        extra_keys=extra_keys,
        future_violations=future_violations,
        conflict_record_ids=conflict_record_ids,
    )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    args = parse_args(argv)
    started = perf_counter()
    LOG.info("01_serological_profile | started=%s | mode=%s",
             datetime.now().astimezone().isoformat(),
             "full" if args.make_longitudinal_plots else "skip-longitudinal-plots")
    for directory in (
        common.BLOCKA_TABLES_DIR / "01_serological_profile",
        common.BLOCKA_QC_DIR / "01_serological_profile",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    all_spine, clinical_spine, labs, baseline = (
        pd.read_parquet(args.all_spine),
        pd.read_parquet(args.spine),
        pd.read_parquet(args.labs_long),
        pd.read_parquet(args.baseline_labs),
    )
    features = compute_episode_features(all_spine, clinical_spine, labs, baseline)
    wide = features.wide
    selected_all = features.selected_all
    all_spine = features.all_spine
    clinical_spine = features.clinical_spine
    labs = features.labs
    baseline = features.baseline
    usable_all = features.usable_all
    usable_clinical = features.usable_clinical
    identifiable_usable = features.identifiable_usable
    selected_clinical = features.selected_clinical
    patient_crosswalk = features.patient_crosswalk
    obj1_by_normalized = features.obj1_by_normalized
    mapped = features.mapped
    matched = features.matched
    ambiguous = features.ambiguous
    eligible = features.eligible
    normalization_collisions = features.normalization_collisions
    n_lab_rows_excluded_outside_authoritative_cohort = features.n_lab_rows_excluded_outside_authoritative_cohort
    rows_resolved_by_normalization = features.rows_resolved_by_normalization
    unresolved_lab_rows = features.unresolved_lab_rows
    missing_keys = features.missing_keys
    extra_keys = features.extra_keys
    future_violations = features.future_violations
    conflict_record_ids = features.conflict_record_ids

    crosswalk_qc.to_csv(
        common.BLOCKA_QC_DIR / "01_serological_profile" / "01_labs_patient_id_crosswalk_qc.csv", index=False
    )

    write_episode_artifacts(args, selected_all, wide, clinical_spine)

    if args.make_longitudinal_plots:
        stage = perf_counter()
        # Re-select from the schema-coerced artifact so the new reproducibility
        # layer has the same deterministic dtypes as the published long table.
        if selected_all.empty:
            selected_clinical_for_plots = selected_all.copy()
        else:
            selected_clinical_for_plots = selected_all.loc[
                pd.MultiIndex.from_frame(selected_all[KEY]).isin(clinical_keys)
            ].copy()
        longitudinal_dir = common.BLOCKA_INTERMEDIATE_DATA_DIR / "01_serological_profile"
        requested_labs = (
            {item.strip() for item in args.plot_labs.split(",") if item.strip()}
            if args.plot_labs else None
        )
        labs_for_longitudinal_qc = labs.copy()
        labs_for_longitudinal_qc["patient_id"] = labs_for_longitudinal_qc[
            "_patient_id_match"
        ].map(obj1_by_normalized)
        run_longitudinal_pipeline(
            all_spine=all_spine,
            clinical_spine=clinical_spine,
            selected_all=selected_all,
            selected_clinical=selected_clinical_for_plots,
            raw_records=labs_for_longitudinal_qc,
            intermediate_path=longitudinal_dir / "01_labs_longitudinal_plot_data.parquet",
            tables_dir=common.BLOCKA_TABLES_DIR / "01_serological_profile",
            qc_dir=common.BLOCKA_QC_DIR / "01_serological_profile",
            figures_dir=args.plot_figures_dir,
            dpi=args.plot_dpi,
            bootstrap_reps=args.plot_bootstrap_reps,
            seed=args.plot_seed,
            min_repeats_per_group=args.plot_min_repeats_per_group,
            include_time_facets=args.plot_include_time_facets,
            plot_labs=requested_labs,
            max_patients_per_lab=args.plot_max_patients_per_lab,
        )
        manifest_path = (
            common.BLOCKA_TABLES_DIR
            / "01_serological_profile"
            / "01_labs_longitudinal_figure_manifest.csv"
        )
        manifest_df = pd.read_csv(manifest_path)
        slide_manifest = export_slide_priority_figures(
            manifest_df,
            SLIDE_LAB_IDS,
            args.plot_figures_dir / "slides_priority",
        )
        slide_manifest.to_csv(
            common.BLOCKA_TABLES_DIR
            / "01_serological_profile"
            / "01_slide_lab_figure_manifest.csv",
            index=False,
        )
        slide_qc = build_slide_selection_qc(manifest_df, SLIDE_LAB_IDS)
        slide_qc.to_csv(
            common.BLOCKA_QC_DIR
            / "01_serological_profile"
            / "01_slide_lab_selection_qc.csv",
            index=False,
        )
        missing_slide_ids = set(
            slide_qc.loc[~slide_qc["present_in_manifest"], "lab_id"]
        )
        if missing_slide_ids:
            LOG.warning(
                "SLIDE_LAB_IDS not present in figure manifest: %s",
                ", ".join(sorted(missing_slide_ids)),
            )

        LOG.info("Longitudinal analysis and figures | seconds=%.2f", perf_counter()-stage)
    else:
        LOG.info("Longitudinal analysis and figures skipped; existing figure products not refreshed")
    stage = perf_counter()
    unmatched_df, ambiguous_df = labs[~matched], labs[ambiguous]
    conflict_df = usable_all.loc[
        usable_all["_lab_record_id"].isin(conflict_record_ids)
    ].copy()
    conflict_df["reason_for_review"] = "episode_result_or_unit_conflict"
    conflict_df = conflict_df.reindex(columns=QC_DETAIL)
    if not conflict_df.empty:
        if conflict_df["lab_id"].isna().any():
            raise AssertionError("Conflict QC contains rows without lab_id")
        if conflict_df["clinical_episode_id"].isna().any():
            raise AssertionError("Conflict QC contains rows without clinical_episode_id")
        if conflict_df["_lab_record_id"].duplicated().any():
            raise AssertionError("Conflict QC contains duplicate _lab_record_id")
    _detail(unmatched_df, "unmatched_episode", all_spine).to_csv(
        common.BLOCKA_QC_DIR / "01_serological_profile" / "01_labs_unmatched_records.csv", index=False
    )
    _detail(ambiguous_df, "ambiguous_episode_match", all_spine).to_csv(
        common.BLOCKA_QC_DIR / "01_serological_profile" / "01_labs_ambiguous_episode_matches.csv", index=False
    )
    nonclinical = usable_all.loc[~_bool(usable_all["clinical_visit"])].copy()
    nonclinical_columns = [
        "patient_id",
        "matched_clinical_episode_id",
        "clinical_anchor_date",
        "clinical_visit",
        "visit_type",
        "lab_date",
        "days_from_clinical_anchor",
        "lab_id",
        "canonical_analyte",
        "order_name_original",
        "cluster_name_original",
        "lab_family",
        "analytic_role",
        "result_raw",
        "result_numeric_exact",
        "result_operator",
        "result_numeric_bound",
        "result_text",
        "unit",
        "reported_interpretation",
        "episode_match_method",
        "source_protocol",
    ]
    nonclinical.reindex(columns=nonclinical_columns).to_csv(
        common.BLOCKA_QC_DIR / "01_serological_profile" / "01_labs_matched_nonclinical_episode_records.csv",
        index=False,
    )
    conflict_df.to_csv(
        common.BLOCKA_QC_DIR / "01_serological_profile" / "01_labs_episode_conflicts.csv", index=False
    )
    invalid_tokens_qc = build_invalid_result_tokens_qc(labs.loc[mapped])
    invalid_tokens_qc.to_csv(
        common.BLOCKA_QC_DIR / "01_serological_profile" / "01_labs_invalid_result_tokens_qc.csv", index=False
    )
    inventory = write_unit_qc(labs, mapped, identifiable_usable, selected_all)

    write_lab_coverage(labs, mapped, eligible, selected_clinical, clinical_spine, ambiguous, matched)

    nonclinical_visit_type = _column(nonclinical, "visit_type").astype("string")
    ambiguous_visit_type = nonclinical_visit_type.str.casefold().eq("ambiguous")
    research_or_procedure = nonclinical_visit_type.str.casefold().str.contains(
        r"research|procedure", na=False
    )
    qc = {
        "n_patient_ids_obj1": int(all_spine.patient_id.nunique()),
        "n_patient_ids_eda_labs": int(labs.patient_id.nunique()),
        "n_patient_ids_matched_after_normalization": int(
            labs.loc[
                labs["_patient_id_match"].isin(patient_crosswalk["_patient_id_match"]),
                "_patient_id_match",
            ].nunique()
        ),
        "n_patient_ids_unmatched_after_normalization": int(
            labs.loc[
                ~labs["_patient_id_match"].isin(patient_crosswalk["_patient_id_match"]),
                "_patient_id_match",
            ].nunique()
        ),
        "n_patient_id_normalization_collisions": normalization_collisions,
        "n_lab_rows_excluded_outside_authoritative_cohort": (
            n_lab_rows_excluded_outside_authoritative_cohort
        ),
        "n_lab_rows_resolved_by_patient_id_normalization": rows_resolved_by_normalization,
        "n_lab_rows_unresolved_after_patient_id_normalization": unresolved_lab_rows,
        "n_20b_patients_matched_after_normalization": int(
            baseline.loc[
                baseline["_patient_id_match"].isin(clinical_spine["_patient_id_match"]),
                "_patient_id_match",
            ].nunique()
        ),
        "n_20b_patients_unmatched_after_normalization": int(
            baseline.loc[
                ~baseline["_patient_id_match"].isin(
                    clinical_spine["_patient_id_match"]
                ),
                "_patient_id_match",
            ].nunique()
        ),
        "n_input_lab_records": len(labs),
        "n_valid_lab_records": int(eligible.sum()),
        "n_mapped_analytes": int(mapped.sum()),
        "n_unique_canonical_analytes": int(
            labs.loc[mapped, "canonical_analyte"].nunique()
        ),
        "n_unique_lab_families": (
            int(labs.loc[mapped, "lab_family"].nunique()) if "lab_family" in labs else 0
        ),
        "n_rows_analyte_episode": len(selected_all),
        "n_rows_wide": len(wide),
        "n_unique_patients": wide.patient_id.nunique(),
        "n_unique_clinical_episodes": wide[KEY].drop_duplicates().shape[0],
        "n_duplicate_patient_episode_analyte_keys": (
            int(selected_all.duplicated(ANALYTE_KEY).sum()) if len(selected_all) else 0
        ),
        "n_duplicate_patient_episode_keys_wide": int(wide.duplicated(KEY).sum()),
        "n_unmatched_records": int((~matched).sum()),
        "n_ambiguous_matches": int(ambiguous.sum()),
        "n_lab_records_matched_to_any_episode": len(usable_all),
        "n_lab_records_matched_to_clinical_episode": len(usable_clinical),
        "n_lab_records_matched_to_nonclinical_episode": len(nonclinical),
        "n_unique_matched_episodes_all": usable_all[KEY].drop_duplicates().shape[0],
        "n_unique_matched_clinical_episodes": usable_clinical[KEY]
        .drop_duplicates()
        .shape[0],
        "n_unique_matched_nonclinical_episodes": nonclinical[KEY]
        .drop_duplicates()
        .shape[0],
        "n_matched_ambiguous_visit_type": int(ambiguous_visit_type.sum()),
        "n_matched_research_or_procedure_only": int(research_or_procedure.sum()),
        "n_matched_other_nonclinical_visit_type": int(
            (~ambiguous_visit_type & ~research_or_procedure).sum()
        ),
        "n_result_conflicts": (
            int(selected_all.result_conflict.sum()) if len(selected_all) else 0
        ),
        "n_unit_conflicts": (
            int(selected_all.unit_conflict.sum()) if len(selected_all) else 0
        ),
        "n_analytes_with_multiple_units": int(
            inventory.groupby("canonical_analyte")["unit"].nunique().gt(1).sum()
        ),
        "n_unit_alias_normalizations": int(
            selected_all.unit_harmonization_status.eq("alias_normalized").sum()
        ),
        "n_unit_numeric_conversions": int(
            selected_all.unit_harmonization_status.eq("converted").sum()
        ),
        "n_unit_not_convertible": int(
            selected_all.unit_harmonization_status.eq("not_convertible").sum()
        ),
        "n_analytes_with_validated_numeric_conversion": len(
            {key[0] for key in UNIT_CONVERSIONS}
        ),
        "n_invalid_nonresult_records": int(
            classify_result_rows(labs.loc[mapped])[0].sum()
        ),
        "n_episode_conflicts_resolved_by_invalid_token_filter": int(
            selected_all.conflict_resolved_by_invalid_token_filter.sum()
        ),
        "n_repeated_numeric_episode_analytes": int(
            selected_all.repeated_numeric_measurement.sum()
        ),
        "n_true_result_conflicts": int(selected_all.true_result_conflict.sum()),
        "n_true_unit_conflicts": int(selected_all.unit_conflict.sum()),
        "n_exact_numeric_selected": (
            int(selected_all.selected_value_type.eq("exact_numeric").sum())
            if len(selected_all)
            else 0
        ),
        "n_censored_numeric_selected": (
            int(selected_all.selected_value_type.eq("censored_numeric").sum())
            if len(selected_all)
            else 0
        ),
        "n_qualitative_selected": (
            int(selected_all.selected_value_type.eq("qualitative").sum())
            if len(selected_all)
            else 0
        ),
        "n_clinical_spine_rows": len(clinical_spine),
        "n_wide_rows": len(wide),
        "n_missing_clinical_episodes_in_wide": len(missing_keys),
        "n_extra_clinical_episodes_in_wide": len(extra_keys),
        "future_leakage_violations": future_violations,
    }
    with open(
        common.BLOCKA_QC_DIR / "01_serological_profile" / "01_labs_episode_qc.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(qc, handle, indent=2)
    write_table1(
        baseline[
            baseline["_patient_id_match"].isin(clinical_spine["_patient_id_match"])
        ]
    )
    LOG.info("QC and baseline table | seconds=%.2f", perf_counter()-stage)
    LOG.info("Wrote %s analyte-episode and %s wide rows", len(selected_all), len(wide))
    LOG.info("Outputs: %s | %s | %s", args.analyte_output, args.wide_output, args.serology_output)
    LOG.info("Finished=%s | elapsed_seconds=%.2f | parent_peak_RAM_MiB=%.2f | GPU=N/A",
             datetime.now().astimezone().isoformat(), perf_counter()-started,
             resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024))


if __name__ == "__main__":
    main()
