"""Construction of analysis datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import numpy as np
import pandas as pd
from .classification import (
    compute_esspri_from_components,
    DISPLAY,
    ESSDAI_TOTAL_CANDIDATES,
    ESSPRI_COMPONENTS,
    ESSPRI_OBSERVED_COMPONENTS,
    is_missing,
    visit_missingness_label,
)


PATIENT_ID_COL = "patient_id"
CODEBOOK_COLUMN = "FORM_NAME__QUESTION_NAME"
AGE_CANDIDATES = [
    "ids__age_at_diagnosis",
    "ids__age_at_visit",
    "demographics__age_at_diagnosis",
    "age_at_diagnosis",
    "age",
]
SEX_CANDIDATES = ["ids__sex", "ids__gender", "demographics__sex", "demographics__gender", "sex", "gender"]
RACE_CANDIDATES = ["ids__race", "demographics__race", "race", "ethnicity", "ids__ethnicity"]
PROTOCOL_CANDIDATES = ["ids__protocol", "ids__protocol_number", "ids__study_protocol", "protocol", "protocol_number", "parent_protocol"]


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input analytic file not found: {path}")
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def load_codebook(path: Path | None = None) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def codebook_columns(codebook: pd.DataFrame | None) -> set[str]:
    if codebook is None or CODEBOOK_COLUMN not in codebook.columns:
        return set()
    return set(codebook[CODEBOOK_COLUMN].dropna().astype(str))


def select_first_available(df: pd.DataFrame, candidates: Iterable[str], codebook: pd.DataFrame | None = None) -> str | None:
    cb_cols = codebook_columns(codebook)
    for col in candidates:
        if col in df.columns and (not cb_cols or col in cb_cols):
            return col
    return None


def validate_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    required = [
        "patient_id", "clinical_episode_id", "clinical_anchor_date",
        "clinical_visit_number", "clinical_baseline_episode_id",
        "clinical_baseline_date", "is_clinical_baseline",
        "time_since_clinical_baseline_days",
        "time_since_clinical_baseline_years", *ESSDAI_TOTAL_CANDIDATES,
    ]
    missing_required = [col for col in required if col not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")
    essdai_cols = [col for col in ESSDAI_TOTAL_CANDIDATES if col in df.columns]
    if not essdai_cols:
        raise ValueError(f"No ESSDAI total column found. Tried: {ESSDAI_TOTAL_CANDIDATES}")
    available_esspri = [col for col in ESSPRI_COMPONENTS if col in df.columns]
    return {"essdai": essdai_cols, "esspri": available_esspri, "missing_esspri": [col for col in ESSPRI_COMPONENTS if col not in df.columns]}


def normalize_visit_level_dtypes(vis: pd.DataFrame) -> pd.DataFrame:
    """Use concrete dtypes before writing visit-level parquet artifacts."""
    out = vis.copy()
    numeric_cols = [
        "time_since_baseline_days",
        "time_since_baseline_years",
        "time_years",
        "visit_number",
        "essdai_total",
        "esspri_dryness",
        "esspri_fatigue",
        "esspri_pain",
        "esspri_total",
    ]
    datetime_cols = ["row_date_min", "row_date_max", "visit_date_clean", "baseline_date", "event_date"]
    string_cols = [
        "patient_id",
        "row_date_original",
        "pop_status",
        "pop_status_display",
        "pop_missingness_label",
        "baseline_pop_status",
        "baseline_pop_status_display",
    ]
    numeric_prefixes = ("esspri_",)
    non_numeric_markers = ("_source", "_scenario", "_label")
    for col in out.columns:
        if col.endswith("_included"):
            out[col] = out[col].astype("boolean")
        elif col.startswith(numeric_prefixes) and not any(marker in col for marker in non_numeric_markers):
            out[col] = pd.to_numeric(out[col], errors="coerce")
        elif col.startswith("pop_status") or col.endswith("_source") or col.endswith("_scenario") or col.endswith("_label"):
            out[col] = out[col].astype("string")
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in datetime_cols:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")
    for col in string_cols:
        if col in out.columns:
            out[col] = out[col].astype("string")
    return out


def build_longitudinal_pop_dataset(df: pd.DataFrame, codebook: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    """Classify the authoritative clinical spine without rebuilding its episodes."""
    work = df.copy()
    input_episode_ids = work["clinical_episode_id"].copy()
    qc_counts: dict[str, Any] = {"n_input_rows": int(len(work))}
    warnings: list[str] = []

    if work[["patient_id", "clinical_episode_id"]].duplicated().any():
        raise AssertionError("patient_id + clinical_episode_id must be unique")
    if work["patient_id"].map(is_missing).any() or work["clinical_episode_id"].map(is_missing).any():
        raise AssertionError("Authoritative patient and clinical episode IDs cannot be missing")
    work["clinical_anchor_date"] = pd.to_datetime(work["clinical_anchor_date"], errors="coerce")
    work["clinical_baseline_date"] = pd.to_datetime(work["clinical_baseline_date"], errors="coerce")
    if work["clinical_anchor_date"].isna().any():
        raise AssertionError("clinical_anchor_date cannot be missing or invalid")
    work["is_clinical_baseline"] = work["is_clinical_baseline"].fillna(False).astype(bool)
    if work.groupby("patient_id")["is_clinical_baseline"].sum().gt(1).any():
        raise AssertionError("More than one clinical baseline for a patient")

    # Compatibility aliases are direct copies of the authoritative spine fields.
    work["visit_id"] = work["clinical_episode_id"]
    work["visit_date"] = work["clinical_anchor_date"]
    work["visit_date_clean"] = work["clinical_anchor_date"]
    work["event_date"] = work["clinical_anchor_date"]
    work["visit_number"] = work["clinical_visit_number"]
    work["baseline_date"] = work["clinical_baseline_date"]
    work["observed_baseline_date"] = work["clinical_baseline_date"]
    work["time_since_observed_baseline_days"] = work["time_since_clinical_baseline_days"]
    work["time_since_observed_baseline_years"] = work["time_since_clinical_baseline_years"]
    work["time_since_baseline_days"] = work["time_since_clinical_baseline_days"]
    work["time_since_baseline_years"] = work["time_since_clinical_baseline_years"]
    work["time_years"] = work["time_since_clinical_baseline_years"]
    work["row_date_original"] = work["clinical_anchor_date"]
    work["row_date_min"] = work["clinical_anchor_date"]
    work["row_date_max"] = work["clinical_anchor_date"]
    protocol_col = select_first_available(work, PROTOCOL_CANDIDATES, codebook)
    qc_counts["selected_protocol_column"] = protocol_col
    if protocol_col:
        work["protocol"] = work[protocol_col]
    elif "protocol" not in work:
        warnings.append("Variable not found: protocol; protocol-stratified summaries omitted.")

    invalid_rows: list[dict[str, Any]] = qc_counts.setdefault("invalid_value_rows", [])
    # Canonical ESSDAI is parsed directly; no candidate coalescing or pipe resolution.
    work["essdai_total"] = pd.to_numeric(work["essdai__essdai_total_score"], errors="coerce")
    invalid_essdai = work["essdai_total"].notna() & ~work["essdai_total"].between(0, 123)
    for idx in work.index[invalid_essdai]:
        invalid_rows.append({"patient_id": work.at[idx, "patient_id"], "clinical_episode_id": work.at[idx, "clinical_episode_id"], "variable_name": "essdai__essdai_total_score", "invalid_value": work.at[idx, "essdai_total"], "expected_min": 0, "expected_max": 123})
    work.loc[invalid_essdai, "essdai_total"] = np.nan
    qc_counts["n_invalid_essdai"] = int(invalid_essdai.sum())

    invalid_components = pd.Series(False, index=work.index)
    for component, source in ESSPRI_OBSERVED_COMPONENTS.items():
        raw = pd.to_numeric(work[source], errors="coerce") if source in work else pd.Series(np.nan, index=work.index)
        invalid = raw.notna() & ~raw.between(0, 10)
        invalid_components |= invalid
        for idx in work.index[invalid]:
            invalid_rows.append({"patient_id": work.at[idx, "patient_id"], "clinical_episode_id": work.at[idx, "clinical_episode_id"], "variable_name": source, "invalid_value": raw.at[idx], "expected_min": 0, "expected_max": 10})
        work[f"esspri_{component}_observed"] = raw.mask(invalid).astype(float)
    qc_counts["n_invalid_esspri_components"] = int(invalid_components.sum())

    # Official population classification uses observed ESSPRI only.
    # ESSPRI is available only when dryness, fatigue, and pain are all observed
    # in the same authoritative clinical episode. No proxy substitution,
    # cross-instrument reconstruction, or imputation is performed here.
    work["esspri_dryness"] = work["esspri_dryness_observed"]
    work["esspri_fatigue"] = work["esspri_fatigue_observed"]
    work["esspri_pain"] = work["esspri_pain_observed"]
    work["esspri_total"] = compute_esspri_from_components(
        work["esspri_dryness"],
        work["esspri_fatigue"],
        work["esspri_pain"],
    )
    work["esspri_total_observed"] = work["esspri_total"]

    e, ptotal = work["essdai_total"], work["esspri_total_observed"]
    work["pop_status_detailed"] = np.select(
        [e.ge(5), e.lt(5) & ptotal.ge(5), e.lt(5) & ptotal.lt(5), e.lt(5) & ptotal.isna()],
        ["Pop1", "Pop2", "Pop3", "Unclassified_low_ESSDAI_missing_ESSPRI"],
        default="Unclassified_missing_ESSDAI",
    )
    work["pop_status"] = work["pop_status_detailed"].where(work["pop_status_detailed"].isin(["Pop1", "Pop2", "Pop3"]), "Unclassifiable")
    work["pop_status_display"] = work["pop_status"].map(DISPLAY)
    work["pop_missingness_label"] = [visit_missingness_label(x, y) for x, y in zip(e, ptotal)]

    classifiable = work[work["pop_status"].isin(["Pop1", "Pop2", "Pop3"])].sort_values(["patient_id", "clinical_anchor_date", "clinical_episode_id"])
    pop_base = classifiable.drop_duplicates("patient_id")[["patient_id", "clinical_episode_id", "clinical_anchor_date", "pop_status"]].rename(columns={"clinical_episode_id": "pop_baseline_episode_id", "clinical_anchor_date": "pop_baseline_date", "pop_status": "pop_baseline_status"})
    work = work.merge(pop_base, on="patient_id", how="left", validate="many_to_one")
    work["is_pop_baseline"] = work["clinical_episode_id"].eq(work["pop_baseline_episode_id"]) & work["pop_baseline_episode_id"].notna()
    work["time_since_pop_baseline_days"] = (work["clinical_anchor_date"] - work["pop_baseline_date"]).dt.days.astype("Int64")
    work["time_since_pop_baseline_years"] = work["time_since_pop_baseline_days"] / 365.25

    clinical_base = work.loc[work["is_clinical_baseline"], ["patient_id", "pop_status", "pop_status_detailed"]].rename(columns={"pop_status": "clinical_baseline_pop_status", "pop_status_detailed": "clinical_baseline_pop_status_detailed"})
    work = work.merge(clinical_base, on="patient_id", how="left", validate="many_to_one")
    work["baseline_pop_status"] = work["clinical_baseline_pop_status"]
    work["baseline_pop_status_display"] = work["baseline_pop_status"].map(DISPLAY)

    # Refresh score references after merges reset the index.
    e = work["essdai_total"]
    ptotal = work["esspri_total_observed"]

    qc_counts.update({"n_unique_patients": int(work["patient_id"].nunique()), "n_rows_missing_essdai": int(e.isna().sum()), "n_rows_missing_esspri": int(ptotal.isna().sum()), "n_rows_negative_time": int(pd.to_numeric(work["time_since_clinical_baseline_days"], errors="coerce").lt(0).sum())})
    if qc_counts["n_rows_negative_time"]:
        warnings.append(f"QC error: {qc_counts['n_rows_negative_time']} clinical episodes have negative time since clinical baseline; rows retained.")
    if len(work) != len(df): raise AssertionError("Input and longitudinal output row counts differ")
    if not work["clinical_episode_id"].reset_index(drop=True).equals(input_episode_ids.reset_index(drop=True)): raise AssertionError("clinical_episode_id changed during processing")
    if not work["visit_id"].eq(work["clinical_episode_id"]).all(): raise AssertionError("visit_id differs from clinical_episode_id")
    if work.groupby("patient_id")["is_pop_baseline"].sum().gt(1).any(): raise AssertionError("More than one Pop baseline for a patient")
    if (work.loc[work["is_pop_baseline"], "pop_status"] == "Unclassifiable").any(): raise AssertionError("Unclassifiable episode selected as Pop baseline")
    if ((work["pop_status"] == "Pop1") & (~e.ge(5))).any(): raise AssertionError("Invalid Pop1 classification")
    if ((work["pop_status"] == "Pop2") & (~e.lt(5) | ~ptotal.ge(5))).any(): raise AssertionError("Invalid Pop2 classification")
    if ((work["pop_status"] == "Pop3") & (~e.lt(5) | ~ptotal.lt(5))).any(): raise AssertionError("Invalid Pop3 classification")
    return normalize_visit_level_dtypes(work), qc_counts, warnings


def build_baseline_dataset(longitudinal: pd.DataFrame) -> pd.DataFrame:
    """Return the upstream-defined clinical baseline (never the Pop baseline)."""
    baseline = longitudinal.loc[longitudinal["is_clinical_baseline"]].copy()
    if baseline["patient_id"].duplicated().any():
        raise AssertionError("More than one clinical baseline for a patient")
    return baseline.reset_index(drop=True)
