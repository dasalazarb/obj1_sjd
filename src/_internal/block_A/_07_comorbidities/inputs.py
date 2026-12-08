"""Input reading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import pandas as pd
import pyarrow.parquet as pq
import common
import config
from .conditions import iter_analysis_conditions, PROHIBITED_SOURCE_PREFIXES, SUBTYPE_COLS
from .risk_sets import ALL_DOMAINS, DOMAIN_EVALUABLE


PATIENT_ID_COL = "ids__patient_record_number"
AGE_COL = "ids__age_at_visit"
SEX_COL = "ids__sex"


def _read_required(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    available = available_columns(path)
    missing = set(columns) - available
    if missing:
        raise KeyError(f"{path} lacks required columns: {sorted(missing)}")
    return pd.read_parquet(path, columns=list(columns))


def available_columns(path: Path) -> set[str]:
    return set(pq.read_schema(path).names)


def parse_age_first_value(series: pd.Series) -> pd.Series:
    """Parse age as numeric, taking the first value from pipe-delimited entries."""
    first = series.astype("string").str.split("|", regex=False).str[0].str.strip()
    return pd.to_numeric(first, errors="coerce")


def load_visit_spine() -> pd.DataFrame:
    """Load the authoritative clinical-episode spine without rebuilding time."""
    cols = ["patient_id", "clinical_episode_id", "clinical_anchor_date", "clinical_visit",
            "clinical_visit_number", "clinical_baseline_episode_id", "clinical_baseline_date",
            "is_clinical_baseline", "time_since_clinical_baseline_days",
            "time_since_clinical_baseline_years"]
    available = available_columns(common.CLINICAL_VISIT_SPINE_PARQUET)
    optional = [c for c in ("age_at_visit", "sex") if c in available]
    df = _read_required(common.CLINICAL_VISIT_SPINE_PARQUET, cols + optional)
    df = df.loc[df["clinical_visit"].eq(True)].copy()
    for col in ("clinical_anchor_date", "clinical_baseline_date"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    if "age_at_visit" in df:
        df["age_at_visit"] = parse_age_first_value(df["age_at_visit"])
    keys = ["patient_id", "clinical_episode_id"]
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError("Clinical episode spine violates canonical identity")
    baseline = df.loc[df["is_clinical_baseline"].eq(True)]
    if baseline["patient_id"].duplicated().any():
        raise ValueError("Multiple clinical baselines for a patient")
    if not baseline["clinical_episode_id"].eq(baseline["clinical_baseline_episode_id"]).all():
        raise ValueError("Clinical baseline episode mismatch")
    if not baseline["clinical_anchor_date"].eq(baseline["clinical_baseline_date"]).all():
        raise ValueError("Clinical baseline date mismatch")
    return df


def load_pop_classification() -> pd.DataFrame:
    cols = ["patient_id", "clinical_episode_id", "essdai_total", "pop_status"]
    available = available_columns(common.POP_LONGITUDINAL_PARQUET)
    optional = [c for c in ("baseline_pop_status", "pop_baseline_status") if c in available]
    return _read_required(common.POP_LONGITUDINAL_PARQUET, cols + optional)


def load_domain_flags() -> pd.DataFrame:
    cols = ["patient_id", "clinical_episode_id"] + ALL_DOMAINS + list(DOMAIN_EVALUABLE.values())
    available = available_columns(common.OVERLAP_LONGITUDINAL_PARQUET)
    if "n_extraglandular_domains_active" in available:
        cols.append("n_extraglandular_domains_active")
    df = _read_required(common.OVERLAP_LONGITUDINAL_PARQUET, cols)
    for col in ALL_DOMAINS + list(DOMAIN_EVALUABLE.values()):
        df[col] = normalize_binary_flag(df[col])
    return df


def selected_raw_columns(input_path: Path) -> list[str]:
    schema = available_columns(input_path)
    desired = ["patient_id", "clinical_episode_id", "is_clinical_baseline", AGE_COL, SEX_COL, *SUBTYPE_COLS]
    desired.extend(col for c in iter_analysis_conditions() for col in (*c.primary, *c.detail_columns))
    prohibited = [c for c in desired if c.startswith(PROHIBITED_SOURCE_PREFIXES)]
    if prohibited:
        raise AssertionError(f"Prohibited Section 5 source(s): {prohibited}")
    required = {"patient_id", "clinical_episode_id", "is_clinical_baseline"}
    if required - schema:
        raise KeyError(f"Canonical source lacks required columns: {sorted(required - schema)}")
    return list(dict.fromkeys(c for c in desired if c in schema))


def load_selected_raw_columns(input_path: Path) -> pd.DataFrame:
    return pd.read_parquet(input_path, columns=selected_raw_columns(input_path))


_UNRECOGNIZED: list[dict[str, Any]] = []


def normalize_binary_flag(series: pd.Series) -> pd.Series:
    """Map common binary encodings to pandas nullable Boolean values."""
    positive = {"1", "1.0", "true", "yes", "y", "positive", "present", "confirmed", "history", "on"}
    negative = {"0", "0.0", "false", "no", "n", "negative", "absent"}
    missing = {str(x).strip().lower() for x in config.MISSING_STRINGS}
    result = pd.Series(pd.NA, index=series.index, dtype="boolean", name=series.name)
    for idx, value in series.items():
        if value is None or pd.isna(value):
            continue
        token = str(value).strip().lower()
        if token in positive:
            result.at[idx] = True
        elif token in negative:
            result.at[idx] = False
        elif token not in missing:
            _UNRECOGNIZED.append({"source_column": str(series.name), "original_value": str(value), "row_index": str(idx)})
    return result
