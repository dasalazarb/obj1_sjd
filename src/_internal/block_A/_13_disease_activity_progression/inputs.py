"""Input reading and validation."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from config import ESSDAI_HIGH_CUTOFF, ESSDAI_MAX_VALID, ESSDAI_MODERATE_OR_HIGH_CUTOFF
from .contracts import ESSDAI, ESSPRI, KEYS, REQUIRED, STATE_ORDER, TIME
from src._internal.block_A.baseline_time import validate_signed_baseline_time


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path, low_memory=False)


def classify_essdai_activity(score: object) -> str:
    """Classify an ESSDAI score without conflating activity and Pop states."""
    if pd.isna(score): return "Missing"
    value = float(score)
    if value < ESSDAI_MODERATE_OR_HIGH_CUTOFF: return "Low"
    if value < ESSDAI_HIGH_CUTOFF: return "Moderate"
    return "High"


def classify_essdai_series(values: pd.Series) -> pd.Series:
    return values.map(classify_essdai_activity).astype(pd.CategoricalDtype([*STATE_ORDER, "Missing"], ordered=True))


def validate_inputs(df: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED + [ESSDAI]) - set(df))
    if missing: raise KeyError(f"Integrated dataset lacks required columns: {missing}")
    x = df.copy()
    x["patient_id"] = x.patient_id.astype("string")
    if x[KEYS].isna().any().any() or x.duplicated(KEYS).any():
        raise ValueError("duplicate or missing patient_id + clinical_episode_id")
    for col in ("clinical_anchor_date", "clinical_baseline_date"):
        x[col] = pd.to_datetime(x[col], errors="coerce")
    x["time_since_clinical_baseline_years"] = pd.to_numeric(x.time_since_clinical_baseline_years, errors="coerce")
    x[ESSDAI] = pd.to_numeric(x[ESSDAI], errors="coerce")
    validate_signed_baseline_time(x)
    bases = x.loc[x.is_clinical_baseline.eq(True)]
    if bases.patient_id.duplicated().any(): raise ValueError("multiple clinical baselines per patient")
    if set(bases.patient_id) != set(x.patient_id):
        raise ValueError("one official clinical baseline required per patient")
    if not bases[TIME].eq(0).all(): raise ValueError("official baseline must have time zero")
    if not bases.clinical_episode_id.astype("string").eq(bases.clinical_baseline_episode_id.astype("string")).all():
        raise ValueError("baseline episode inconsistency")
    if not bases.clinical_anchor_date.eq(bases.clinical_baseline_date).all(): raise ValueError("baseline date inconsistency")
    if (~x[ESSDAI].dropna().between(0, ESSDAI_MAX_VALID)).any(): raise ValueError(f"ESSDAI outside allowed range 0-{ESSDAI_MAX_VALID}")
    for col in ESSPRI.values():
        if col in x:
            x[col] = pd.to_numeric(x[col], errors="coerce")
            if (~x[col].dropna().between(0, 10)).any(): raise ValueError(f"{col} outside 0-10")
    baseline_ids = baseline.patient_id.astype("string")
    if baseline_ids.isna().any() or baseline_ids.duplicated().any():
        raise ValueError("canonical baseline must have one row per patient")
    if "is_clinical_baseline" in baseline and not baseline.is_clinical_baseline.eq(True).all():
        raise ValueError("baseline product contains non-baseline episodes")
    absent = set(baseline_ids.dropna()) - set(x.patient_id.dropna())
    if absent: raise ValueError(f"{len(absent)} canonical baseline patients absent from longitudinal input")
    if set(baseline_ids) != set(bases.patient_id):
        raise ValueError("canonical baseline cohort does not match longitudinal baselines")
    if "clinical_episode_id" in baseline:
        canonical = baseline.assign(patient_id=baseline_ids).set_index("patient_id")
        actual = bases.set_index("patient_id")
        if not actual.clinical_episode_id.astype("string").eq(
                canonical.clinical_episode_id.reindex(actual.index).astype("string")).all():
            raise ValueError("Step 11 baseline episode differs from Step 10")
    return x.sort_values(["patient_id", "clinical_anchor_date", "clinical_episode_id"], kind="stable")
