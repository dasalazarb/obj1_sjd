"""Input reading and validation."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import yaml
from common import PROJECT_ROOT


DEFAULT_REGISTRY = PROJECT_ROOT / "src/studies/pharma/expected_lab_concepts.yaml"
KEYS = ["patient_id", "clinical_episode_id"]
LAB_RESULT_SUFFIXES = ("__value", "__text")
CONTEXT_SUFFIXES = ("__unit", "__reference_status", "__measurement_date",
                    "__days_from_anchor", "__n_measurements")


def load_registry(path: Path = DEFAULT_REGISTRY) -> dict:
    registry = yaml.safe_load(Path(path).read_text())
    if not isinstance(registry, dict) or not all(k in registry for k in ("registry_version", "concepts", "assays", "thresholds")):
        raise ValueError("Registry requires version, concepts, assays and thresholds")
    required = {"min_numeric_episodes", "min_numeric_patients", "min_numeric_repeated_dates_patients",
                "min_categorical_episodes", "min_categorical_patients", "min_categorical_repeated_dates_patients",
                "min_numeric_parse_fraction"}
    if required - registry["thresholds"].keys():
        raise ValueError("Registry is missing representation support thresholds")
    for key, value in registry["thresholds"].items():
        if key == "min_numeric_parse_fraction":
            if not isinstance(value, (int, float)) or not 0 < value <= 1:
                raise ValueError("Numeric parse fraction must be in (0, 1]")
        elif not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"Invalid positive integer threshold: {key}")
    for lab, rule in registry["assays"].items():
        if not lab.startswith("lab__"):
            raise ValueError("Assay approvals must use public lab__ stems")
        if rule.get("approval_status") == "approved" and not all(str(rule.get(k, "")).strip() for k in ("decision_id", "reviewer", "evidence")):
            raise ValueError(f"Approved assay {lab} requires decision_id, reviewer and evidence")
    return registry


def lab_stem(column: str) -> str | None:
    if column.startswith("lab__"):
        for suffix in LAB_RESULT_SUFFIXES:
            if column.endswith(suffix) and len(column) > len("lab__") + len(suffix):
                return column[:-len(suffix)]
    return None


def _validate_keys(frame: pd.DataFrame, label: str) -> None:
    if not frame.columns.is_unique:
        raise ValueError(f"{label} contains duplicate columns")
    if set(KEYS) - set(frame):
        raise ValueError(f"{label} missing required keys: {KEYS}")
    if frame[KEYS].isna().any().any():
        raise ValueError(f"{label} contains null keys")
    if frame.duplicated(KEYS).any():
        raise ValueError(f"{label} contains duplicate patient_id + clinical_episode_id keys")


def _validate_profile_frame(frame: pd.DataFrame) -> None:
    _validate_keys(frame, "Integrated dataset")
    missing = {"is_clinical_baseline", "clinical_anchor_date"} - set(frame)
    if missing:
        raise ValueError(f"Integrated dataset missing required columns: {sorted(missing)}")
    if pd.to_datetime(frame.clinical_anchor_date, errors="coerce").isna().any():
        raise ValueError("Invalid clinical_anchor_date")
    counts = frame.is_clinical_baseline.fillna(False).astype(bool).groupby(frame.patient_id).sum()
    if counts.gt(1).any():
        raise ValueError("At most one clinical baseline is allowed per patient")


def join_lab_context(master: pd.DataFrame, context: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
    """Left join only allowed metadata, preserving input rows, order and values."""
    _validate_keys(master, "Integrated dataset")
    info = {"context_supplied": context is not None, "n_context_keys_unmatched": None,
            "n_context_extra_keys": None, "metadata_columns_from_context": []}
    if context is None:
        return master.copy(), info
    _validate_keys(context, "Context")
    columns = sorted(c for c in context if c.startswith("lab__") and c.endswith(CONTEXT_SUFFIXES))
    # Master metadata, if present in another supported schema, is authoritative.
    columns = [c for c in columns if c not in master]
    joined = master.merge(context[KEYS + columns], how="left", on=KEYS,
                          validate="one_to_one", sort=False, indicator=True)
    info["n_context_keys_unmatched"] = int(joined._merge.eq("left_only").sum())
    info["n_context_extra_keys"] = int((~pd.MultiIndex.from_frame(context[KEYS]).isin(
        pd.MultiIndex.from_frame(master[KEYS]))).sum())
    joined = joined.drop(columns="_merge")
    joined.index = master.index
    pd.testing.assert_frame_equal(joined[master.columns], master)
    info["metadata_columns_from_context"] = columns
    return joined, info
