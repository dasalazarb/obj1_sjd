"""Construction of analysis datasets."""

from __future__ import annotations

import pandas as pd
from .schema import BASELINE_FEATURES, KEY, _normalize_patient_id, WIDE_SPINE_COLUMNS
from .serology_history import derive_serology_history


def merge_baseline(wide: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Attach patient-level baseline serology to each of the patient's episodes."""
    columns = ["patient_id", *[name for name in BASELINE_FEATURES if name in baseline]]
    baseline_for_merge = baseline[columns].rename(columns={"patient_id": "_patient_id_match"})
    baseline_for_merge["_patient_id_match"] = _normalize_patient_id(baseline_for_merge["_patient_id_match"])
    if baseline_for_merge["_patient_id_match"].duplicated().any():
        raise AssertionError("20b baseline has duplicate normalized patient IDs")
    return (
        wide.assign(_patient_id_match=_normalize_patient_id(wide["patient_id"]))
        .merge(baseline_for_merge, on="_patient_id_match", how="left", validate="many_to_one")
        .drop(columns="_patient_id_match")
    )


def build_wide(
    spine: pd.DataFrame, selected: pd.DataFrame, usable: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    missing_keys = set(KEY) - set(spine.columns)
    if missing_keys:
        raise ValueError(f"Clinical spine missing wide keys: {sorted(missing_keys)}")
    base_columns = [c for c in WIDE_SPINE_COLUMNS if c in spine.columns]
    wide_base = spine[base_columns].copy().set_index(KEY)
    wide_index = wide_base.index
    feature_frames: list[pd.DataFrame] = []
    numeric_wide_source = (
        "selected_value_numeric_harmonized"
        if "selected_value_numeric_harmonized" in selected
        else "selected_value_numeric"
    )
    fields = {
        numeric_wide_source: "value",
        "selected_value_text": "text",
        (
            "selected_unit_harmonized"
            if "selected_unit_harmonized" in selected
            else "selected_unit"
        ): "unit",
        "selected_reference_status": "reference_status",
        "selected_lab_date": "measurement_date",
        "selected_days_from_clinical_anchor": "days_from_anchor",
        "n_measurements_in_episode": "n_measurements",
        "result_conflict": "conflict",
        "selection_status": "selection_status",
        **({"selected_episode_match_method": "matching_strategy"} if "selected_episode_match_method" in selected else {}),
    }
    for source, suffix in fields.items():
        if selected.empty:
            continue
        pivot = selected.pivot(index=KEY, columns="lab_id", values=source)
        pivot.columns = [f"{c}__{suffix}" for c in pivot.columns]
        feature_frames.append(pivot.reindex(wide_index))
    derived_columns = derive_serology_history(wide_base, selected, usable)
    derived_frame = (
        pd.DataFrame(derived_columns, index=wide_index)
        if derived_columns
        else pd.DataFrame(index=wide_index)
    )
    wide = pd.concat(
        [
            wide_base,
            *(frame.reindex(wide_index) for frame in feature_frames),
            derived_frame.reindex(wide_index),
        ],
        axis=1,
    )
    wide = wide.reset_index().copy()
    return wide, 0
