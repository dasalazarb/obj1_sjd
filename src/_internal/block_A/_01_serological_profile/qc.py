"""Quality checks and diagnostic summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd

import common
from .harmonization import (
    classify_result_rows, _normal_unit, _normalize_result_token,
)
from .schema import _column, KEY, LEGACY_QC_DETAIL


def build_invalid_result_tokens_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Summarize retained source records classified as administrative non-results."""
    columns = [
        "canonical_analyte",
        "normalized_token",
        "raw_example",
        "n_records",
        "n_patients",
        "n_episodes",
    ]
    if labs.empty:
        return pd.DataFrame(columns=columns)
    invalid_mask, _ = classify_result_rows(labs)
    invalid = labs.loc[invalid_mask].copy()
    if invalid.empty:
        return pd.DataFrame(columns=columns)

    result_columns = ("result_raw", "result_text", "reported_interpretation")

    def representative(row: pd.Series) -> tuple[str, str]:
        for column in result_columns:
            value = row.get(column)
            if pd.notna(value) and str(value).strip():
                return _normalize_result_token(value), str(value).strip()
        return "", ""

    examples = invalid.apply(representative, axis=1)
    invalid["normalized_token"] = examples.map(lambda value: value[0])
    invalid["raw_example"] = examples.map(lambda value: value[1])
    invalid["_episode"] = _column(
        invalid, "matched_clinical_episode_id"
    ).astype("string")
    return (
        invalid.groupby(
            ["canonical_analyte", "normalized_token"], dropna=False
        )
        .agg(
            raw_example=("raw_example", "first"),
            n_records=("patient_id", "size"),
            n_patients=("patient_id", "nunique"),
            n_episodes=("_episode", "nunique"),
        )
        .reset_index()
        .reindex(columns=columns)
    )


def _detail(frame: pd.DataFrame, reason: str, spine: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["clinical_episode_id"] = _column(out, "matched_clinical_episode_id")
    anchors = spine.set_index(KEY)["clinical_anchor_date"]
    out["clinical_anchor_date"] = [
        anchors.get((p, e), pd.NaT)
        for p, e in zip(out.patient_id, out.clinical_episode_id)
    ]
    out["reason_for_review"] = reason
    return out.reindex(columns=LEGACY_QC_DETAIL)


def write_unit_qc(labs, mapped, identifiable_usable, selected_all):
    unit_frame = labs[mapped].copy()
    unit_frame["unit"] = _column(unit_frame, "unit").map(_normal_unit)
    unit_frame["clinical_episode_id"] = unit_frame.matched_clinical_episode_id
    inventory = (
        unit_frame.groupby(["canonical_analyte", "unit"], dropna=False)
        .agg(
            n_records=("patient_id", "size"),
            n_patients=("patient_id", "nunique"),
            n_episodes=("clinical_episode_id", "nunique"),
        )
        .reset_index()
    )
    inventory.to_csv(common.BLOCKA_QC_DIR / "01_serological_profile" / "01_labs_unit_inventory.csv", index=False)
    lab_id_inventory = (
        identifiable_usable.groupby("lab_id", dropna=False)
        .agg(
            canonical_analyte=("canonical_analyte", "first"),
            order_name_original=("order_name_original", "first"),
            cluster_name_original=("cluster_name_original", "first"),
            lab_family=("lab_family", "first"),
            analytic_role=("analytic_role", "first"),
            n_records=("patient_id", "size"),
            n_patients=("patient_id", "nunique"),
        )
        .reset_index()
    )
    lab_id_inventory.to_csv(
        common.BLOCKA_QC_DIR
        / "01_serological_profile"
        / "01_labs_lab_id_inventory.csv",
        index=False,
    )
    unit_conflicts = (
        selected_all[selected_all.unit_conflict]
        if not selected_all.empty
        else selected_all
    )
    unit_conflicts.to_csv(
        common.BLOCKA_QC_DIR / "01_serological_profile" / "01_labs_unit_conflicts.csv", index=False
    )
    harmonization_qc = (
        selected_all.groupby(
            [
                "canonical_analyte",
                "selected_unit_original",
                "selected_unit_harmonized",
                "unit_harmonization_status",
            ],
            dropna=False,
        )
        .agg(
            n_records=("canonical_analyte", "size"),
            n_patients=("patient_id", "nunique"),
            n_episodes=("clinical_episode_id", "nunique"),
            n_values=("selected_value_numeric_original", "count"),
        )
        .reset_index()
        .rename(
            columns={
                "selected_unit_original": "original_unit",
                "selected_unit_harmonized": "canonical_unit",
                "unit_harmonization_status": "harmonization_action",
            }
        )
    )
    harmonization_qc["conversion_applied"] = harmonization_qc[
        "harmonization_action"
    ].eq("converted")
    harmonization_qc["conversion_factor"] = pd.Series(
        pd.NA, index=harmonization_qc.index, dtype="Float64"
    )
    harmonization_qc["n_values_converted"] = harmonization_qc["n_values"].where(
        harmonization_qc["conversion_applied"], 0
    )
    harmonization_qc["n_values_not_convertible"] = harmonization_qc[
        "n_values"
    ].where(harmonization_qc["harmonization_action"].eq("not_convertible"), 0)
    harmonization_qc = harmonization_qc.drop(columns="n_values")
    if harmonization_qc.duplicated(
        ["canonical_analyte", "original_unit", "canonical_unit"]
    ).any():
        raise AssertionError("Unit harmonization collisions")
    harmonization_qc.to_csv(
        common.BLOCKA_QC_DIR / "01_serological_profile" / "01_labs_unit_harmonization_qc.csv", index=False
    )
    return inventory


def write_lab_coverage(labs, mapped, eligible, selected_clinical, clinical_spine, ambiguous, matched):
    coverage_rows = []
    total_patients, total_episodes = (
        clinical_spine.patient_id.nunique(),
        len(clinical_spine),
    )
    for analyte, raw in labs[mapped].groupby("canonical_analyte", dropna=False):
        sel = (
            selected_clinical[selected_clinical.canonical_analyte.eq(analyte)]
            if not selected_clinical.empty
            else selected_clinical
        )
        valid_raw = raw[eligible.reindex(raw.index, fill_value=False)]
        _, value_types = classify_result_rows(valid_raw)
        types = value_types.value_counts()
        coverage_rows.append(
            {
                "canonical_analyte": analyte,
                "lab_family": (
                    raw.lab_family.dropna().iloc[0]
                    if "lab_family" in raw and raw.lab_family.notna().any()
                    else pd.NA
                ),
                "analytic_role": (
                    raw.analytic_role.dropna().iloc[0]
                    if "analytic_role" in raw and raw.analytic_role.notna().any()
                    else pd.NA
                ),
                "n_input_records": len(raw),
                "n_valid_records": len(valid_raw),
                "n_patients_measured": valid_raw.patient_id.nunique(),
                "pct_patients_measured": (
                    100 * valid_raw.patient_id.nunique() / total_patients
                    if total_patients
                    else np.nan
                ),
                "n_clinical_episodes_measured": len(sel),
                "pct_clinical_episodes_measured": (
                    100 * len(sel) / total_episodes if total_episodes else np.nan
                ),
                "n_exact_numeric": int(types.get("exact_numeric", 0)),
                "n_censored_numeric": int(types.get("censored_numeric", 0)),
                "n_qualitative": int(types.get("qualitative", 0)),
                "n_invalid_nonresult": int(types.get("invalid_nonresult", 0)),
                "n_uninterpretable": int(types.get("uninterpretable", 0)),
                "n_units": raw.get("unit", pd.Series(dtype="object"))
                .map(_normal_unit)
                .nunique(),
                "n_unit_conflicts": int(sel.unit_conflict.sum()) if len(sel) else 0,
                "n_episode_conflicts": (
                    int((sel.result_conflict | sel.unit_conflict).sum())
                    if len(sel)
                    else 0
                ),
                "n_repeated_numeric_episode_analytes": (
                    int(sel.repeated_numeric_measurement.sum()) if len(sel) else 0
                ),
                "n_ambiguous_episode_matches": int(
                    ambiguous.reindex(raw.index, fill_value=False).sum()
                ),
                "n_unmatched_records": int(
                    (~matched).reindex(raw.index, fill_value=False).sum()
                ),
            }
        )
    pd.DataFrame(coverage_rows).to_csv(
        common.BLOCKA_TABLES_DIR / "01_serological_profile" / "01_labs_episode_coverage.csv", index=False
    )
