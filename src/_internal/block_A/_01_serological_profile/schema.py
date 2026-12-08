"""Serology identifiers and output schemas."""

from __future__ import annotations

import re
from typing import Any
import pandas as pd


KEY = ["patient_id", "clinical_episode_id"]
WIDE_SPINE_COLUMNS = [
    "patient_id",
    "clinical_episode_id",
    "clinical_anchor_date",
    "clinical_visit_number",
    "clinical_visit",
    "visit_type",
    "episode_start_date",
    "episode_end_date",
    "clinical_baseline_episode_id",
    "clinical_baseline_date",
    "is_clinical_baseline",
    "time_since_clinical_baseline_days",
    "time_since_clinical_baseline_years",
]
MATCH_KEY = ["_patient_id_match", "clinical_episode_id"]
ANALYTE_KEY = KEY + ["lab_id"]
BASELINE_FEATURES = [
    "baseline_anti_ro_ssa",
    "baseline_anti_la_ssb",
    "baseline_ana",
    "baseline_rf",
    "baseline_cryoglobulinemia",
    "baseline_low_c4",
    "baseline_leukopenia",
]
QC_DETAIL = [
    "_lab_record_id",
    "patient_id",
    "patient_id__eda_source",
    "clinical_episode_id",
    "clinical_anchor_date",
    "clinical_visit",
    "visit_type",
    "lab_id",
    "canonical_analyte",
    "order_name_original",
    "cluster_name_original",
    "lab_family",
    "analytic_role",
    "lab_date",
    "days_from_clinical_anchor",
    "result_raw",
    "result_numeric_exact",
    "result_operator",
    "result_numeric_bound",
    "result_text",
    "unit",
    "reference_range_raw",
    "reference_low",
    "reference_high",
    "reported_interpretation",
    "order_identifier",
    "specimen_datetime",
    "assay",
    "reason_for_review",
]
LEGACY_QC_DETAIL = [
    column
    for column in QC_DETAIL
    if column
    not in {
        "_lab_record_id",
        "patient_id__eda_source",
        "clinical_visit",
        "visit_type",
        "analytic_role",
        "reference_low",
        "reference_high",
    }
]


def _bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False)
    return (
        series.astype("string").str.strip().str.lower().isin({"true", "1", "yes", "y"})
    )


def _normalize_patient_id(series: pd.Series) -> pd.Series:
    """Reproduce the EDA patient-ID normalization used at the integration boundary."""
    normalized = (
        series.astype("string")
        .str.strip()
        .str.replace(r"[-/\\\s]", "", regex=True)
        .str.replace(r"^0+", "", regex=True)
    )
    return normalized.mask(normalized.isin(["", "nan", "None"]))


def _column(frame: pd.DataFrame, name: str, default: Any = pd.NA) -> pd.Series:
    return frame[name] if name in frame else pd.Series(default, index=frame.index)


def _coerce_analyte_output_schema(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the stable, semantic schema for the analyte-level artifact."""
    out = frame.copy()
    integer_columns = [
        "clinical_visit_number",
        "selected_days_from_clinical_anchor",
        "n_measurements_in_episode",
        "n_valid_measurements_in_episode",
    ]
    numeric_columns = [
        "selected_value_numeric",
        "selected_numeric_bound",
        "selected_reference_low",
        "selected_reference_high",
        "selected_reference_bound",
        "episode_numeric_min",
        "episode_numeric_max",
        "episode_numeric_median",
        "episode_numeric_range",
        "selected_value_numeric_original",
        "selected_value_numeric_harmonized",
    ]
    boolean_columns = [
        "clinical_visit",
        "same_day_conflict",
        "same_day_multiple_measurements",
        "repeated_numeric_measurement",
        "true_result_conflict",
        "unit_conflict",
        "result_conflict",
        "invalid_tokens_filtered_from_competition",
        "conflict_resolved_by_invalid_token_filter",
    ]
    datetime_columns = [
        "clinical_anchor_date",
        "episode_start_date",
        "episode_end_date",
        "selected_lab_date",
    ]
    string_columns = [
        "patient_id",
        "clinical_episode_id",
        "lab_id",
        "canonical_analyte",
        "order_name_original",
        "cluster_name_original",
        "lab_family",
        "analytic_role",
        "selected_value_type",
        "selected_operator",
        "selected_value_text",
        "selected_reported_interpretation",
        "selected_unit",
        "selected_unit_original",
        "selected_unit_harmonized",
        "unit_harmonization_status",
        "selected_reference_range_raw",
        "selected_reference_operator",
        "selected_reference_status",
        "selection_status",
        "selected_episode_match_method",
        "source_protocol",
        "visit_type",
    ]
    for column in integer_columns:
        if column in out:
            out[column] = (
                pd.to_numeric(out[column], errors="coerce").round().astype("Int64")
            )
    for column in numeric_columns:
        if column in out:
            out[column] = pd.to_numeric(out[column], errors="coerce").astype("Float64")
    for column in boolean_columns:
        if column in out:
            out[column] = out[column].astype("boolean")
    for column in datetime_columns:
        if column in out:
            out[column] = pd.to_datetime(out[column], errors="coerce")
    for column in string_columns:
        if column in out:
            out[column] = out[column].astype("string")
    return out


def _coerce_wide_output_schema(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply explicit types to structural and dynamically named wide columns."""
    integer_columns = {
        "clinical_visit_number",
        "time_since_clinical_baseline_days",
    }
    boolean_columns = {"clinical_visit", "is_clinical_baseline", *BASELINE_FEATURES}
    datetime_columns = {
        "clinical_anchor_date",
        "episode_start_date",
        "episode_end_date",
        "clinical_baseline_date",
    }
    string_columns = {
        "patient_id",
        "clinical_episode_id",
        "visit_type",
        "clinical_baseline_episode_id",
    }

    def coerce(column: str) -> pd.Series:
        values = frame[column]
        if column in integer_columns or column.endswith(
            ("__days_from_anchor", "__n_measurements")
        ):
            return pd.to_numeric(values, errors="coerce").round().astype("Int64")
        if column == "time_since_clinical_baseline_years" or column.endswith(
            "__value"
        ):
            return pd.to_numeric(values, errors="coerce").astype("Float64")
        if column in boolean_columns or column.endswith(
            (
                "__conflict",
                "__ever_positive_through_episode",
                "__known_through_episode",
            )
        ):
            return values.astype("boolean")
        if column in datetime_columns or column.endswith("__measurement_date"):
            return pd.to_datetime(values, errors="coerce")
        if column in string_columns or column.endswith(
            (
                "__text",
                "__unit",
                "__reference_status",
                "__selection_status",
                "__matching_strategy",
                "__episode_status",
                "__patient_consensus_value",
                "__asof_value",
            )
        ):
            return values.astype("string")
        return values

    # Construct once from typed Series rather than repeatedly inserting dynamic
    # lab columns, which would recreate the fragmentation this boundary prevents.
    return pd.DataFrame({column: coerce(column) for column in frame.columns})


def _object_dtype_columns(frame: pd.DataFrame) -> list[str]:
    """Return columns whose Parquet representation would require inference."""
    return [column for column in frame.columns if frame[column].dtype == "object"]


def _slug(value: object) -> str:
    """Return a deterministic identifier component for BTRIS nomenclature."""
    text = "" if pd.isna(value) else str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")
