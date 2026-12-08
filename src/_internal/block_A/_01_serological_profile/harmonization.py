"""Serology result tokens, value types and unit comparability."""

from __future__ import annotations

import re
from typing import Any
import numpy as np
import pandas as pd
from .schema import _coerce_analyte_output_schema, _column


POSITIVE = re.compile(r"\b(positive|pos|reactive|detected|present)\b", re.I)
NEGATIVE = re.compile(
    r"\b(negative|neg|non[- ]?reactive|not detected|absent|none detected)\b", re.I
)
LOW = re.compile(r"\b(low|below)\b", re.I)
HIGH = re.compile(r"\b(high|above)\b", re.I)
ABNORMAL = re.compile(r"\b(abnormal)\b", re.I)
NORMAL = re.compile(r"\b(normal|within (?:the )?(?:reference )?range)\b", re.I)
INVALID_MAPPING = re.compile(
    r"unmapped|invalid|excluded|reject|no[_ ]?mapping|ambiguous", re.I
)
INVALID_RESULT_TOKENS = {
    "",
    ":",
    "-",
    "--",
    "not tested",
    "not performed",
    "not done",
    "cancelled",
    "canceled",
    "unable to perform",
    "unable to report",
    "insufficient sample",
    "insufficient specimen",
    "see comment",
    "see note",
    "pending",
    "test not performed",
}
# This is deliberately a small, auditable nomenclature map, not an inferred
# conversion table.  Keys and values are normalized by ``_normal_unit``.
UNIT_ALIASES = {
    "k/mcl": "k/ul",
    "k/ul": "k/ul",
    "m/mcl": "m/ul",
    "m/ul": "m/ul",
    "mciu/ml": "uiu/ml",
    "uiu/ml": "uiu/ml",
}
# Canonical units are explicitly declared for safe aliases.  An analyte/unit
# combination absent here is retained, but is not made cross-unit comparable.
CANONICAL_UNIT_MAP = {
    ("wbc", "k/mcl"): "k/ul",
    ("wbc", "k/ul"): "k/ul",
    ("rbc", "m/mcl"): "m/ul",
    ("rbc", "m/ul"): "m/ul",
}
UNIT_CONVERSIONS: dict[tuple[str, str, str], float] = {}
METHOD_DEPENDENT_ANALYTES = {
    "ana",
    "anti-dsdna",
    "anti_dsdna",
    "anti-tpo",
    "anti_tpo",
    "urine rbc",
    "urine_rbc",
    "urine wbc",
    "urine_wbc",
    "urobilinogen",
}


def _normal_unit(value: Any) -> Any:
    return (
        pd.NA
        if pd.isna(value) or not str(value).strip()
        else re.sub(r"\s+", " ", str(value).strip()).casefold()
    )


def _comparable_unit(value: Any) -> Any:
    unit = _normal_unit(value)
    return UNIT_ALIASES.get(unit, unit) if pd.notna(unit) else pd.NA


def harmonize_selected_units(selected: pd.DataFrame) -> pd.DataFrame:
    """Add provenance-preserving, explicitly governed numeric harmonization."""
    out = selected.copy()
    original_unit = _column(out, "selected_unit").astype("string")
    original_value = pd.to_numeric(
        _column(out, "selected_value_numeric"), errors="coerce"
    )
    harmonized_units, harmonized_values, statuses = [], [], []
    for analyte, unit_raw, value, conflict in zip(
        _column(out, "lab_id"),
        original_unit,
        original_value,
        _column(out, "unit_conflict", False),
    ):
        analyte_key = str(analyte).strip().casefold()
        unit = _normal_unit(unit_raw)
        if bool(conflict):
            canonical, converted, status = pd.NA, np.nan, "unit_conflict"
        elif pd.isna(unit):
            canonical, converted, status = pd.NA, np.nan, "missing_unit"
        else:
            canonical = CANONICAL_UNIT_MAP.get((analyte_key, unit))
            if canonical is not None:
                converted = value
                status = "alias_normalized" if canonical != unit else "same_as_canonical"
            elif analyte_key in METHOD_DEPENDENT_ANALYTES:
                converted, status = np.nan, "not_convertible"
                canonical = pd.NA
            else:
                # A sole observed unit is its own canonical unit.  Cross-unit
                # analytes are invalidated below, unless every unit is a safe alias.
                canonical = UNIT_ALIASES.get(unit, unit)
                converted = value
                status = (
                    "alias_normalized" if canonical != unit else "same_as_canonical"
                )
        harmonized_units.append(canonical)
        harmonized_values.append(converted)
        statuses.append(status)
    out["selected_unit_original"] = original_unit
    out["selected_value_numeric_original"] = original_value
    out["selected_unit_harmonized"] = pd.Series(harmonized_units, index=out.index)
    out["selected_value_numeric_harmonized"] = pd.Series(
        harmonized_values, index=out.index
    )
    out["unit_harmonization_status"] = pd.Series(statuses, index=out.index)

    # Never silently choose among genuinely different units across episodes.
    for analyte, indexes in out.groupby("lab_id", dropna=False).groups.items():
        units = {
            _normal_unit(x)
            for x in out.loc[indexes, "selected_unit_original"].dropna()
        }
        comparable = {UNIT_ALIASES.get(x, x) for x in units}
        if len(comparable) > 1:
            safe = out.loc[indexes, "unit_harmonization_status"].isin(
                ["converted"]
            ) | out.loc[indexes, "selected_unit_original"].map(
                lambda x: (str(analyte).strip().casefold(), _normal_unit(x))
                in CANONICAL_UNIT_MAP
            )
            unsafe = pd.Index(indexes)[~safe.to_numpy()]
            out.loc[unsafe, "selected_unit_harmonized"] = pd.NA
            out.loc[unsafe, "selected_value_numeric_harmonized"] = np.nan
            out.loc[unsafe, "unit_harmonization_status"] = "not_convertible"
    return _coerce_analyte_output_schema(out)


def _text(row: pd.Series, name: str) -> str:
    value = row.get(name)
    return "" if pd.isna(value) else str(value).strip()


def _normalize_result_token(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().casefold()


def _is_invalid_result_token(value: Any) -> bool:
    return _normalize_result_token(value) in INVALID_RESULT_TOKENS


def _is_invalid_nonresult(row: pd.Series) -> bool:
    """Identify administrative placeholders without overriding numeric evidence."""
    exact = pd.to_numeric(
        pd.Series([row.get("result_numeric_exact")]), errors="coerce"
    ).iloc[0]
    bound = pd.to_numeric(
        pd.Series([row.get("result_numeric_bound")]), errors="coerce"
    ).iloc[0]
    return bool(
        pd.isna(exact)
        and pd.isna(bound)
        and all(
            _is_invalid_result_token(row.get(column))
            for column in ("result_raw", "result_text", "reported_interpretation")
        )
    )


def _value_type(row: pd.Series) -> str:
    if pd.notna(
        pd.to_numeric(
            pd.Series([row.get("result_numeric_exact")]), errors="coerce"
        ).iloc[0]
    ):
        return "exact_numeric"
    operator = _text(row, "result_operator")
    bound = pd.to_numeric(
        pd.Series([row.get("result_numeric_bound")]), errors="coerce"
    ).iloc[0]
    if operator in {"<", "<=", ">", ">="} and pd.notna(bound):
        return "censored_numeric"
    if _is_invalid_nonresult(row):
        return "invalid_nonresult"
    if any(
        _text(row, c) for c in ("result_text", "result_raw", "reported_interpretation")
    ):
        return "qualitative"
    return "uninterpretable"


def classify_result_rows(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Vectorized equivalent of the scalar nonresult and value-type rules."""
    exact = pd.to_numeric(_column(frame, "result_numeric_exact"), errors="coerce")
    bound = pd.to_numeric(_column(frame, "result_numeric_bound"), errors="coerce")
    tokens = [_column(frame, name).map(_normalize_result_token)
              for name in ("result_raw", "result_text", "reported_interpretation")]
    invalid = exact.isna() & bound.isna()
    has_text = pd.Series(False, index=frame.index, dtype=bool)
    for token in tokens:
        invalid &= token.isin(INVALID_RESULT_TOKENS)
        has_text |= token.ne("")
    operator = _column(frame, "result_operator").map(_normalize_result_token)
    censored = operator.isin({"<", "<=", ">", ">="}) & bound.notna()
    kinds = pd.Series(
        np.select([exact.notna().to_numpy(dtype=bool, na_value=False),
                   censored.to_numpy(dtype=bool, na_value=False),
                   invalid.to_numpy(dtype=bool, na_value=False),
                   has_text.to_numpy(dtype=bool, na_value=False)],
                  ["exact_numeric", "censored_numeric", "invalid_nonresult", "qualitative"],
                  default="uninterpretable"),
        index=frame.index, dtype="object",
    )
    return invalid.astype(bool), kinds


def _reference_status(row: pd.Series) -> Any:
    """Interpret only explicit evidence or the row's contemporaneous range."""
    for candidate in (
        _text(row, "reported_interpretation"),
        _text(row, "result_text"),
        _text(row, "result_raw"),
    ):
        if NEGATIVE.search(candidate):
            return "negative"
        if POSITIVE.search(candidate):
            return "positive"
        if LOW.search(candidate):
            return "low"
        if HIGH.search(candidate):
            return "high"
        if ABNORMAL.search(candidate):
            return "abnormal"
        if NORMAL.search(candidate):
            return "normal"
    value = pd.to_numeric(
        pd.Series([row.get("result_numeric_exact")]), errors="coerce"
    ).iloc[0]
    low = pd.to_numeric(pd.Series([row.get("reference_low")]), errors="coerce").iloc[0]
    high = pd.to_numeric(pd.Series([row.get("reference_high")]), errors="coerce").iloc[
        0
    ]
    if pd.notna(value) and pd.notna(low) and value < low:
        return "low"
    if pd.notna(value) and pd.notna(high) and value > high:
        return "high"
    if pd.notna(value) and (pd.notna(low) or pd.notna(high)):
        return "within_range"
    return "uninterpretable"
