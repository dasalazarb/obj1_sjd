"""Parsing and extraction of observed lab representations."""

from __future__ import annotations

import re
import pandas as pd
from .inputs import join_lab_context, lab_stem


REPRESENTATIONS = {
    "value_column": "__value", "text_column": "__text",
    "reference_status_column": "__reference_status", "unit_column": "__unit",
    "measurement_date_column": "__measurement_date",
    "days_from_anchor_column": "__days_from_anchor",
    "n_measurements_column": "__n_measurements", "conflict_column": "__conflict",
    "selection_status_column": "__selection_status", "episode_status_column": "__episode_status",
}
BINARY_CODES = {"positive": "positive", "pos": "positive", "negative": "negative",
                "neg": "negative", "reactive": "positive", "nonreactive": "negative",
                "non-reactive": "negative"}
PLACEHOLDERS = {"", "unknown", "not reported", "not_reported", "uninterpretable",
                "indeterminate", "n/a", "na", "not tested", "not_tested", "not obtained"}
ORDINAL_CODES = {"negative", "neg", "trace", "1+", "2+", "3+", "4+"}
CENSOR = re.compile(r"^(<=|>=|<|>|≤|≥)\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(%)?$")


def _norm(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def parse_result(value: object, rule: dict | None = None) -> dict:
    """Describe a token, never impute a censored value or interpret free text.

    Lexically recognized binary tokens remain unapproved until assay review.
    Only approved assay-specific ordinal lists confer ordinal meaning.
    """
    rule = rule or {}
    if pd.isna(value) or _norm(value) in PLACEHOLDERS:
        return {"kind": "missing", "category": None}
    token = _norm(value)
    match = CENSOR.fullmatch(token)
    if match:
        operator = match[1].replace("≤", "<=").replace("≥", ">=")
        return {"kind": "censored_left" if operator.startswith("<") else "censored_right",
                "operator": operator, "bound": float(match[2]), "bound_unit": "%" if match[3] else "",
                "category": None}
    ordinal = [_norm(x) for x in rule.get("ordinal_categories", [])]
    if rule.get("approval_status") == "approved" and token in ordinal:
        return {"kind": "ordinal_approved", "category": token, "order": ordinal.index(token)}
    if token in BINARY_CODES:
        return {"kind": "binary_code", "category": BINARY_CODES[token]}
    if token in ORDINAL_CODES:
        return {"kind": "ordinal_pending", "category": None}
    return {"kind": "unstructured_review", "category": None}


def _valid_mask(series: pd.Series | None, index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(False, index=index, dtype=bool)
    return series.notna() & ~series.astype("string").str.strip().eq("").fillna(False)


def _values(series: pd.Series | None) -> list:
    if series is None:
        return []
    return series.loc[_valid_mask(series, series.index)].map(
        lambda x: x.strip() if isinstance(x, str) else x).drop_duplicates().tolist()


def _display(values: list) -> str:
    return " | ".join(map(str, values[:20]))


def _safe_code(value: object) -> str:
    """Export allowlisted lexical codes; arbitrary comments may contain PHI."""
    parsed = parse_result(value)
    token = _norm(value)
    if token in BINARY_CODES or token in ORDINAL_CODES or token in PLACEHOLDERS:
        return token.upper()
    if parsed["kind"].startswith("censored"):
        return parsed["kind"]  # Bounds stay internal; counts suffice for text review.
    return "[UNSTRUCTURED_TEXT_REDACTED]"


def extract_lab_representations(master: pd.DataFrame, context: pd.DataFrame | None = None) -> tuple[list[dict], pd.DataFrame, dict]:
    frame, info = join_lab_context(master, context)
    representations = []
    for lab in sorted({stem for c in master if (stem := lab_stem(c))}):
        columns = {name: f"{lab}{suffix}" if f"{lab}{suffix}" in frame else ""
                   for name, suffix in REPRESENTATIONS.items()}
        representations.append({"lab": lab, **columns})
    return representations, frame, info
