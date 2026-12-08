"""Visit-level Pop classification and missingness."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
import config


ESSDAI_TOTAL_CANDIDATES = ["essdai__essdai_total_score"]
ESSPRI_OBSERVED_COMPONENTS = {
    "dryness": "esspri_questionnaire__dryness",
    "fatigue": "esspri_questionnaire__fatigue",
    "pain": "esspri_questionnaire__pain",
}
ESSPRI_COMPONENTS = list(ESSPRI_OBSERVED_COMPONENTS.values())
MISSINGNESS_MARKERS = {
    "ESSDAI and ESSPRI available": "o",
    "missing ESSDAI; ESSPRI <5": "v",
    "missing ESSDAI; ESSPRI >=5": "^",
    "missing ESSPRI; ESSDAI <5": "s",
    "missing ESSPRI; ESSDAI >=5": "P",
    "missing ESSDAI and ESSPRI": "X",
}
MISSINGNESS_ORDER = list(MISSINGNESS_MARKERS)
MISSING_STRINGS = config.MISSING_STRINGS
DISPLAY = {"Unclassifiable": "Unclassified", "Pop1": "Pop1", "Pop2": "Pop2", "Pop3": "Pop3", "Overall": "Overall"}


def is_missing(value: object) -> bool:
    if pd.isna(value):
        return True
    return str(value).strip().lower() in MISSING_STRINGS


def numeric_from_first_number(series: pd.Series) -> pd.Series:
    extracted = series.astype("string").str.extract(r"([-+]?\d*\.?\d+)", expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def first_nonmissing(s: pd.Series) -> Any:
    values = s.dropna()
    return values.iloc[0] if len(values) else np.nan


def compute_esspri_from_components(dry: pd.Series, fatigue: pd.Series, pain: pd.Series) -> pd.Series:
    comp_df = pd.concat([dry, fatigue, pain], axis=1)
    comp_df.columns = ["dryness", "fatigue", "pain"]
    return comp_df.mean(axis=1).where(comp_df.notna().all(axis=1), np.nan)


def classify_pop(essdai_total: object, esspri_total: object) -> str:
    essdai_missing = pd.isna(essdai_total)
    esspri_missing = pd.isna(esspri_total)
    if not essdai_missing and float(essdai_total) >= config.ESSDAI_SEVERE:
        return "Pop1"
    if not essdai_missing and float(essdai_total) < config.ESSDAI_SEVERE and not esspri_missing and float(esspri_total) >= config.ESSPRI_THRESHOLD:
        return "Pop2"
    if not essdai_missing and float(essdai_total) < config.ESSDAI_SEVERE and not esspri_missing and float(esspri_total) < config.ESSPRI_THRESHOLD:
        return "Pop3"
    return "Unclassifiable"


def visit_missingness_label(essdai_total: object, esspri_total: object) -> str:
    """Label ESSDAI/ESSPRI availability and threshold side for plot markers."""
    essdai_missing = pd.isna(essdai_total)
    esspri_missing = pd.isna(esspri_total)
    if essdai_missing and esspri_missing:
        return "missing ESSDAI and ESSPRI"
    if essdai_missing:
        return "missing ESSDAI; ESSPRI >=5" if float(esspri_total) >= config.ESSPRI_THRESHOLD else "missing ESSDAI; ESSPRI <5"
    if esspri_missing:
        return "missing ESSPRI; ESSDAI >=5" if float(essdai_total) >= config.ESSDAI_SEVERE else "missing ESSPRI; ESSDAI <5"
    return "ESSDAI and ESSPRI available"


def label_visit(visit_number: int) -> str:
    return "Baseline" if int(visit_number) == 0 else f"Visit {int(visit_number)}"


def q(values: pd.Series, percentile: float) -> float:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    return float(vals.quantile(percentile)) if len(vals) else np.nan


def unclassifiable_reason(row: pd.Series, suffix: str = "") -> str:
    essdai_missing = pd.isna(row["essdai_total"])
    esspri_missing = pd.isna(row["esspri_total"])
    if essdai_missing and esspri_missing:
        return f"missing ESSDAI and ESSPRI{suffix}"
    if essdai_missing:
        return f"missing ESSDAI{suffix}"
    if not essdai_missing and float(row["essdai_total"]) < config.ESSDAI_SEVERE and esspri_missing:
        return f"missing ESSPRI{suffix} with ESSDAI <5" if suffix else "missing ESSPRI with ESSDAI <5"
    return "not classifiable by ESSDAI/ESSPRI rule"
