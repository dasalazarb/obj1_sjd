"""Comorbidity evidence and exposure definitions."""

from __future__ import annotations

import pandas as pd
from .conditions import (
    CONCOMITANT_SAID_CONDITIONS,
    Condition,
    iter_analysis_conditions,
    OTHER_IMMUNE_MEDIATED_SYSTEMIC_CONDITIONS,
    PAST_MEDICAL_HISTORY_CONDITIONS,
    RHEUMATOLOGIC_DESCRIPTIVE_CONDITIONS,
    RHEUMATOLOGIC_MANIFESTATIONS,
    RHEUMATOLOGIC_NON_SAID_CONDITIONS,
)
from .inputs import AGE_COL, normalize_binary_flag, parse_age_first_value, SEX_COL


def nullable_or(frame: pd.DataFrame) -> pd.Series:
    """Three-valued OR: true if any true, false if evaluated and none true."""
    if frame.shape[1] == 0:
        return pd.Series(pd.NA, index=frame.index, dtype="boolean")
    positives = frame.fillna(False).astype(bool).any(axis=1)
    evaluated = frame.notna().any(axis=1)
    out = pd.Series(pd.NA, index=frame.index, dtype="boolean")
    out.loc[evaluated] = positives.loc[evaluated]
    return out


def derive_condition_status(general: pd.Series, history: pd.Series, confirmed: pd.Series,
                            evaluated: pd.Series | None = None) -> pd.Series:
    """Classify rheumatologic evidence without promoting history/general flags."""
    g = general.astype("boolean").fillna(False)
    h = history.astype("boolean").fillna(False)
    c = confirmed.astype("boolean").fillna(False)
    status = pd.Series("no_comorbidity", index=general.index, dtype="string")
    status.loc[g] = "status_uncertain"
    status.loc[h] = "history_only"
    status.loc[c] = "confirmed_present"
    return status


def _source_flag(out: pd.DataFrame, column: str) -> pd.Series:
    name = f"source__{column}"
    if name not in out:
        out[name] = (normalize_binary_flag(out[column]) if column in out else
                     pd.Series(pd.NA, index=out.index, dtype="boolean"))
    return out[name]


def derive_comorbidity_indicators(raw: pd.DataFrame) -> pd.DataFrame:
    """Derive family-specific baseline indicators and retain normalized sources."""
    out = raw.copy()
    for condition in PAST_MEDICAL_HISTORY_CONDITIONS:
        # PMH blank is deliberately false only for *documented history*.  It is
        # never evidence of absence of current disease.
        flag = _source_flag(out, condition.primary[0])
        out[condition.name] = flag.fillna(False).astype("boolean")
        out[f"{condition.name}_documented_history"] = out[condition.name]
    for condition in RHEUMATOLOGIC_DESCRIPTIVE_CONDITIONS:
        general, history, confirmed = [_source_flag(out, col) for col in condition.primary]
        status = derive_condition_status(general, history, confirmed)
        out[f"{condition.name}_status"] = status
        exposed = (general.fillna(False) | history.fillna(False) |
                   confirmed.fillna(False)).astype("boolean")
        out[condition.name] = exposed
        out[f"{condition.name}_primary_exposure"] = exposed.astype(float)
    return out


def apply_exposure_definition(frame: pd.DataFrame, condition: Condition,
                              definition: str = "any_source_positive") -> pd.DataFrame:
    if definition != "any_source_positive":
        raise ValueError(f"Unsupported exposure definition: {definition}")
    out = frame.copy()
    out["exposure"] = out[condition.name].fillna(False).astype(int)
    return out


def build_baseline_comorbidity_dataset(raw: pd.DataFrame, spine: pd.DataFrame, pop: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Derive exposures once, exclusively on authoritative baseline episodes."""
    keys = ["patient_id", "clinical_episode_id"]
    raw_base = raw.loc[raw["is_clinical_baseline"].eq(True)].copy()
    if raw_base.duplicated(keys).any():
        raise ValueError("Raw canonical input has duplicate baseline episodes")
    derived = derive_comorbidity_indicators(raw_base)
    base_spine = spine.loc[spine["is_clinical_baseline"].eq(True)].copy()
    base = base_spine.merge(derived.drop(columns=["is_clinical_baseline"], errors="ignore"), on=keys,
                            how="left", validate="one_to_one")
    pop_cols = pop[[*keys, "pop_status", "essdai_total"]].drop_duplicates(keys)
    base = base.merge(pop_cols, on=keys, how="left", validate="one_to_one")
    base = base.rename(columns={"clinical_episode_id": "clinical_baseline_episode_id_source",
        "clinical_anchor_date": "clinical_baseline_date_source", "pop_status": "baseline_pop",
        "essdai_total": "baseline_essdai", "age_at_visit": "age_baseline"})
    # Preserve required canonical names and assert their equality to the baseline row.
    base["clinical_baseline_episode_id"] = base["clinical_baseline_episode_id_source"]
    base["clinical_baseline_date"] = base["clinical_baseline_date_source"]
    if AGE_COL in base and "age_baseline" not in base: base["age_baseline"] = parse_age_first_value(base[AGE_COL])
    if SEX_COL in base and "sex" not in base: base["sex"] = base[SEX_COL]
    pmh = [c.name for c in PAST_MEDICAL_HISTORY_CONDITIONS]
    for name in [c.name for c in iter_analysis_conditions()]:
        if name not in base: base[name] = pd.Series(False, index=base.index, dtype="boolean")
        base[name] = base[name].fillna(False).astype("boolean")
    families = {
      "general_medical": pmh,
      "rheumatologic_non_said": [c.name for c in RHEUMATOLOGIC_NON_SAID_CONDITIONS],
      "concomitant_said": [c.name for c in CONCOMITANT_SAID_CONDITIONS],
      "other_immune_mediated_systemic": [c.name for c in OTHER_IMMUNE_MEDIATED_SYSTEMIC_CONDITIONS],
      "sjd_associated_manifestations": [c.name for c in RHEUMATOLOGIC_MANIFESTATIONS]}
    for family, names in families.items():
        base[f"n_{family}"] = base[names].astype(int).sum(axis=1)
        base[f"any_{family}"] = base[f"n_{family}"].gt(0).astype("boolean")
    base["concomitant_said_any"] = base["any_concomitant_said"]
    base["any_other_immune_mediated_systemic"] = base["any_other_immune_mediated_systemic"]
    base["any_sjd_associated_manifestation"] = base["any_sjd_associated_manifestations"]
    all_names = [c.name for c in iter_analysis_conditions()]
    base["n_total_conditions"] = base[all_names].astype(int).sum(axis=1)
    base["any_condition"] = base["n_total_conditions"].gt(0).astype("boolean")
    if base["patient_id"].duplicated().any(): raise ValueError("Baseline is not one row per patient")
    return base, pd.DataFrame(columns=[*keys, "n_source_rows"]), 0
