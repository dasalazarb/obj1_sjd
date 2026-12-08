"""Quality checks and diagnostic summaries."""

from __future__ import annotations

from typing import Any, Iterable, Sequence
import numpy as np
import pandas as pd
from .conditions import CONDITION_NAMES, iter_analysis_conditions, PROHIBITED_SOURCE_PREFIXES
from .inputs import normalize_binary_flag, _UNRECOGNIZED
from .risk_sets import ALL_DOMAINS, DOMAIN_EVALUABLE


def _nonnegative_interval_errors(
    estimate: Sequence[float], lower: Sequence[float], upper: Sequence[float]
) -> np.ndarray:
    """Return matplotlib-compatible CI distances, guarding round-off error.

    Matplotlib rejects even tiny negative error distances. Confidence interval
    distances are clipped at zero after validating the bound ordering.
    """
    estimate_array = np.asarray(estimate, dtype=float)
    lower_array = np.asarray(lower, dtype=float)
    upper_array = np.asarray(upper, dtype=float)
    finite = np.isfinite(estimate_array) & np.isfinite(lower_array) & np.isfinite(upper_array)
    if np.any(lower_array[finite] > upper_array[finite]):
        raise ValueError("Confidence interval lower bound exceeds upper bound")
    return np.vstack((np.maximum(estimate_array - lower_array, 0.0),
                      np.maximum(upper_array - estimate_array, 0.0)))


def run_qc_checks(base: pd.DataFrame, long: pd.DataFrame, severe: pd.DataFrame, new_domain: pd.DataFrame, domain_audit: pd.DataFrame) -> dict[str, Any]:
    if base["patient_id"].isna().any() or base["patient_id"].duplicated().any(): raise ValueError("Invalid baseline patient identity")
    if not base["clinical_baseline_episode_id_source"].eq(base["clinical_baseline_episode_id"]).all(): raise ValueError("Baseline episode mismatch")
    if not base["clinical_baseline_date_source"].eq(base["clinical_baseline_date"]).all(): raise ValueError("Baseline date mismatch")
    if long.duplicated(["patient_id", "clinical_episode_id"]).any(): raise ValueError("Duplicate patient episode")
    for col in CONDITION_NAMES + ALL_DOMAINS + list(DOMAIN_EVALUABLE.values()):
        source = base[col] if col in base else long[col]
        if str(source.dtype) != "boolean": raise TypeError(f"{col} is not nullable boolean")
    if len(domain_audit):
        if ((domain_audit["baseline_active"] == True) & domain_audit["domain_event_date"].notna()).any(): raise ValueError("Baseline-active domain counted as new")  # noqa: E712
        if ((~domain_audit["baseline_evaluable"]) & domain_audit["at_risk"]).any():
            raise ValueError("Baseline-unevaluable domain entered the new-domain risk set")
        if (domain_audit["domain_event_date"].notna() & ~domain_audit["at_risk"]).any():
            raise ValueError("New-domain event occurred outside its domain-specific risk set")
    both = int((base["fibromyalgia"].eq(True) & base["depression"].eq(True)).sum())
    return {"n_fibromyalgia_and_depression": both, "sum_condition_prevalences_pct": float(100*base[CONDITION_NAMES].eq(True).sum().sum()/len(base)) if len(base) else np.nan}


def missingness_table(base: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for group, data in [("Overall", base), *[(p, base[base["baseline_pop"].eq(p)]) for p in ("Pop1","Pop2","Pop3","Unclassifiable")]]:
        for col in CONDITION_NAMES + ["baseline_essdai", "age_baseline", "sex"]:
            rows.append({"group":group,"variable":col,"n_total":len(data),"n_missing":int(data[col].isna().sum()),"pct_missing":100*data[col].isna().mean() if len(data) else np.nan})
    return pd.DataFrame(rows)


def source_mapping(raw_columns: Iterable[str]) -> pd.DataFrame:
    raw_columns=set(raw_columns); rows=[]
    for c in list(iter_analysis_conditions()):
        prohibited=[x for x in (*c.primary,*c.detail_columns) if x.startswith(PROHIBITED_SOURCE_PREFIXES)]
        if prohibited: raise AssertionError(f"Prohibited source selected: {prohibited}")
        rows.append({"condition":c.name,"condition_family":c.condition_family,
          "clinical_category":c.clinical_category,"source_columns":"|".join(c.primary),
          "status_definition":("documented_history=True only when PMH source is positive; blank means no documented history"
             if c.condition_family=="general_medical" else
             "primary exposure = general OR history OR confirmed; detailed status retained for audit"),
          "availability":"available" if any(x in raw_columns for x in c.primary) else "unavailable"})
    return pd.DataFrame(rows)


def source_qc(raw: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for c in iter_analysis_conditions():
        for col in c.primary:
            exists=col in raw
            normalized=normalize_binary_flag(raw[col]) if exists else pd.Series(dtype="boolean")
            unrec=[x for x in _UNRECOGNIZED if x["source_column"]==col]
            rows.append({"condition":c.name,"condition_family":c.condition_family,"source_column":col,
              "source_exists":exists,"n_nonmissing":int(raw[col].notna().sum()) if exists else 0,
              "n_yes":int(normalized.eq(True).sum()),"n_no":int(normalized.eq(False).sum()),
              "n_unrecognized":len(unrec),"unique_unrecognized_values":"|".join(sorted({x["original_value"] for x in unrec}))})
    return pd.DataFrame(rows)


def condition_prevalence_qc(base: pd.DataFrame) -> pd.DataFrame:
    """Reconcile the one canonical exposure over the full and Pop subsets."""
    classified = base["baseline_pop"].isin(("Pop1", "Pop2", "Pop3"))
    rows = []
    for condition in iter_analysis_conditions():
        positive = base[condition.name].fillna(False).astype(bool)
        pop_counts = [int((positive & base["baseline_pop"].eq(pop)).sum())
                      for pop in ("Pop1", "Pop2", "Pop3")]
        n_classified = int((positive & classified).sum())
        pop_sum = sum(pop_counts)
        rows.append({
            "condition": condition.name,
            "condition_family": condition.condition_family,
            "n_positive_full_cohort": int(positive.sum()),
            "n_positive_pop_classified": n_classified,
            "n_pop1": pop_counts[0], "n_pop2": pop_counts[1], "n_pop3": pop_counts[2],
            "sum_positive_pop": pop_sum,
            "overall_pop_consistency_flag": n_classified == pop_sum,
        })
    return pd.DataFrame(rows)
