"""Longitudinal and incident comorbidity risk sets."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
import config
from .conditions import Condition, iter_analysis_conditions, RHEUMATOLOGIC_DESCRIPTIVE_CONDITIONS


# The deployed analytic extract contains only this total-score field.  Keep one
# explicit source of truth rather than requiring an unavailable alias.  The
# ``*_raw_qc`` output is retained for schema compatibility and is
# therefore an identical audit copy of the primary value in this extract.
ESSDAI_PRIMARY_COL = "essdai_total"  # canonical upstream episode-level score
# Section 5 progression uses the same moderate-to-severe threshold as Pop 1.
SEVERE_THRESHOLD = config.ESSDAI_SEVERE
SPARSE_EXPOSURE_THRESHOLD = 10
ORGAN_DOMAINS = [
    "eg_constitutional_active", "eg_lymphadenopathy_active", "eg_articular_active",
    "eg_cutaneous_active", "eg_pulmonary_active", "eg_renal_active",
    "eg_muscular_active", "eg_pns_active", "eg_cns_active",
    "eg_hematologic_active",
]
ALL_DOMAINS = ORGAN_DOMAINS + ["eg_biological_active"]
DOMAIN_EVALUABLE = {domain: domain.removesuffix("_active") + "_evaluable" for domain in ALL_DOMAINS}


def build_longitudinal_essdai_dataset(raw: pd.DataFrame, spine: pd.DataFrame, pop: pd.DataFrame, domains: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Merge validated upstream outcomes by canonical episode identity."""
    keys = ["patient_id", "clinical_episode_id"]
    popcols = pop[[*keys, "essdai_total", "pop_status"]].drop_duplicates(keys)
    long = spine.merge(popcols, on=keys, how="left", validate="one_to_one")
    long = long.merge(domains, on=keys, how="left", validate="one_to_one")
    status_cols = [f"{c.name}_status" for c in RHEUMATOLOGIC_DESCRIPTIVE_CONDITIONS if f"{c.name}_status" in base]
    burden_cols = [c for c in base if c.startswith(("n_", "any_")) or c == "concomitant_said_any"]
    bcols = ["patient_id", "baseline_essdai", "baseline_pop", "age_baseline", "sex",
             *[c.name for c in iter_analysis_conditions()], *status_cols, *burden_cols]
    bcols = list(dict.fromkeys(c for c in bcols if c in base))
    long = long.drop(columns=["sex"], errors="ignore").merge(base[bcols], on="patient_id", how="left", validate="many_to_one")
    if long.duplicated(keys).any(): raise ValueError("Duplicate canonical patient episode")
    valid = long["essdai_total"].dropna()
    if not valid.between(0, 123).all(): raise ValueError("Canonical ESSDAI outside 0..123")
    return long


def build_severe5_survival_dataset(long: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for pid,g in long.groupby("patient_id"):
        b=base.loc[base.patient_id.eq(pid)].iloc[0]
        follow=g.loc[(g.clinical_anchor_date > b.clinical_baseline_date) & g.essdai_total.notna()].sort_values("clinical_anchor_date")
        if pd.isna(b.baseline_essdai) or b.baseline_essdai >= SEVERE_THRESHOLD or follow.empty: continue
        events=follow.loc[follow.essdai_total >= SEVERE_THRESHOLD]
        event_date=events.clinical_anchor_date.iloc[0] if len(events) else pd.NaT
        last=follow.clinical_anchor_date.max(); end=event_date if pd.notna(event_date) else last
        row=b.to_dict(); row.update(last_evaluable_date=last,event_date=event_date,
          followup_days=(end-b.clinical_baseline_date).days,severe5_event=int(pd.notna(event_date)))
        rows.append(row)
    out=pd.DataFrame(rows); out["followup_years"]=out.get("followup_days",pd.Series(dtype=float))/365.25
    if len(out) and (out.followup_days < 0).any(): raise ValueError("Negative severe-event follow-up")
    return out


def build_new_domain_survival_dataset(long: pd.DataFrame, base: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    patient_rows=[]; domain_rows=[]
    for pid,g in long.sort_values("clinical_anchor_date").groupby("patient_id"):
        baseline=g.loc[g.is_clinical_baseline.eq(True)]
        if len(baseline)!=1: continue
        b=baseline.iloc[0]; follow=g.loc[g.clinical_anchor_date > b.clinical_baseline_date]
        event_candidates=[]; censor_dates=[]; n_risk=0
        for domain in ALL_DOMAINS:
            evcol=DOMAIN_EVALUABLE[domain]
            baseline_eval=bool(b[evcol]) if pd.notna(b[evcol]) else False
            baseline_active=bool(b[domain]) if baseline_eval else pd.NA
            eval_follow=follow.loc[follow[evcol].eq(True)] if baseline_eval and not bool(baseline_active) else follow.iloc[:0]
            at_risk=bool(baseline_eval and not bool(baseline_active) and len(eval_follow))
            events=eval_follow.loc[eval_follow[domain].eq(True),"clinical_anchor_date"]
            event_date=events.min() if len(events) else pd.NaT
            censor=eval_follow.clinical_anchor_date.max() if len(eval_follow) else pd.NaT
            record={"patient_id":pid,"domain":domain,"baseline_evaluable":baseline_eval,
              "baseline_active":baseline_active,"at_risk":at_risk,"domain_event":int(pd.notna(event_date)),
              "domain_event_date":event_date,"last_domain_evaluable_date":censor}
            if at_risk:
                end=event_date if pd.notna(event_date) else censor
                record["followup_days"]=(end-b.clinical_baseline_date).days
                n_risk+=1; censor_dates.append(censor)
                if pd.notna(event_date): event_candidates.append((event_date,domain))
            domain_rows.append(record)
        if not n_risk: continue
        first_date,first_domain=min(event_candidates) if event_candidates else (pd.NaT,pd.NA)
        last=max(censor_dates); end=first_date if pd.notna(first_date) else last
        row=base.loc[base.patient_id.eq(pid)].iloc[0].to_dict()
        row.update(first_new_domain_date=first_date,first_new_domain_name=first_domain,
          new_domain_event=int(pd.notna(first_date)),n_domains_inactive_at_baseline=n_risk,
          last_evaluable_date=last,followup_days=(end-b.clinical_baseline_date).days)
        patient_rows.append(row)
    out=pd.DataFrame(patient_rows); out["followup_years"]=out.get("followup_days",pd.Series(dtype=float))/365.25
    audit=pd.DataFrame(domain_rows)
    if len(out) and (out.followup_days < 0).any(): raise ValueError("Negative domain follow-up")
    return out,audit


def _empty_progression(c: Condition, outcome: str, estimand: str, warning: str, **counts: Any) -> dict[str, Any]:
    n_patients = counts.get("n_patients", 0)
    n_exposed = counts.get("n_exposed", np.nan)
    n_unexposed = n_patients - n_exposed if pd.notna(n_exposed) else np.nan
    sparse = bool(n_exposed < SPARSE_EXPOSURE_THRESHOLD) if pd.notna(n_exposed) else False
    return {
        "condition": c.name, "comorbidity": c.name, "display_label": c.label,
        "condition_family": c.condition_family, "outcome": outcome, "estimand": estimand,
        "model_type": "not fitted", "model_attempted": "LME" if outcome == "Longitudinal ESSDAI trajectory" else "Cox PH",
        "model_used": "not_fitted", "effect_measure": "Not estimable", "estimate": np.nan,
        "ci95_low": np.nan, "ci95_high": np.nan, "p_value": np.nan,
        "n_patients": n_patients, "n_observations": counts.get("n_followup_observations", 0),
        "n_followup_observations": counts.get("n_followup_observations", 0),
        "n_at_risk": n_patients, "n_events": counts.get("n_events", np.nan),
        "n_exposed": n_exposed, "n_unexposed": n_unexposed,
        "n_exposed_events": counts.get("n_exposed_events", np.nan),
        "n_complete_cases": counts.get("n_complete_cases", 0),
        "baseline_reference_group": "Comorbidity absent",
        "adjustment_covariates": "baseline ESSDAI; baseline Pop; age; sex",
        "time_scale": "years since clinical baseline",
        "threshold": SEVERE_THRESHOLD if outcome == "Progression to ESSDAI >=5" else np.nan,
        "model_converged": False, "converged": False, "singular_fit": False,
        "fallback_used": False, "proportional_hazards_p": np.nan,
        "ph_assumption_p_value": np.nan, "ph_assumption_status": "not_estimable",
        "sparse_event_flag": True, "sparse_exposure": sparse, "model_status": "model_failed",
        "model_warning": warning, "warning": warning, "result_interpretability": "not_estimable",
        "primary_interpretation_flag": "not_estimable",
        "interpretation": "Not estimable; no causal interpretation is warranted."
    }


def restrict_to_primary_exposure(data: pd.DataFrame, c: Condition) -> pd.DataFrame:
    """Use the canonical any-source exposure, treating blank as unexposed."""
    if c.name not in data:
        raise KeyError(f"Primary model input lacks {c.name}")
    out = data.copy()
    out[c.name] = out[c.name].fillna(False).astype(int)
    return out


def progression_exposure_column(c: Condition) -> str:
    """Return the baseline exposure column required by progression models."""
    return c.name
