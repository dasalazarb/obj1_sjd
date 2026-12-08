"""Longitudinal Graph feature, administration and interval diagnostics."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from ..validation import KEYS


HSCRP = "lab__crp_high_sensitivity__value"
URINE_SQUAMOUS = "lab__urine_squamous_cells__value"


def administrative_qc(membership, metadata, variables=("spine__interval_name","visit_type","protocol","demo__protocol","interval_name"), flag_threshold=.5):
    merged=membership.merge(metadata,on=["patient_id","clinical_episode_id"],how="left")
    assoc=[]; detail=[]
    valid=merged.loc[merged.hard_macrostate.notna()]
    for col in variables:
        if col not in valid: continue
        observed=valid.loc[valid[col].notna()]
        tab=pd.crosstab(observed[col],observed.hard_macrostate); v=np.nan
        if min(tab.shape)>=2 and tab.to_numpy().sum():
            stat=chi2_contingency(tab)[0]; v=math.sqrt(stat/(tab.to_numpy().sum()*(min(tab.shape)-1)))
        assoc.append({"administrative_variable":col,"cramers_v":v,"n_visits":len(observed),
                      "n_patients":observed.patient_id.nunique(),
                      "administrative_confounding_flag":bool(np.isfinite(v) and v>=flag_threshold),
                      "flag_threshold":flag_threshold})
        if col in {"spine__interval_name","visit_type","interval_name"}:
            for (kind,macro),group in observed.groupby([col,"hard_macrostate"]):
                detail.append({"administrative_variable":col,"visit_type":kind,"macrostate_id":macro,
                  "n_visits":len(group),"pct_within_visit_type":len(group)/(observed[col].eq(kind).sum()),
                  "pct_within_macrostate":len(group)/(observed.hard_macrostate.eq(macro).sum()),
                  "n_unique_patients":group.patient_id.nunique()})
    acols=["administrative_variable","cramers_v","n_visits","n_patients","administrative_confounding_flag","flag_threshold"]
    dcols=["administrative_variable","visit_type","macrostate_id","n_visits","pct_within_visit_type","pct_within_macrostate","n_unique_patients"]
    return pd.DataFrame(assoc,columns=acols),pd.DataFrame(detail,columns=dcols)


def feature_distribution_diagnostics(raw, features=(HSCRP,URINE_SQUAMOUS), *, source="preimputation_integrated"):
    """Finite observed values only; extremes are strictly outside Q1/Q3 +/- 3 IQR."""
    rows=[]
    for feature in features:
        unavailable=source=="source_unavailable" or feature not in raw
        values=pd.to_numeric(raw[feature],errors="coerce").astype("float64") if not unavailable else pd.Series(np.nan,index=raw.index)
        observed=values.loc[np.isfinite(values)]
        q1,q3=observed.quantile(.25),observed.quantile(.75); iqr=q3-q1
        lower,upper=q1-3*iqr,q3+3*iqr
        rows.append({"feature":feature,"status":"completed" if len(observed) and not unavailable else "not_applicable",
                     "reason":("original_source_unavailable" if source=="source_unavailable" else
                               "feature_unavailable" if feature not in raw else "no_finite_observations" if not len(observed) else ""),
                     "source":source,"n_total_visits":len(raw),"n_observed":pd.NA if unavailable else len(observed),
                     "pct_observed":np.nan if unavailable else 100*len(observed)/max(len(raw),1),"median":observed.median(),"q1":q1,"q3":q3,
                     "iqr":iqr,"p95":observed.quantile(.95),"p99":observed.quantile(.99),"min":observed.min(),"max":observed.max(),
                     "n_zero":pd.NA if unavailable else int(observed.eq(0).sum()),"n_negative":pd.NA if unavailable else int(observed.lt(0).sum()),
                     "n_extreme_iqr":pd.NA if unavailable else int((observed.lt(lower)|observed.gt(upper)).sum()),
                     "extreme_iqr_rule":"x < Q1 - 3*IQR or x > Q3 + 3*IQR",
                     "extreme_lower_bound":lower,"extreme_upper_bound":upper})
        rows[-1].update({"unit_validation":"unknown","assay_era_validation":"unknown","detection_limit_coding":"unknown",
                         "prior_transformation_status":"unknown"})
        rows[-1]["n_invalid_observed"]=int((raw[feature].notna() & ~np.isfinite(values)).sum()) if not unavailable else pd.NA
        if "patient_id" in raw and not unavailable:
            extreme=values.lt(lower)|values.gt(upper)
            rows[-1]["n_observed_patients"]=raw.loc[values.index.isin(observed.index),"patient_id"].nunique()
            rows[-1]["n_extreme_patients"]=raw.loc[extreme,"patient_id"].nunique()
    return pd.DataFrame(rows)


def hscrp_log_state(state, features, diagnostics, prior_transform="identity"):
    """Fail closed when original observations are absent, negative, or unavailable."""
    row=diagnostics.set_index("feature").loc[HSCRP]
    if HSCRP not in features: return None,"feature_not_retained_after_redundancy"
    if prior_transform!="identity": return None,"prior_transform_not_verified_identity"
    if row.status!="completed": return None,"original_observations_unavailable"
    if row.get("n_invalid_observed",0): return None,"invalid_original_observations"
    if row.n_negative: return None,"negative_original_values"
    values=state[HSCRP]
    if not np.isfinite(values).all() or values.lt(0).any(): return None,"invalid_state_values"
    transformed=state.copy(); transformed[HSCRP]=np.log1p(values)
    return transformed,None


def pc_feature_diagnostics(scenarios, features=(HSCRP,URINE_SQUAMOUS)):
    """Audit implicated feature loadings in PC1--PC4 for each fitted scenario."""
    rows=[]
    for name,scenario in scenarios.items():
        retained=scenario["features"]; components=scenario["pca"].components_
        for feature in features:
            if feature not in retained: continue
            index=retained.index(feature)
            for i,component in enumerate(components[:4]):
                loading=float(component[index])
                rows.append({"scenario":name,"feature":feature,"component":f"PC{i+1}",
                             "loading":loading,"squared_loading_fraction":loading**2/float(np.square(component).sum()),
                             "absolute_loading_rank":int(1+np.sum(np.abs(component)>abs(loading)))})
    return pd.DataFrame(rows,columns=["scenario","feature","component","loading","squared_loading_fraction","absolute_loading_rank"])


def interval_coverage_summary(intervals, membership, maximum_interval_years=None):
    """Count original consecutive endpoints without calculating temporal flow."""
    summary={"status":"completed","n_intervals_total":len(intervals)}
    positive=intervals.interval_days.gt(0)
    if maximum_interval_years is not None: positive &= intervals.interval_years.le(maximum_interval_years)
    for field,stem in (("mapper_graph_covered","mapper_graph"),("mapper_covered","supported_macrostate")):
        keys=set(map(tuple,membership.loc[membership[field],KEYS].to_numpy()))
        both=pd.Series([(r.patient_id,r.from_clinical_episode_id) in keys and (r.patient_id,r.to_clinical_episode_id) in keys
                        for r in intervals.itertuples()],index=intervals.index)
        summary[f"n_intervals_both_endpoints_{stem}_covered"]=int((positive & both).sum())
    hard=set(map(tuple,membership.loc[membership.hard_macrostate.notna(),KEYS].to_numpy()))
    both=pd.Series([(r.patient_id,r.from_clinical_episode_id) in hard and (r.patient_id,r.to_clinical_episode_id) in hard
                    for r in intervals.itertuples()],index=intervals.index)
    summary["n_intervals_both_endpoints_hard_assigned"]=int((positive & both).sum())
    return summary
