"""Statistical models and inference for the study."""

from __future__ import annotations

import logging
from typing import Any
import numpy as np
import pandas as pd
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Gaussian
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.regression.mixed_linear_model import MixedLM
from src.derivations.pro_scoring import PRO_PRIMARY_MEASURES
from .datasets import OVERLAP_DEFINITION, POP_LEVELS
from .summaries import fdr, measures


LOG = logging.getLogger("pros_longitudinal")


def fit_model(data: pd.DataFrame, measure: str, model: str = "crude") -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    covariates = ["baseline_pop", "overlap_baseline", "age_baseline", "sex"] if model == "adjusted" else []
    columns = ["patient_id", "time_since_clinical_baseline_years", measure, *covariates]
    before = data[columns].copy()
    before[measure] = pd.to_numeric(before[measure], errors="coerce")
    before["time_since_clinical_baseline_years"] = pd.to_numeric(
        before.time_since_clinical_baseline_years, errors="coerce")
    if model == "adjusted":
        before["age_baseline"] = pd.to_numeric(before.age_baseline, errors="coerce")
        before["overlap_baseline"] = pd.to_numeric(before.overlap_baseline, errors="coerce")
    d = before.dropna()
    if model == "adjusted":
        d = d.loc[d.baseline_pop.isin(POP_LEVELS)].copy()
    sex_levels = sorted(d.sex.astype(str).unique()) if model == "adjusted" and len(d) else []
    sex_reference = next((x for x in sex_levels if x.lower() in {"female", "f"}), sex_levels[0] if sex_levels else "not available")
    audit = {
        "n_patients": int(d.patient_id.nunique()), "n_observations": len(d),
        "missing_age": int(before.age_baseline.isna().sum()) if model == "adjusted" else 0,
        "missing_sex": int(before.sex.isna().sum()) if model == "adjusted" else 0,
        "missing_overlap": int(before.overlap_baseline.isna().sum()) if model == "adjusted" else 0,
        **{f"n_{p}": int(d.loc[d.baseline_pop.eq(p), "patient_id"].nunique()) if model == "adjusted" else np.nan for p in POP_LEVELS},
        "n_overlap": int(d.loc[d.overlap_baseline.eq(1), "patient_id"].nunique()) if model == "adjusted" else np.nan,
        "n_nonoverlap": int(d.loc[d.overlap_baseline.eq(0), "patient_id"].nunique()) if model == "adjusted" else np.nan,
        "sex_reference": sex_reference,
    }
    empty = {"model_used":"none", "annual_change_estimate":np.nan, "CI95_low":np.nan,
             "CI95_high":np.nan, "p_value":np.nan, "lme_converged":False,
             "gee_fallback_used":False, "singular_matrix":False, "nonestimable_coefficients":""}
    if d.patient_id.nunique() < 3 or len(d) < 6:
        return {**empty, "model_status":"insufficient_data"}, pd.DataFrame(), audit
    if d.time_since_clinical_baseline_years.nunique() < 2:
        return {**empty, "model_status":"insufficient_time_variation"}, pd.DataFrame(), audit
    x = pd.DataFrame({"const":1.0, "time":pd.to_numeric(d.time_since_clinical_baseline_years)}, index=d.index)
    if model == "adjusted":
        invalid_pop = ~d.baseline_pop.isin(POP_LEVELS)
        if invalid_pop.any():
            return {**empty, "model_status":"insufficient_data_invalid_pop"}, pd.DataFrame(), audit
        if not d.baseline_pop.eq("Pop3").any():
            return {**empty, "model_status":"insufficient_data_reference_pop_absent",
                    "nonestimable_coefficients":"Pop3"}, pd.DataFrame(), audit
        varying = [d.baseline_pop.nunique(), d.overlap_baseline.nunique(), d.age_baseline.nunique(), d.sex.nunique()]
        if any(n < 2 for n in varying):
            return {**empty, "model_status":"insufficient_data_constant_covariate"}, pd.DataFrame(), audit
        for pop in ("Pop1", "Pop2"):
            if d.baseline_pop.eq(pop).any():
                x[f"pop_{pop}"] = d.baseline_pop.eq(pop).astype(float)
                x[f"time_pop_{pop}"] = x.time * x[f"pop_{pop}"]
        x["overlap_baseline"] = d.overlap_baseline.astype(float)
        x["age_baseline"] = pd.to_numeric(d.age_baseline)
        for level in sex_levels:
            if level != sex_reference:
                x[f"sex_{level}"] = d.sex.astype(str).eq(level).astype(float)
    y=d[measure].astype(float)
    fit = None; used = "none"; lme_converged = False; fallback_used = False; singular = False
    try:
        fit=MixedLM(y,x,groups=d.patient_id).fit(reml=False,method="lbfgs",disp=False)
        lme_converged = bool(fit.converged); used="LME"
        singular = bool(not np.isfinite(np.asarray(fit.cov_params())).all() or
                        np.min(np.linalg.eigvalsh(np.asarray(fit.cov_re))) <= 1e-10)
        if not lme_converged:
            raise RuntimeError("LME did not converge")
    except Exception as exc:  # model failure is explicitly audited before the prespecified fallback
        LOG.warning("LME failed for %s (%s): %s",measure,model,exc); fallback_used = True
        try:
            fit=GEE(y,x,groups=d.patient_id,cov_struct=Exchangeable(),family=Gaussian()).fit()
            used="GEE"
        except Exception as fallback:
            return {**empty, "model_used":"LME then GEE", "gee_fallback_used":True,
                    "model_status":f"failed: {fallback}"}, pd.DataFrame(), audit
    est,se,p=float(fit.params["time"]),float(fit.bse["time"]),float(fit.pvalues["time"])
    absent = [p for p in POP_LEVELS if model == "adjusted" and not d.baseline_pop.eq(p).any()]
    status = "fitted" if not absent else "fitted_missing_pop_categories:" + "|".join(absent)
    result = {"model_used":used, "model_status":status, "annual_change_estimate":est,
              "CI95_low":est-1.96*se, "CI95_high":est+1.96*se, "p_value":p,
              "lme_converged":lme_converged, "gee_fallback_used":fallback_used,
              "singular_matrix":singular, "nonestimable_coefficients":"|".join(absent)}
    slopes=[]
    if model == "adjusted":
        covariance=fit.cov_params().loc[x.columns,x.columns]
        for pop in POP_LEVELS:
            contrast=pd.Series(0.0,index=x.columns); contrast["time"]=1.0
            interaction=f"time_pop_{pop}"
            estimable = pop == "Pop3" or interaction in x
            if interaction in x: contrast[interaction]=1.0
            slope=float(contrast @ fit.params[x.columns]) if estimable else np.nan
            slope_se=float(np.sqrt(contrast @ covariance @ contrast)) if estimable else np.nan
            slopes.append({"pop":pop, "annual_change_estimate":slope,
                           "CI95_low":slope-1.96*slope_se if estimable else np.nan,
                           "CI95_high":slope+1.96*slope_se if estimable else np.nan,
                           "model_used":used, "model_status":status if estimable else "nonestimable_category_absent"})
    return result, pd.DataFrame(slopes), audit


def longitudinal_tables(df: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame,dict[str,int],pd.DataFrame,pd.DataFrame]:
    rows=[]; models=[]; eligible_counts={}; all_models=[]; all_slopes=[]
    for inst, measure in measures():
        if measure not in df: continue
        time = pd.to_numeric(df.time_since_clinical_baseline_years, errors="coerce")
        # Pre-baseline observations remain in the episode product and descriptive
        # visit tables, but cannot contribute to baseline-relative follow-up.
        valid=df.loc[df[measure].notna() & df.clinical_anchor_date.notna() & time.ge(0)].copy()
        n_prebaseline_available = int((df[measure].notna() & time.lt(0)).sum())
        eligible_ids=[]
        for pid,g in valid.groupby("patient_id"):
            if len(g)>=2 and g.clinical_anchor_date.nunique()>=2: eligible_ids.append(pid)
        eligible=valid.loc[valid.patient_id.isin(eligible_ids)].sort_values(["patient_id","clinical_anchor_date"])
        if measure == PRO_PRIMARY_MEASURES[inst]: eligible_counts[inst]=len(eligible_ids)
        first=eligible.groupby("patient_id",sort=False).first(); last=eligible.groupby("patient_id",sort=False).last()
        changes=last[measure]-first[measure] if len(first) else pd.Series(dtype=float)
        crude,_,crude_audit=fit_model(eligible,measure,"crude")
        spans=eligible.groupby("patient_id").time_since_clinical_baseline_years.agg(lambda x:x.max()-x.min()) if len(eligible) else pd.Series(dtype=float)
        counts=eligible.groupby("patient_id").size() if len(eligible) else pd.Series(dtype=float)
        row={"instrument":inst,"measure":measure,"n_patients_longitudinal":len(eligible_ids),"n_observations":len(eligible),
             "n_prebaseline_available_excluded":n_prebaseline_available,
             "n_missing":int(df[measure].isna().sum()),"median_observed_pro_span_years":spans.median(),"median_measurements_per_patient":counts.median(),
             "first_available_mean":first[measure].mean() if len(first) else np.nan,"last_available_mean":last[measure].mean() if len(last) else np.nan,
             "mean_first_to_last_change":changes.mean(),**crude}
        rows.append(row)
        adjusted,slopes,adjusted_audit=fit_model(eligible,measure,"adjusted")
        if slopes.empty:
            slopes=pd.DataFrame([{"pop":p,"annual_change_estimate":np.nan,"CI95_low":np.nan,
                                  "CI95_high":np.nan,"model_used":adjusted["model_used"],
                                  "model_status":adjusted["model_status"]} for p in POP_LEVELS])
        for specification,result,audit in (("crude",crude,crude_audit),("adjusted",adjusted,adjusted_audit)):
            metadata={"instrument":inst,"measure":measure,"model":specification,"effect":"time",
                      "n_patients":audit["n_patients"],"n_observations":audit["n_observations"],
                      "n_prebaseline_available_excluded":n_prebaseline_available,
                      "reference_pop":"Pop3" if specification == "adjusted" else pd.NA,
                      "overlap_definition":OVERLAP_DEFINITION if specification == "adjusted" else pd.NA,
                      "covariates":(f"baseline_pop (reference=Pop3); overlap_baseline; age_baseline; sex (reference={audit['sex_reference']}); time*baseline_pop" if specification == "adjusted" else "none")}
            all_models.append({**metadata,**result})
            models.append({**metadata,**audit, "n_crude_patients":crude_audit["n_patients"],
                           "n_crude_observations":crude_audit["n_observations"],
                           "patients_lost_complete_case":crude_audit["n_patients"]-audit["n_patients"],
                           "observations_lost_complete_case":crude_audit["n_observations"]-audit["n_observations"],**result})
        slopes.insert(0,"measure",measure); slopes.insert(0,"instrument",inst); all_slopes.append(slopes)
    out=pd.DataFrame(rows); model_qc=pd.DataFrame(models)
    if len(out): out["q_value"]=fdr(out.p_value)
    tidy=pd.DataFrame(all_models); slope_table=pd.concat(all_slopes,ignore_index=True) if all_slopes else pd.DataFrame()
    if len(model_qc):
        model_qc["q_value"]=np.nan
        for specification,index in model_qc.groupby("model").groups.items(): model_qc.loc[index,"q_value"]=fdr(model_qc.loc[index,"p_value"])
    if len(tidy):
        tidy["q_value"]=np.nan
        for specification,index in tidy.groupby("model").groups.items(): tidy.loc[index,"q_value"]=fdr(tidy.loc[index,"p_value"])
    return out,model_qc,eligible_counts,tidy,slope_table
