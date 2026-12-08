"""Comorbidity prevalence and Pop comparisons."""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
from .conditions import Condition, RHEUMATOLOGIC_ANALYSIS_CONDITIONS
from .models import apply_fdr


RANDOM_SEED = 20260728


def summarize_historical_family(base: pd.DataFrame, conditions: Sequence[Condition],
                                family_label: str = "general_medical") -> pd.DataFrame:
    n_total = len(base); rows = []
    for c in conditions:
        positive = base.get(c.name, pd.Series(False, index=base.index)).fillna(False).eq(True)
        n = int(positive.sum())
        rows.append({"condition": c.name, "display_label": c.label,
                     "condition_family": family_label, "clinical_category": c.clinical_category,
                     "n_documented_history": n, "n_total_patients": n_total,
                     "percent_documented_total_cohort": 100*n/n_total if n_total else np.nan,
                     "summary_label": "Minimum documented proportion in the baseline cohort",
                     "source_columns": "|".join(c.primary)})
    return pd.DataFrame(rows)


def summarize_confirmed_family(base: pd.DataFrame, conditions: Sequence[Condition]) -> pd.DataFrame:
    rows=[]
    for c in conditions:
        status=base.get(f"{c.name}_status", pd.Series("no_comorbidity", index=base.index)).fillna("no_comorbidity")
        counts=status.value_counts(); N=len(status)
        positive=base.get(c.name, pd.Series(False, index=base.index)).fillna(False).eq(True)
        n_positive=int(positive.sum())
        rows.append({"condition":c.name,"display_label":c.label,"condition_family":c.condition_family,
          "clinical_category":c.clinical_category,"n_confirmed_present":int(counts.get("confirmed_present",0)),
          "n_history_only":int(counts.get("history_only",0)),"n_status_uncertain":int(counts.get("status_uncertain",0)),
          "n_no_comorbidity":int(counts.get("no_comorbidity",0)),"N_evaluable":N,
          "n_positive_any_yes":n_positive,
          "pct_positive_any_yes":100*n_positive/N if N else np.nan,
          "pct_confirmed":100*int(counts.get("confirmed_present",0))/N if N else np.nan})
    return pd.DataFrame(rows)


def summarize_overall_prevalence(base: pd.DataFrame) -> pd.DataFrame:
    """Summarize primary any-source-positive rheumatologic prevalence."""
    out=summarize_confirmed_family(base,RHEUMATOLOGIC_ANALYSIS_CONDITIONS)
    return out.rename(columns={"N_evaluable":"n_evaluable_primary","pct_confirmed":"pct_confirmed_among_evaluable"}).assign(
      n_total_cohort=len(base),n_missing=0,
      pct_positive_total_cohort=lambda x:100*x.n_positive_any_yes/len(base) if len(base) else np.nan)


def _monte_carlo_p(table: np.ndarray, replicates: int, rng: np.random.Generator) -> float:
    observed=chi2_contingency(table,correction=False)[0]; outcomes=np.repeat([1,0],table.sum(axis=0)); groups=np.repeat(np.arange(3),table.sum(axis=1)); exceed=0
    for _ in range(replicates):
        shuffled=rng.permutation(outcomes); sim=np.array([[np.sum(shuffled[groups==g]==1),np.sum(shuffled[groups==g]==0)] for g in range(3)])
        exceed += chi2_contingency(sim,correction=False)[0] >= observed
    return (exceed+1)/(replicates+1)


def calculate_or_and_fisher(table: np.ndarray) -> dict[str, Any]:
    empty={"odds_ratio_pop2_vs_pop3":np.nan,"or_ci95_low":np.nan,"or_ci95_high":np.nan,"fisher_exact_p_value":np.nan,"zero_cell_correction_used":False}
    if table.shape != (2,2) or table.sum(axis=1).min()==0 or table.sum(axis=0).min()==0: return empty
    _,p=fisher_exact(table); corrected=bool((table==0).any()); a,b,c,d=table.ravel().astype(float)
    if corrected: a,b,c,d=a+.5,b+.5,c+.5,d+.5
    odds=a*d/(b*c); se=math.sqrt(1/a+1/b+1/c+1/d)
    return {"odds_ratio_pop2_vs_pop3":odds,"or_ci95_low":math.exp(math.log(odds)-1.96*se),"or_ci95_high":math.exp(math.log(odds)+1.96*se),"fisher_exact_p_value":p,"zero_cell_correction_used":corrected}


def summarize_family_by_pop(base: pd.DataFrame, conditions: Sequence[Condition], *,
                            run_sparse_monte_carlo: bool=False, replicates: int=10_000,
                            seed: int=RANDOM_SEED) -> pd.DataFrame:
    rng=np.random.default_rng(seed); rows=[]
    for c in conditions:
        row={"condition":c.name,"display_label":c.label,"condition_family":c.condition_family}; table=[]
        for i,pop_name in enumerate(("Pop1","Pop2","Pop3"),1):
            values=base.loc[base.baseline_pop.eq(pop_name),c.name].fillna(False).astype(bool); n=int(values.sum()); N=len(values)
            row.update({f"n_pop{i}":n,f"N_pop{i}":N,f"pct_pop{i}":100*n/N if N else np.nan}); table.append([n,N-n])
        arr=np.asarray(table,dtype=int)
        total_positive=int(arr[:,0].sum())
        denominators = arr.sum(axis=1)
        rates = np.divide(arr[:, 0], denominators, out=np.zeros(3), where=denominators > 0)
        if (denominators==0).any() or total_positive==0 or np.allclose(rates, rates[0]):
            test,p,expected_min,sparse="not estimable",np.nan,np.nan,False
        else:
            _,asym_p,_,expected=chi2_contingency(arr,correction=False); expected_min=float(expected.min()); sparse=expected_min<5
            if not sparse: test,p="Pearson chi-square",asym_p
            elif run_sparse_monte_carlo: test,p=f"Monte Carlo chi-square ({replicates} replicates)",_monte_carlo_p(arr,replicates,rng)
            else: test,p="descriptive only - sparse table",np.nan
        row.update({"global_test":test,"global_p_value":p,"minimum_expected_cell":expected_min,"sparse_table_flag":sparse})
        row.update(calculate_or_and_fisher(arr[1:3])); rows.append(row)
    out=pd.DataFrame(rows); out["fdr_bh_q_value"]=apply_fdr(out["global_p_value"]); return out


def summarize_prevalence_by_pop(base: pd.DataFrame, replicates: int=10_000, seed: int=RANDOM_SEED,
                                run_sparse_monte_carlo: bool=False) -> pd.DataFrame:
    return summarize_family_by_pop(base,RHEUMATOLOGIC_ANALYSIS_CONDITIONS,run_sparse_monte_carlo=run_sparse_monte_carlo,replicates=replicates,seed=seed)


def burden_summary(base: pd.DataFrame) -> pd.DataFrame:
    columns=["n_general_medical","n_rheumatologic_non_said","n_concomitant_said",
      "n_other_immune_mediated_systemic","n_sjd_associated_manifestations","n_total_conditions"]
    rows=[]
    groups=[("Overall",base)]+[(p,base.loc[base.baseline_pop.eq(p)]) for p in ("Pop1","Pop2","Pop3")]
    for group,data in groups:
        for col in columns:
            x=pd.to_numeric(data[col],errors="coerce").dropna()
            rows.append({"group":group,"burden":col,"N":len(x),"mean":x.mean(),"SD":x.std(),
              "median":x.median(),"IQR":x.quantile(.75)-x.quantile(.25),"min":x.min(),"max":x.max()})
    return pd.DataFrame(rows)
