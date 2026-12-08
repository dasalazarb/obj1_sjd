"""Descriptive summaries for the analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from src.derivations.pro_scoring import PRO_MEASURES, PRO_PRIMARY_MEASURES, SF36_MEASURES


LABELS = {
    "esspri_dryness": "ESSPRI dryness", "esspri_fatigue": "ESSPRI fatigue",
    "esspri_pain": "ESSPRI pain", "esspri_total": "ESSPRI total",
    "esspri_partial_mean": "ESSPRI partial mean", "profad_total": "PROFAD total",
    "mdafs_global": "MDAFS global", **SF36_MEASURES,
}
NORM = {"sf36_pcs": 50.0, "sf36_mcs": 50.0}
ESSPRI_COMPARISON_NOTE = (
    "ESSPRI contributes directly to baseline Pop classification; inferential "
    "comparison by Pop is not performed to avoid circular interpretation."
)
CLINICAL_VISIT_DESCRIPTIVE_NOTE = (
    "Clinical visit number is used for descriptive summaries only. "
    "Longitudinal inference uses actual elapsed clinical time. Late visit "
    "numbers have small sample sizes and should not be interpreted as "
    "population-level trajectories."
)


def measures() -> list[tuple[str, str]]:
    return [(inst, measure) for inst, cols in PRO_MEASURES.items() for measure in cols]


def describe(values: pd.Series) -> dict[str, float | int]:
    x = pd.to_numeric(values, errors="coerce").dropna()
    return {"n_available": len(x), "mean": x.mean(), "sd": x.std(ddof=1), "median": x.median(),
            "q1": x.quantile(.25), "q3": x.quantile(.75), "min": x.min(), "max": x.max()}


def baseline_table(df: pd.DataFrame) -> pd.DataFrame:
    base = df.loc[df.is_clinical_baseline.eq(True)]
    rows = []
    for inst, measure in measures():
        d = describe(base[measure] if measure in base else pd.Series(dtype=float))
        threshold = 5.0 if measure == "esspri_total" else np.nan
        row = {"instrument": inst, "measure": measure, "measure_label": LABELS.get(measure, measure),
               "n_total_baseline": len(base), **d}
        row.update(n_missing=len(base)-d["n_available"], pct_available=100*d["n_available"]/len(base) if len(base) else np.nan,
                   pct_missing=100*(len(base)-d["n_available"])/len(base) if len(base) else np.nan,
                   clinical_threshold=threshold, n_above_threshold=int(base[measure].ge(threshold).sum()) if pd.notna(threshold) and measure in base else np.nan,
                   pct_above_threshold=100*base[measure].ge(threshold).sum()/d["n_available"] if pd.notna(threshold) and d["n_available"] else np.nan,
                   normative_reference="50 ± 10" if measure in NORM else pd.NA,
                   difference_from_normative_mean=d["mean"]-NORM[measure] if measure in NORM else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def by_pop_table(df: pd.DataFrame) -> pd.DataFrame:
    base = df.loc[df.is_clinical_baseline.eq(True)]
    rows=[]
    for inst, measure in measures():
        groups = [pd.to_numeric(base.loc[base.baseline_pop.eq(p), measure], errors="coerce").dropna() for p in ("Pop1", "Pop2", "Pop3")] if measure in base else []
        definitional = inst == "ESSPRI"
        pval = (kruskal(*groups).pvalue if not definitional and len(groups) == 3
                and all(len(g) >= 2 for g in groups) else np.nan)
        role = "definitional_descriptive" if definitional else "independent_descriptive_inferential"
        for pop, vals in zip(("Pop1", "Pop2", "Pop3"), groups):
            d=describe(vals); rows.append({"baseline_pop":pop,"instrument":inst,"measure":measure,"N":int(base.baseline_pop.eq(pop).sum()),**d,"iqr":d["q3"]-d["q1"],"kruskal_wallis_p_value":pval,
                                           "comparison_role": role,
                                           "comparison_note": ESSPRI_COMPARISON_NOTE if definitional else pd.NA})
    out=pd.DataFrame(rows)
    out["q_value"] = np.nan
    if len(out):
        tests = out.drop_duplicates(["instrument", "measure"]).set_index(["instrument", "measure"])["kruskal_wallis_p_value"]
        adjusted = fdr(tests)
        out["q_value"] = [adjusted.get((inst, measure), np.nan) for inst, measure in zip(out.instrument, out.measure)]
    return out


def by_visit_table(df: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for visit, group in df.groupby("clinical_visit_number", dropna=False):
        for inst, measure in measures():
            d=describe(group[measure] if measure in group else pd.Series(dtype=float))
            rows.append({"clinical_visit_number":visit,"instrument":inst,"measure":measure,
                         "n_patients_observed":group.patient_id.nunique(),**d,
                         "pct_available":100*d["n_available"]/group.patient_id.nunique() if group.patient_id.nunique() else np.nan,
                         "methodological_note":CLINICAL_VISIT_DESCRIPTIVE_NOTE})
    return pd.DataFrame(rows)


def availability_table(df: pd.DataFrame, grouping: str) -> pd.DataFrame:
    rows=[]
    for value, group in df.groupby(grouping, dropna=False):
        for inst in PRO_PRIMARY_MEASURES:
            stem=inst.lower().replace("-", "")
            any_col, complete_col=f"{stem}_available",f"{stem}_complete"
            any_n=int(group[any_col].sum()); complete_n=int(group[complete_col].sum())
            n_patients=group.patient_id.nunique()
            row={grouping:value,"instrument":inst,"n_patients":n_patients,"n_with_any_item":any_n,"n_with_complete_score":complete_n,
                 "pct_with_any_item":100*any_n/len(group) if len(group) else np.nan,"pct_with_complete_score":100*complete_n/len(group) if len(group) else np.nan}
            if grouping == "parent_protocol":
                patients_any=group.loc[group[any_col], "patient_id"].nunique()
                patients_complete=group.loc[group[complete_col], "patient_id"].nunique()
                row={grouping:value,"instrument":inst,"n_patients":n_patients,
                     "n_patients_with_any_item":patients_any,"n_patients_with_complete_score":patients_complete,
                     "pct_patients_with_any_item":100*patients_any/n_patients if n_patients else np.nan,
                     "pct_patients_with_complete_score":100*patients_complete/n_patients if n_patients else np.nan,
                     "n_episodes":len(group),"n_episodes_with_any_item":any_n,
                     "n_episodes_with_complete_score":complete_n,
                     "pct_episodes_with_any_item":100*any_n/len(group) if len(group) else np.nan,
                     "pct_episodes_with_complete_score":100*complete_n/len(group) if len(group) else np.nan}
            rows.append(row)
    return pd.DataFrame(rows)


def fdr(values: pd.Series) -> pd.Series:
    result=pd.Series(np.nan,index=values.index,dtype=float); valid=values.dropna().sort_values(); m=len(valid)
    if m:
        adjusted=(valid*np.arange(m,0,-1)).iloc[::-1].cummin().iloc[::-1].clip(upper=1)
        # Standard BH in original rank order.
        ranked=values.dropna().sort_values(); q=(ranked*m/np.arange(1,m+1)).iloc[::-1].cummin().iloc[::-1].clip(upper=1)
        result.loc[q.index]=q
    return result
