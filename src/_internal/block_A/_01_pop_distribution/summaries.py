"""Descriptive summaries for the analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal
from .classification import DISPLAY, is_missing, label_visit, q
from .datasets import AGE_CANDIDATES, RACE_CANDIDATES, select_first_available, SEX_CANDIDATES


POP_ORDER = ["Pop1", "Pop2", "Pop3", "Unclassifiable"]


def fmt_median_iqr(values: pd.Series) -> str:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    if vals.empty:
        return "NA"
    return f"{vals.median():.1f} [{vals.quantile(0.25):.1f}, {vals.quantile(0.75):.1f}]"


def fmt_median_iqr_range(values: pd.Series) -> str:
    """Format a continuous value as median, IQR, and observed range."""
    vals = pd.to_numeric(values, errors="coerce").dropna()
    if vals.empty:
        return "NA"
    return (
        f"{vals.median():.1f} "
        f"[{vals.quantile(0.25):.1f}, {vals.quantile(0.75):.1f}]; "
        f"range {vals.min():.1f}–{vals.max():.1f}"
    )


def normalize_sex(value: object) -> str | float:
    if is_missing(value):
        return np.nan
    s = str(value).strip().lower()
    if s in {"f", "female", "woman", "w", "2", "2.0"} or "female" in s:
        return "female"
    if s in {"m", "male", "man", "1", "1.0"} or "male" in s:
        return "male"
    return s


def run_stat_tests(data: pd.DataFrame, variable: str, kind: str, warnings: list[str]) -> tuple[str, str]:
    groups = [data.loc[data["pop_status"] == pop, variable].dropna() for pop in ["Pop1", "Pop2", "Pop3"]]
    try:
        if kind == "continuous":
            usable = [pd.to_numeric(g, errors="coerce").dropna() for g in groups]
            if sum(len(g) > 0 for g in usable) < 2:
                return "", "Kruskal-Wallis"
            return f"{kruskal(*usable, nan_policy='omit').pvalue:.4g}", "Kruskal-Wallis"
        table = pd.crosstab(data["pop_status"], data[variable]).reindex(["Pop1", "Pop2", "Pop3"]).fillna(0)
        if table.shape[0] < 2 or table.shape[1] < 2:
            return "", "Chi-square test"
        _, pvalue, _, expected = chi2_contingency(table)
        if (expected < 5).any():
            warnings.append(f"Chi-square expected cell count <5 for {variable}.")
        return f"{pvalue:.4g}", "Chi-square test"
    except Exception as exc:  # statistical edge cases should not prevent outputs
        warnings.append(f"Could not run {kind} test for {variable}: {exc}")
        return "", "Kruskal-Wallis" if kind == "continuous" else "Chi-square test"


def summarize_table1_by_pop(baseline: pd.DataFrame, codebook: pd.DataFrame | None, warnings: list[str]) -> tuple[pd.DataFrame, dict[str, str | None]]:
    classifiable = baseline[baseline["pop_status"].isin(["Pop1", "Pop2", "Pop3"])].copy()
    n_class = len(classifiable)
    rows = []
    def counts_avail(var: str | None = None) -> dict[str, int]:
        if var is None:
            return {"n_available_overall": n_class, **{f"n_available_{p.lower()}": int((classifiable["pop_status"] == p).sum()) for p in ["Pop1", "Pop2", "Pop3"]}}
        return {"n_available_overall": int(classifiable[var].notna().sum()), **{f"n_available_{p.lower()}": int(classifiable.loc[classifiable["pop_status"] == p, var].notna().sum()) for p in ["Pop1", "Pop2", "Pop3"]}}
    pop_counts = classifiable["pop_status"].value_counts().reindex(["Pop1", "Pop2", "Pop3"], fill_value=0)
    rows.append({"Variable": "N", "Overall": str(n_class), **{p: str(int(pop_counts[p])) for p in ["Pop1", "Pop2", "Pop3"]}, "p_value": "", "test": "", **counts_avail()})
    rows.append({"Variable": "Percent of baseline classifiable cohort", "Overall": "100.0%" if n_class else "NA", **{p: (f"{100*pop_counts[p]/n_class:.1f}%" if n_class else "NA") for p in ["Pop1", "Pop2", "Pop3"]}, "p_value": "", "test": "", **counts_avail()})
    for var, label in [
        ("essdai_total", "ESSDAI total, median [IQR]; range"),
        ("esspri_total", "ESSPRI total, median [IQR]; range"),
    ]:
        p, test = run_stat_tests(classifiable, var, "continuous", warnings)
        rows.append({"Variable": label, "Overall": fmt_median_iqr_range(classifiable[var]), **{pop: fmt_median_iqr_range(classifiable.loc[classifiable["pop_status"] == pop, var]) for pop in ["Pop1", "Pop2", "Pop3"]}, "p_value": p, "test": test, **counts_avail(var)})
    selected = {
        "selected_age_column": select_first_available(baseline, AGE_CANDIDATES, codebook),
        "selected_sex_column": select_first_available(baseline, SEX_CANDIDATES, codebook),
        "selected_race_column": select_first_available(baseline, RACE_CANDIDATES, codebook),
    }
    if selected["selected_age_column"]:
        baseline["_age"] = pd.to_numeric(baseline[selected["selected_age_column"]], errors="coerce")
        classifiable = baseline[baseline["pop_status"].isin(["Pop1", "Pop2", "Pop3"])].copy()
        p, test = run_stat_tests(classifiable, "_age", "continuous", warnings)
        rows.append({"Variable": "Age, median [IQR]", "Overall": fmt_median_iqr(classifiable["_age"]), **{pop: fmt_median_iqr(classifiable.loc[classifiable["pop_status"] == pop, "_age"]) for pop in ["Pop1", "Pop2", "Pop3"]}, "p_value": p, "test": test, **counts_avail("_age")})
    else:
        warnings.append("Variable not found: age")
    if selected["selected_sex_column"]:
        baseline["_sex"] = baseline[selected["selected_sex_column"]].map(normalize_sex)
        classifiable = baseline[baseline["pop_status"].isin(["Pop1", "Pop2", "Pop3"])].copy()
        p, test = run_stat_tests(classifiable, "_sex", "categorical", warnings)
        def female_fmt(d: pd.DataFrame) -> str:
            denom = int(d["_sex"].notna().sum()); num = int((d["_sex"] == "female").sum())
            return "NA" if denom == 0 else f"{num} ({100*num/denom:.1f}%)"
        rows.append({"Variable": "Sex, n female (%)", "Overall": female_fmt(classifiable), **{pop: female_fmt(classifiable[classifiable["pop_status"] == pop]) for pop in ["Pop1", "Pop2", "Pop3"]}, "p_value": p, "test": test, **counts_avail("_sex")})
    else:
        warnings.append("Variable not found: sex")
    if selected["selected_race_column"]:
        baseline["_race"] = baseline[selected["selected_race_column"]].where(~baseline[selected["selected_race_column"]].map(is_missing), np.nan)
        classifiable = baseline[baseline["pop_status"].isin(["Pop1", "Pop2", "Pop3"])].copy()
        p, test = run_stat_tests(classifiable, "_race", "categorical", warnings)
        for level in sorted(classifiable["_race"].dropna().astype(str).unique()):
            def lvl_fmt(d: pd.DataFrame, lvl: str = level) -> str:
                denom = int(d["_race"].notna().sum()); num = int((d["_race"].astype(str) == lvl).sum())
                return "NA" if denom == 0 else f"{num} ({100*num/denom:.1f}%)"
            rows.append({"Variable": f"Race, {level}, n (%)", "Overall": lvl_fmt(classifiable), **{pop: lvl_fmt(classifiable[classifiable["pop_status"] == pop]) for pop in ["Pop1", "Pop2", "Pop3"]}, "p_value": p, "test": test, **counts_avail("_race")})
            p = test = ""
    else:
        warnings.append("Variable not found: race")
    columns = ["Variable", "Overall", "Pop1", "Pop2", "Pop3", "p_value", "test", "n_available_overall", "n_available_pop1", "n_available_pop2", "n_available_pop3"]
    return pd.DataFrame(rows)[columns], selected


def distribution_by_visit(longitudinal: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for visit_number, group in longitudinal.groupby("visit_number", sort=True):
        denom = len(group)
        for pop in POP_ORDER:
            pop_group = group[group["pop_status"].eq(pop)]
            rows.append(
                {
                    "visit_number": int(visit_number),
                    "time_point_label": label_visit(visit_number),
                    "median_time_since_baseline_yrs": group["time_since_baseline_years"].median(),
                    "q1_time_since_baseline_yrs": q(group["time_since_baseline_years"], 0.25),
                    "q3_time_since_baseline_yrs": q(group["time_since_baseline_years"], 0.75),
                    "pop_status": pop,
                    "pop_status_display": DISPLAY[pop],
                    "n_patients": len(pop_group),
                    "n_patients_evaluable_at_visit": denom,
                    "pct_patients_at_visit": (100 * len(pop_group) / denom if denom else np.nan),
                    "n_essdai_available": int(pop_group["essdai_total"].notna().sum()),
                    "n_esspri_available": int(pop_group["esspri_total"].notna().sum()),
                    "n_essdai_esspri_available": int((pop_group["essdai_total"].notna() & pop_group["esspri_total"].notna()).sum()),
                    "n_unclassifiable": int((group["pop_status"] == "Unclassifiable").sum()),
                }
            )
    return pd.DataFrame(rows)
