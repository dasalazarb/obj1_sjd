"""Sensitivity analyses for the study."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, spearmanr
from src.derivations.overlap_flags import EXTRAGLANDULAR_DOMAINS
from .associations import _bh_fdr, binary_exposure_domain_associations, _ratio_ci
from .incidence import DAY_PER_YEAR
from .summaries import pct


GLANDULAR_COMPONENTS = [
    ("Eye dryness", "glandular_eye_dryness_active", "descriptive_only"),
    ("Mouth dryness", "glandular_mouth_dryness_active", "descriptive_only"),
    ("Objective eye findings", "glandular_objective_eye_active", "secondary"),
    ("Objective mouth findings", "glandular_objective_mouth_active", "secondary"),
    ("Salivary gland swelling", "glandular_salivary_gland_swelling_active", "exploratory"),
]
GLANDULAR_COMPONENT_COLS = [column for _, column, _ in GLANDULAR_COMPONENTS]
NO_BIO_HEME_DOMAINS = [
    key for key in EXTRAGLANDULAR_DOMAINS if key not in {"biological", "hematologic"}
]


def add_sensitivity_phenotypes(frame: pd.DataFrame) -> pd.DataFrame:
    """Add analysis-only completeness and burden fields without redefining flags."""
    out = frame.copy()
    out["glandular_phenotype_complete"] = out[
        GLANDULAR_COMPONENT_COLS
    ].notna().all(axis=1)
    active_cols = [EXTRAGLANDULAR_DOMAINS[key]["active_col"] for key in NO_BIO_HEME_DOMAINS]
    evaluable_cols = [f"eg_{key}_evaluable" for key in NO_BIO_HEME_DOMAINS]
    complete = out[evaluable_cols].eq(True).all(axis=1)
    out["n_extraglandular_domains_active_no_bio_heme"] = (
        out[active_cols].sum(axis=1).astype("Int64").where(complete)
    )
    return out


def glandular_component_prevalence(baseline: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, column, _ in GLANDULAR_COMPONENTS:
        positive = int(baseline[column].eq(True).sum())
        negative = int(baseline[column].eq(False).sum())
        unknown = int(baseline[column].isna().sum())
        evaluable = positive + negative
        rows.append({
            "component": label, "n_total": len(baseline), "n_positive": positive,
            "n_negative": negative, "n_unknown": unknown, "n_evaluable": evaluable,
            "pct_positive_among_evaluable": pct(positive, evaluable),
            "pct_negative_among_evaluable": pct(negative, evaluable),
            "pct_unknown_total": pct(unknown, len(baseline)),
        })
    return pd.DataFrame(rows)


def glandular_burden_distribution(baseline: pd.DataFrame) -> pd.DataFrame:
    burden = baseline.n_glandular_manifestations_active.dropna().astype(int)
    counts = burden.value_counts()
    return pd.DataFrame({
        "n_glandular_manifestations_active": range(6),
        "n_patients": [int(counts.get(i, 0)) for i in range(6)],
        "pct_complete_glandular_phenotype": [pct(counts.get(i, 0), len(burden)) for i in range(6)],
    })


def component_associations(baseline: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for label, column, tier in GLANDULAR_COMPONENTS:
        frame = binary_exposure_domain_associations(
            baseline, column, column, label, tier, apply_fdr=False
        ).rename(columns={"exposure": "component"})
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    # Prespecified 33-test family; subjective sicca components remain descriptive.
    family = out.analysis_tier.isin(["secondary", "exploratory"])
    adjusted = _bh_fdr(out.loc[family].drop(columns="q_value_BH_FDR"))
    out.loc[family, "q_value_BH_FDR"] = adjusted.q_value_BH_FDR
    return out


def burden_analyses(baseline: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    complete = baseline[
        baseline.n_glandular_manifestations_active.notna()
        & baseline.n_extraglandular_domains_active.notna()
    ].copy()
    rows = []
    for burden in range(1, 6):
        values = complete.loc[
            complete.n_glandular_manifestations_active.eq(burden),
            "n_extraglandular_domains_active",
        ].astype(float)
        rows.append({
            "n_glandular_manifestations_active": burden, "n": len(values),
            "mean": values.mean(), "sd": values.std(), "median": values.median(),
            "q1": values.quantile(.25), "q3": values.quantile(.75),
            "min": values.min(), "max": values.max(),
        })
    if len(complete) >= 2:
        rho, p_value = spearmanr(
            complete.n_glandular_manifestations_active.astype(float),
            complete.n_extraglandular_domains_active.astype(float),
        )
    else:
        rho = p_value = np.nan
    correlation = pd.DataFrame([{"n": len(complete), "spearman_rho": rho,
                                 "p_value": p_value,
                                 "ci_method": "not implemented"}])
    y = complete.n_extraglandular_domains_active.astype(float)
    mean, variance = y.mean(), y.var(ddof=1)
    zero = float(y.eq(0).mean()) if len(y) else np.nan
    model_row = {"n": len(complete), "outcome_mean": mean,
                 "outcome_variance": variance, "proportion_zeros": zero,
                 "variance_to_mean": variance / mean if mean else np.nan,
                 "model_family": "not estimable", "effect_per_plus_1": np.nan,
                 "effect_95_CI_lower": np.nan, "effect_95_CI_upper": np.nan,
                 "p_value": np.nan}
    if len(complete) >= 3 and y.nunique() > 1:
        import statsmodels.api as sm
        x = sm.add_constant(complete.n_glandular_manifestations_active.astype(float))
        family = sm.families.NegativeBinomial(alpha=1.0) if variance > 1.5 * mean else sm.families.Poisson()
        fit = sm.GLM(y, x, family=family).fit()
        coefficient = fit.params["n_glandular_manifestations_active"]
        ci = fit.conf_int().loc["n_glandular_manifestations_active"]
        model_row.update({
            "model_family": "negative binomial" if variance > 1.5 * mean else "Poisson",
            "effect_per_plus_1": np.exp(coefficient),
            "effect_95_CI_lower": np.exp(ci.iloc[0]),
            "effect_95_CI_upper": np.exp(ci.iloc[1]),
            "p_value": fit.pvalues["n_glandular_manifestations_active"],
        })
    return pd.DataFrame(rows), correlation, pd.DataFrame([model_row])


def _poisson_burden_result(
    baseline: pd.DataFrame, outcome: str, definition: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the prespecified complete-case correlation and Poisson model."""
    exposure = "n_glandular_manifestations_active"
    complete = baseline.dropna(subset=[exposure, outcome]).copy()
    rho = p_spearman = np.nan
    if len(complete) >= 2:
        rho, p_spearman = spearmanr(
            complete[exposure].astype(float), complete[outcome].astype(float)
        )
    correlation = pd.DataFrame([{
        "outcome_definition": definition,
        "n_complete": len(complete),
        "spearman_rho": rho,
        "p_value": p_spearman,
    }])
    y = complete[outcome].astype(float)
    mean = y.mean()
    variance = y.var(ddof=1)
    model = {
        "model_family": "Poisson",
        "outcome_definition": definition,
        "n_complete": len(complete),
        "mean_outcome": mean,
        "variance_outcome": variance,
        "variance_to_mean": variance / mean if pd.notna(mean) and mean != 0 else np.nan,
        "beta": np.nan,
        "exp_beta": np.nan,
        "CI_95_lower": np.nan,
        "CI_95_upper": np.nan,
        "p_value": np.nan,
    }
    if len(complete) >= 3 and y.nunique() > 1:
        import statsmodels.api as sm

        x = sm.add_constant(complete[exposure].astype(float))
        fit = sm.GLM(y, x, family=sm.families.Poisson()).fit()
        beta = fit.params[exposure]
        ci = fit.conf_int().loc[exposure]
        model.update({
            "beta": beta,
            "exp_beta": np.exp(beta),
            "CI_95_lower": np.exp(ci.iloc[0]),
            "CI_95_upper": np.exp(ci.iloc[1]),
            "p_value": fit.pvalues[exposure],
        })
    return correlation, pd.DataFrame([model])


def leave_one_domain_out(baseline: pd.DataFrame) -> pd.DataFrame:
    """Re-estimate burden associations after omitting each systemic domain."""
    rows = []
    exclusions: list[tuple[str, str | None]] = [("NONE", None)] + [
        (meta["label"], key) for key, meta in EXTRAGLANDULAR_DOMAINS.items()
    ]
    for label, excluded in exclusions:
        keys = [key for key in EXTRAGLANDULAR_DOMAINS if key != excluded]
        active = [EXTRAGLANDULAR_DOMAINS[key]["active_col"] for key in keys]
        evaluable = [f"eg_{key}_evaluable" for key in keys]
        outcome = baseline[active].sum(axis=1).astype("Int64").where(
            baseline[evaluable].eq(True).all(axis=1)
        )
        work = baseline.assign(_leave_one_outcome=outcome)
        corr, model = _poisson_burden_result(
            work, "_leave_one_outcome", f"Excludes {label}" if excluded else "All 11 domains"
        )
        rows.append({
            "excluded_domain": label,
            "n_complete": int(corr.loc[0, "n_complete"]),
            "spearman_rho": corr.loc[0, "spearman_rho"],
            "spearman_p": corr.loc[0, "p_value"],
            "model_family": model.loc[0, "model_family"],
            "exp_beta": model.loc[0, "exp_beta"],
            "CI_95_lower": model.loc[0, "CI_95_lower"],
            "CI_95_upper": model.loc[0, "CI_95_upper"],
            "model_p": model.loc[0, "p_value"],
        })
    return pd.DataFrame(rows)


def completeness_domain_comparison(baseline: pd.DataFrame) -> pd.DataFrame:
    """Compare each evaluable domain by glandular phenotype completeness."""
    rows = []
    complete_group = baseline.glandular_phenotype_complete.astype(bool)
    for key, meta in EXTRAGLANDULAR_DOMAINS.items():
        known = baseline[f"eg_{key}_evaluable"].eq(True) & baseline[meta["active_col"]].notna()
        outcome = baseline[meta["active_col"]].astype("boolean")
        a = int((known & complete_group & outcome.eq(True)).sum())
        b = int((known & complete_group & outcome.eq(False)).sum())
        c = int((known & ~complete_group & outcome.eq(True)).sum())
        d = int((known & ~complete_group & outcome.eq(False)).sum())
        table = np.array([[a, b], [c, d]])
        row_totals = table.sum(axis=1)
        col_totals = table.sum(axis=0)
        if row_totals.min() == 0:
            p_value = np.nan
            test = "not estimable"
            estimability_note = (
                "not estimable: no patients in one completeness group"
            )
        elif col_totals.min() == 0:
            p_value = np.nan
            test = "not estimable"
            if col_totals[0] == 0:
                estimability_note = (
                    "not estimable: no domain-positive patients in either group"
                )
            else:
                estimability_note = (
                    "not estimable: all evaluable patients are domain-positive"
                )
        else:
            _, _, _, expected = chi2_contingency(table, correction=False)
            if (table < 5).any() or (expected < 5).any():
                _, p_value = fisher_exact(table)
                test = "Fisher exact"
            else:
                _, p_value, _, _ = chi2_contingency(table, correction=False)
                test = "chi-square"
            estimability_note = "estimable"
        pr, lower, upper = _ratio_ci(a, b, c, d)
        rows.append({
            "domain": meta["label"],
            "n_complete_group_evaluable": a + b,
            "n_incomplete_group_evaluable": c + d,
            "complete_group_domain_positive": a,
            "complete_group_domain_negative": b,
            "incomplete_group_domain_positive": c,
            "incomplete_group_domain_negative": d,
            "pct_domain_active_complete": pct(a, a + b),
            "pct_domain_active_incomplete": pct(c, c + d),
            "prevalence_ratio": pr,
            "PR_95_CI_lower": lower,
            "PR_95_CI_upper": upper,
            "risk_difference": a / (a + b) - c / (c + d) if (a + b) and (c + d) else np.nan,
            "test_used": test,
            "estimability_note": estimability_note,
            "p_value": p_value,
        })
    return _bh_fdr(pd.DataFrame(rows))


def _continuous_summary(values: pd.Series) -> str:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return "N=0"
    return (
        f"N={len(values)}; mean={values.mean():.3g}; SD={values.std():.3g}; "
        f"median={values.median():.3g}; IQR={values.quantile(.25):.3g}-{values.quantile(.75):.3g}"
    )


def completeness_baseline_comparison(baseline: pd.DataFrame) -> pd.DataFrame:
    """Describe available demographics and systemic burden by completeness."""
    from scipy.stats import mannwhitneyu

    group = baseline.glandular_phenotype_complete.astype(bool)
    rows = []
    continuous = [("n_extraglandular_domains_active", "Extraglandular burden")]
    for candidate in ("age", "age_at_baseline", "demographics__age"):
        if candidate in baseline:
            continuous.append((candidate, "Age"))
            break
    for column, label in continuous:
        complete = pd.to_numeric(baseline.loc[group, column], errors="coerce").dropna()
        incomplete = pd.to_numeric(baseline.loc[~group, column], errors="coerce").dropna()
        # Nullable pandas arrays can become object arrays in SciPy.
        p_value = (
            mannwhitneyu(
                complete.to_numpy(dtype=np.float64),
                incomplete.to_numpy(dtype=np.float64),
                alternative="two-sided",
            ).pvalue
            if len(complete) and len(incomplete) else np.nan
        )
        rows.append({
            "variable": label,
            "group_complete_n": len(complete),
            "group_incomplete_n": len(incomplete),
            "complete_summary": _continuous_summary(complete),
            "incomplete_summary": _continuous_summary(incomplete),
            "effect_measure": "mean difference; median difference",
            "effect_value": f"{complete.mean() - incomplete.mean():.6g}; {complete.median() - incomplete.median():.6g}" if len(complete) and len(incomplete) else pd.NA,
            "CI_95_lower": np.nan,
            "CI_95_upper": np.nan,
            "test_used": "Mann-Whitney U",
            "p_value": p_value,
            "q_value_BH_FDR": np.nan,
        })
    # Categorical demographics are included only when already on the spine.
    for candidates, label in [
        (("sex", "gender", "demographics__sex"), "Sex"),
        (("race_ethnicity", "race/ethnicity", "race", "demographics__race"), "Race/ethnicity"),
    ]:
        column = next((item for item in candidates if item in baseline), None)
        if column is None:
            continue
        known = baseline[column].notna()
        contingency = pd.crosstab(group[known], baseline.loc[known, column])
        p_value, test = np.nan, "not estimable"
        if contingency.shape[0] == 2 and contingency.shape[1] >= 2:
            if contingency.shape == (2, 2) and (contingency.to_numpy() < 5).any():
                _, p_value = fisher_exact(contingency)
                test = "Fisher exact"
            else:
                _, p_value, _, _ = chi2_contingency(contingency, correction=False)
                test = "chi-square"
        for category in sorted(baseline.loc[known, column].astype(str).unique()):
            c_n = int((known & group & baseline[column].astype(str).eq(category)).sum())
            i_n = int((known & ~group & baseline[column].astype(str).eq(category)).sum())
            c_d = int((known & group).sum()); i_d = int((known & ~group).sum())
            rows.append({
                "variable": f"{label}: {category}", "group_complete_n": c_d,
                "group_incomplete_n": i_d,
                "complete_summary": f"{c_n} ({pct(c_n, c_d):.1f}%)",
                "incomplete_summary": f"{i_n} ({pct(i_n, i_d):.1f}%)",
                "effect_measure": "risk difference", "effect_value": c_n / c_d - i_n / i_d,
                "CI_95_lower": np.nan, "CI_95_upper": np.nan,
                "test_used": test, "p_value": p_value, "q_value_BH_FDR": np.nan,
            })
    return pd.DataFrame(rows)


def completeness_followup(episodes: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Summarize observed clinical follow-up from the unchanged episode spine."""
    patient = episodes[episodes.patient_id.isin(baseline.patient_id)].groupby("patient_id").agg(
        n_visits=("clinical_episode_id", "size"),
        last_date=("clinical_anchor_date", "max"),
    )
    base = baseline.set_index("patient_id")
    patient["followup_years"] = (
        patient.last_date - base.loc[patient.index, "clinical_anchor_date"]
    ).dt.days / DAY_PER_YEAR
    patient["complete"] = base.loc[patient.index, "glandular_phenotype_complete"].astype(bool)
    rows = []
    for complete, label in [(True, "COMPLETE"), (False, "INCOMPLETE")]:
        data = patient[patient.complete.eq(complete)]
        duration = data.followup_years.dropna()
        visits = data.n_visits
        has_followup = visits.gt(1)
        rows.append({
            "group": label, "n_patients": len(data),
            "median_clinical_visits": visits.median(),
            "IQR_clinical_visits": f"{visits.quantile(.25):.3g}-{visits.quantile(.75):.3g}",
            "n_with_followup": int(has_followup.sum()),
            "pct_with_followup": pct(has_followup.sum(), len(data)),
            "median_followup_years": duration.median(),
            "IQR_followup_years": f"{duration.quantile(.25):.3g}-{duration.quantile(.75):.3g}" if len(duration) else pd.NA,
        })
    return pd.DataFrame(rows)
