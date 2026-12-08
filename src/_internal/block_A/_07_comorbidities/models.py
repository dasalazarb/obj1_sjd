"""Statistical models and inference for the study."""

from __future__ import annotations

import importlib.util
import warnings
from typing import Any, Sequence
import numpy as np
import pandas as pd
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Gaussian
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.stats.multitest import multipletests
from .conditions import Condition
from .risk_sets import (
    _empty_progression,
    progression_exposure_column,
    restrict_to_primary_exposure,
    SPARSE_EXPOSURE_THRESHOLD,
)


def apply_fdr(p_values: pd.Series) -> pd.Series:
    out=pd.Series(np.nan,index=p_values.index,dtype=float); valid=p_values.notna()
    if valid.any(): out.loc[valid]=multipletests(p_values.loc[valid],method="fdr_bh")[1]
    return out


def _prepare_formula_data(data: pd.DataFrame, categorical_columns: Sequence[str]) -> pd.DataFrame:
    """Return data with Patsy-compatible categorical dtypes.

    Older Patsy releases pass pandas extension dtypes to ``numpy.issubdtype``.
    In particular, that raises ``TypeError`` for ``string[python]`` columns.
    Formula models only need ordinary object arrays for these categorical
    values, so normalize them at the statsmodels boundary rather than changing
    the dtypes of the canonical longitudinal dataset.
    """
    out = data.copy()
    for column in categorical_columns:
        out[column] = out[column].astype(object)
    return out


def fit_mixed_model(long: pd.DataFrame, c: Condition) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import statsmodels.formula.api as smf
    cols = ["patient_id", "essdai_total", "time_since_clinical_baseline_years",
            c.name, "baseline_essdai", "baseline_pop", "age_baseline", "sex"]
    data = restrict_to_primary_exposure(
        long.loc[long["time_since_clinical_baseline_days"] > 0, cols], c
    ).dropna(subset=["patient_id", "essdai_total", "time_since_clinical_baseline_years",
                     "baseline_essdai", "baseline_pop", "age_baseline", "sex"])
    data = _prepare_formula_data(data, ["patient_id", "baseline_pop", "sex"])
    patients = data.drop_duplicates("patient_id")
    n = len(patients); n_exposed = int(patients[c.name].sum())
    counts = {"n_patients": n, "n_followup_observations": len(data),
              "n_complete_cases": n, "n_exposed": n_exposed}
    sparse = n_exposed < SPARSE_EXPOSURE_THRESHOLD
    if n < 5 or data[c.name].nunique() < 2 or n_exposed < 5:
        status = "no_variation" if data[c.name].nunique() < 2 else "insufficient_exposure"
        warning = "Too few complete patients or insufficient exposure variation"
        row = _empty_progression(c, "Longitudinal ESSDAI trajectory",
                                 "annual_slope_difference", warning, **counts)
        row["model_status"] = status
        return [row], _model_qc_row(row)

    formula = "essdai_total ~ time_since_clinical_baseline_years * Q('%s') + baseline_essdai + C(baseline_pop) + age_baseline + C(sex)" % c.name
    fit = None; model_used = "LME"; singular = False; fallback = False; warning_text = ""
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = smf.mixedlm(formula, data, groups=data["patient_id"]).fit(reml=False, method="lbfgs")
        caught_text = "; ".join(str(w.message) for w in caught)
        variance = float(fit.cov_re.iloc[0, 0])
        singular = variance < 1e-8 or "singular" in caught_text.lower()
        if not fit.converged or singular:
            detail = "Random effects covariance is singular" if singular else "LME did not converge"
            raise RuntimeError(detail)
        warning_text = caught_text
    except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
        fallback = True; model_used = "GEE_fallback"
        warning_text = f"Mixed model failed ({exc}); GEE fallback used"
        try:
            fit = GEE.from_formula(formula, groups="patient_id", data=data,
                                   family=Gaussian(), cov_struct=Exchangeable()).fit()
        except (ValueError, np.linalg.LinAlgError) as gee_exc:
            row = _empty_progression(c, "Longitudinal ESSDAI trajectory",
                                     "annual_slope_difference",
                                     f"Mixed model and GEE failed: {gee_exc}", **counts)
            row.update({"singular_fit": singular, "fallback_used": True})
            return [row], _model_qc_row(row)

    interpretability = ("caution_sparse_and_fallback" if sparse and fallback else
                        "caution_sparse_exposure" if sparse else
                        "caution_gee_fallback" if fallback else "standard")
    flag = "exploratory_only" if sparse or fallback else "eligible"
    status = "lme_failed_gee_used" if fallback else "ok"
    model_type = "Gaussian GEE (exchangeable)" if fallback else "Linear mixed model (random intercept)"
    terms = ((f"Q('{c.name}')", "mean_difference_followup", "Adjusted mean difference"),
             (f"time_since_clinical_baseline_years:Q('{c.name}')", "annual_slope_difference", "Beta per year"))
    rows = []
    for term, estimand, measure in terms:
        est, se, p_value = float(fit.params[term]), float(fit.bse[term]), float(fit.pvalues[term])
        row = _empty_progression(c, "Longitudinal ESSDAI trajectory", estimand, warning_text, **counts)
        row.update({"model_type": model_type, "model_used": model_used, "effect_measure": measure,
                    "estimate": est, "ci95_low": est - 1.96 * se, "ci95_high": est + 1.96 * se,
                    "p_value": p_value, "model_converged": True, "converged": True,
                    "singular_fit": singular, "fallback_used": fallback, "sparse_event_flag": False,
                    "model_status": status, "result_interpretability": interpretability,
                    "primary_interpretation_flag": flag,
                    "interpretation": "Exploratory / unstable estimate." if flag == "exploratory_only" else "Adjusted association estimate; not a causal effect."})
        rows.append(row)
    return rows, _model_qc_row(rows[0])


def _model_qc_row(row: dict[str, Any]) -> dict[str, Any]:
    """Return one normalized model-attempt audit row."""
    return {key: row.get(key) for key in (
        "condition", "outcome", "model_attempted", "model_used", "converged",
        "singular_fit", "fallback_used", "n_exposed", "n_events",
        "sparse_exposure", "model_status", "model_warning"
    )}


def finalize_model_metadata(results: pd.DataFrame) -> pd.DataFrame:
    """Standardize machine-readable QC and interpretation fields."""
    out = results.copy()
    fitted = out["model_converged"].fillna(False).astype(bool)
    cox = out["outcome"].ne("Longitudinal ESSDAI trajectory")
    out.loc[cox & fitted, "model_used"] = "Cox_PH"
    out.loc[cox, "model_attempted"] = "Cox PH"
    out["converged"] = fitted
    out["fallback_used"] = out["model_used"].eq("GEE_fallback")
    out["sparse_exposure"] = out["n_exposed"].lt(SPARSE_EXPOSURE_THRESHOLD)
    out["n_unexposed"] = out["n_patients"] - out["n_exposed"]
    out["n_at_risk"] = out["n_patients"]
    out["n_observations"] = out["n_followup_observations"]
    out["model_warning"] = out["warning"].fillna("")
    ph_p = out["proportional_hazards_p"]
    out["ph_assumption_p_value"] = ph_p
    out["ph_assumption_status"] = np.where(~cox | ~fitted, "not_estimable",
                                            np.where(ph_p.isna(), "not_tested",
                                                     np.where(ph_p < .05, "warning", "pass")))
    # Sparse exposure and PH warnings never suppress estimates, but prevent
    # their promotion as primary, robust findings.
    caution = out["sparse_exposure"] | out["fallback_used"] | out["ph_assumption_status"].eq("warning")
    out["primary_interpretation_flag"] = np.where(~fitted, "not_estimable",
                                                   np.where(caution, "exploratory_only", "eligible"))
    out.loc[~fitted, "result_interpretability"] = "not_estimable"
    out.loc[fitted & out["sparse_exposure"] & out["fallback_used"], "result_interpretability"] = "caution_sparse_and_fallback"
    out.loc[fitted & out["sparse_exposure"] & ~out["fallback_used"], "result_interpretability"] = "caution_sparse_exposure"
    out.loc[fitted & ~out["sparse_exposure"] & out["fallback_used"], "result_interpretability"] = "caution_gee_fallback"
    out.loc[fitted & ~out["sparse_exposure"] & ~out["fallback_used"], "result_interpretability"] = "standard"
    out["HR"] = np.where(cox & fitted, out["estimate"], np.nan)
    out["CI95_low"] = out["ci95_low"]
    out["CI95_high"] = out["ci95_high"]
    out["model_adjustment"] = out["model_type"]
    return out


def fit_cox_model(data: pd.DataFrame, c: Condition, event_col: str, outcome: str, minimum_events: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit the existing Cox specification with a family-appropriate exposure."""
    exposure_col = progression_exposure_column(c)
    cols = ["followup_years", event_col, exposure_col, "baseline_essdai",
            "baseline_pop", "age_baseline", "sex"]
    d = restrict_to_primary_exposure(data[cols], c)
    n_exposure_excluded = 0
    d = d.dropna().copy()
    counts = {"n_patients": len(d), "n_events": int(d[event_col].sum()) if len(d) else 0,
              "n_complete_cases": len(d), "n_exposed": int(d[c.name].sum()) if len(d) else 0,
              "n_exposed_events": int(d.loc[d[c.name].eq(1), event_col].sum()) if len(d) else 0}
    exposure_counts = d[c.name].value_counts()
    if (len(d) < 5 or d[c.name].nunique() < 2 or counts["n_events"] < minimum_events
            or exposure_counts.get(1, 0) < 5):
        row = _empty_progression(c, outcome, "Baseline comorbidity", f"Insufficient events (<{minimum_events}) or exposure variation", **counts)
        row.update({"model_status": "insufficient_events",
                    "baseline_reference_group": "Comorbidity absent",
                    "n_ambiguous_status_excluded": n_exposure_excluded})
        return row, {"comorbidity": c.name, "outcome": outcome, "convergence": False,
                     "events": counts["n_events"],
                     "n_ambiguous_status_excluded": n_exposure_excluded,
                     "warning": row["warning"]}
    if importlib.util.find_spec("lifelines") is None:
        row = _empty_progression(c, outcome, "Any source positive vs none positive", "lifelines is not installed; Cox model not executed", **counts)
        row.update({"baseline_reference_group": "No comorbidity",
                    "n_ambiguous_status_excluded": n_exposure_excluded})
        return row, {"comorbidity": c.name, "outcome": outcome, "convergence": False,
                     "n_ambiguous_status_excluded": n_exposure_excluded,
                     "warning": row["warning"]}
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test
    d[c.name] = d[c.name].astype(int); d = pd.get_dummies(d, columns=["baseline_pop", "sex"], drop_first=True, dtype=float)
    # Full model only when event support is reasonable; otherwise preserve the
    # exposure and baseline ESSDAI in a prespecified reduced model.
    covars = [x for x in d if x not in ("followup_years", event_col)]
    reduced = counts["n_events"] / max(len(covars), 1) < 5
    if reduced:
        keep = ["followup_years", event_col, c.name, "baseline_essdai", "age_baseline"]
        d = d[keep]; model_type = "Cox PH (prespecified reduced adjustment)"
    else: model_type = "Cox proportional hazards"
    try:
        fitter = CoxPHFitter(penalizer=0.0); fitter.fit(d, duration_col="followup_years", event_col=event_col)
        summary = fitter.summary.loc[c.name]; ph = proportional_hazard_test(fitter, d, time_transform="rank")
        ph_p = float(ph.summary.loc[c.name, "p"])
        warning_text = "Proportional-hazards assumption may be violated." if ph_p < .05 else ""
        row = {**_empty_progression(c, outcome, "Any source positive vs none positive", warning_text, **counts), "model_type": model_type, "effect_measure": "Hazard ratio", "estimate": float(summary["exp(coef)"]), "ci95_low": float(summary["exp(coef) lower 95%"]), "ci95_high": float(summary["exp(coef) upper 95%"]), "p_value": float(summary["p"]), "model_converged": True, "proportional_hazards_p": ph_p, "sparse_event_flag": reduced, "model_status": "reduced_adjustment" if reduced else "fitted", "baseline_reference_group": "No positive source", "n_ambiguous_status_excluded": n_exposure_excluded, "interpretation": "Adjusted any-source-positive versus no-positive-source association; this is not a causal effect."}
        return row, {"comorbidity": c.name, "outcome": outcome, "convergence": True, "events": counts["n_events"], "events_per_parameter": counts["n_events"]/max(len(d.columns)-2, 1), "n_ambiguous_status_excluded": n_exposure_excluded, "proportional_hazards_p": ph_p, "warning": warning_text}
    except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
        row = _empty_progression(c, outcome, "Baseline comorbidity", f"Cox model failed: {exc}", **counts)
        row.update({"model_status": "failed", "baseline_reference_group": "Comorbidity absent",
                    "n_ambiguous_status_excluded": n_exposure_excluded})
        return row, {"comorbidity": c.name, "outcome": outcome, "convergence": False,
                     "events": counts["n_events"],
                     "n_ambiguous_status_excluded": n_exposure_excluded,
                     "warning": row["warning"]}
