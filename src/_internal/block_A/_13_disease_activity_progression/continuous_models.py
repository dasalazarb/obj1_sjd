"""Continuous disease-activity models and predictions."""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Gaussian
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.regression.mixed_linear_model import MixedLM
from .contracts import TIME


MIN_REPEATED_PATIENTS = 3
SINGULAR_TOL = 1e-8


def _warning_text(captured):
    return "; ".join(str(getattr(w, "message", w)) for w in captured)


def assess_mixedlm_fit(fit, captured_warnings) -> dict:
    """Convergence alone is insufficient for primary mixed-model inference."""
    text = _warning_text(captured_warnings)
    lower = text.lower()
    converged = bool(getattr(fit, "converged", False))
    cov = np.asarray(fit.cov_re, dtype=float)
    finite = bool(cov.ndim == 2 and cov.size and np.isfinite(cov).all())
    minimum = float(np.linalg.eigvalsh(cov).min()) if finite else np.nan
    variance = float(cov[0, 0]) if finite else np.nan
    singular = bool("singular" in lower or (finite and minimum <= SINGULAR_TOL))
    boundary = bool("boundary" in lower or (finite and variance <= SINGULAR_TOL))
    hessian = "hessian" in lower and "not positive definite" in lower
    reasons = [name for name, bad in (
        ("not_converged", not converged), ("singular", singular),
        ("boundary", boundary), ("hessian_not_positive_definite", hessian),
        ("nonfinite_random_covariance", not finite)) if bad]
    return {"converged": converged, "singular": singular, "boundary": boundary,
            "hessian_warning": hessian, "covariance_finite": finite,
            "minimum_random_covariance_eigenvalue": minimum,
            "random_effect_variance": variance,
            "random_intercept_variance": variance,
            "valid_for_primary_inference": not reasons,
            "warning_text": text, "invalid_reason": "; ".join(reasons)}


def _fixed_effect_inference_valid(fit, key="time"):
    """Require finite estimates and a usable covariance, including robust GEE."""
    if fit is None or not bool(getattr(fit, "converged", False)):
        return False
    params = getattr(fit, "fe_params", fit.params)
    names = list(params.index)
    cov = np.asarray(fit.cov_params().loc[names, names], dtype=float)
    return bool(key in names and np.isfinite(params).all()
                and np.isfinite(cov).all()
                and np.linalg.eigvalsh(cov).min() >= -SINGULAR_TOL
                and np.isfinite(fit.bse[key]) and fit.bse[key] > 0
                and np.isfinite(fit.pvalues[key])
                and 0 <= fit.pvalues[key] <= 1)


def continuous_model_data(data: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Exact cohort used for fits, attrition and population prediction plots."""
    if outcome not in data:
        return pd.DataFrame(columns=["patient_id", "clinical_anchor_date", "time", "y"])
    cols = ["patient_id", "clinical_anchor_date", TIME, outcome]
    d = data[cols].copy().rename(columns={outcome: "y", TIME: "time"})
    d["y"] = pd.to_numeric(d.y, errors="coerce")
    d["time"] = pd.to_numeric(d.time, errors="coerce")
    d["clinical_anchor_date"] = pd.to_datetime(d.clinical_anchor_date, errors="coerce")
    d = d.dropna()
    d = d.loc[np.isfinite(d.y) & np.isfinite(d.time) & d.time.ge(0)]
    official = data.loc[data.is_clinical_baseline.eq(True), "patient_id"]
    dates = d.groupby("patient_id").clinical_anchor_date.nunique()
    times = d.groupby("patient_id").time.nunique()
    eligible = dates.index[dates.ge(2) & times.ge(2)]
    return d.loc[d.patient_id.isin(eligible) & d.patient_id.isin(official)]


def _model_attempt(fit, label, analysis, d, diagnostics, valid, reason=""):
    e = se = p = lo = hi = np.nan
    if fit is not None:
        e = float(fit.params.get("time", np.nan))
        se = float(fit.bse.get("time", np.nan))
        p = float(fit.pvalues.get("time", np.nan))
        lo, hi = e - norm.ppf(.975) * se, e + norm.ppf(.975) * se
    return {"outcome": label, "analysis": analysis, "attempted_model": analysis,
            "n_patients": d.patient_id.nunique(), "n_observations": len(d),
            "n_unique_times": d.time.nunique(), "estimate": e,
            "estimate_per_year": e, "ci95_low": lo, "ci95_high": hi,
            "p_value": p, **diagnostics,
            "valid_for_primary_inference": valid,
            "model_status": ("ok" if valid else "singular_not_interpretable"
                             if diagnostics.get("singular") else "failed"),
            "interpretation_status": "sensitivity_valid" if valid else "not_interpretable",
            "failure_reason": reason}


def fit_continuous_model(data, outcome, label, attempts=None):
    """Select a valid random-intercept LMM, otherwise patient-clustered GEE.

    Both attempts are retained for sensitivity/QC, including a converged but
    singular LMM. ESSDAI and all ESSPRI measures share this contract.
    """
    d = continuous_model_data(data, outcome)
    supported = d.patient_id.nunique() >= MIN_REPEATED_PATIENTS and d.time.nunique() >= 2
    mixed = gee = None
    diag = {"converged": False, "singular": False, "boundary": False,
            "hessian_warning": False, "covariance_finite": False,
            "random_intercept_variance": np.nan, "random_effect_variance": np.nan,
            "warning_text": "", "valid_for_primary_inference": False,
            "invalid_reason": "insufficient_support"}
    mixed_attempted = gee_attempted = False
    gee_warning = ""
    gee_reason = "insufficient_support"
    if supported:
        mixed_attempted = True
        caught = []
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                mixed = MixedLM.from_formula("y ~ time", groups="patient_id",
                    re_formula="1", data=d).fit(reml=False, method="lbfgs", disp=False)
            diag = assess_mixedlm_fit(mixed, caught)
            if not _fixed_effect_inference_valid(mixed):
                diag["valid_for_primary_inference"] = False
                diag["invalid_reason"] += "; invalid_fixed_effect_inference"
        except Exception as exc:
            text = _warning_text(caught)
            diag.update(valid_for_primary_inference=False,
                        singular="singular" in (text + str(exc)).lower(),
                        boundary="boundary" in (text + str(exc)).lower(),
                        hessian_warning="hessian" in text.lower() and "not positive definite" in text.lower(),
                        warning_text=text,
                        invalid_reason=f"MixedLM error: {exc}")
        # GEE is also a sensitivity comparator when the LMM is valid.
        gee_attempted = True
        caught_gee = []
        try:
            with warnings.catch_warnings(record=True) as caught_gee:
                warnings.simplefilter("always")
                gee = GEE.from_formula("y ~ time", groups="patient_id", data=d,
                    family=Gaussian(), cov_struct=Exchangeable()).fit(cov_type="robust")
            gee_warning = _warning_text(caught_gee)
            gee_reason = "" if _fixed_effect_inference_valid(gee) else "invalid_GEE_inference"
        except Exception as exc:
            gee_reason = f"GEE error: {exc}"
            gee_warning = _warning_text(caught_gee)
    mixed_valid = diag["valid_for_primary_inference"]
    gee_valid = gee_attempted and not gee_reason
    fallback = mixed_attempted and not mixed_valid
    selected = "MixedLM" if mixed_valid else "GEE Gaussian" if gee_valid else "none"
    fit = mixed if mixed_valid else gee if gee_valid else None
    reason = diag["invalid_reason"] if fallback else "" if supported else "insufficient_support"
    if fallback and not gee_valid:
        reason += "; " + gee_reason
    history = [
        _model_attempt(mixed, label, "MixedLM random intercept", d, diag,
                       mixed_valid, diag["invalid_reason"]),
        _model_attempt(gee, label, "GEE Gaussian exchangeable", d,
            {"converged": bool(getattr(gee, "converged", False)), "singular": False,
             "random_intercept_variance": np.nan, "warning_text": gee_warning},
            gee_valid, gee_reason)]
    for item in history:
        item.update(selected_model=selected, fallback_used=fallback, fallback_reason=reason,
                    attempted=mixed_attempted if item["analysis"].startswith("MixedLM") else gee_attempted)
        if not item["attempted"]:
            item.update(model_status="insufficient_support", interpretation_status="descriptive_only")
    if fit is not None:
        e, se, p = float(fit.params.time), float(fit.bse.time), float(fit.pvalues.time)
    else:
        e = se = p = np.nan
    spans = d.groupby("patient_id").time.agg(lambda s: s.max() - s.min())
    row = {"outcome": label, "model": selected, "model_used": selected,
        "selected_model": selected, "primary_model": selected,
        "primary_model_valid": fit is not None,
        "n_patients": d.patient_id.nunique(), "n_observations": len(d),
        "n_unique_times": d.time.nunique(), "annual_change": e,
        "annual_change_estimate": e, "estimate_per_year": e,
        "ci95_low": e - norm.ppf(.975)*se, "ci95_high": e + norm.ppf(.975)*se,
        "p_value": p, "median_followup_years": spans.median(),
        "model_status": "ok" if fit is not None else "failed" if supported else "insufficient_support",
        "interpretation_status": "primary_valid" if fit is not None else "descriptive_only",
        "converged": bool(getattr(fit, "converged", False)),
        "singular": False if fit is not None else diag["singular"],
        "mixedlm_attempted": mixed_attempted, "mixedlm_converged": diag["converged"],
        "mixedlm_singular": diag["singular"], "mixedlm_boundary": diag["boundary"],
        "mixedlm_hessian_warning": diag["hessian_warning"],
        "mixedlm_random_intercept_variance": diag["random_intercept_variance"],
        "mixedlm_warning": diag["warning_text"], "gee_attempted": gee_attempted,
        "gee_converged": bool(getattr(gee, "converged", False)),
        "fallback_used": fallback, "fallback_reason": reason,
        "warning": "; ".join(filter(None, [diag["warning_text"], gee_warning])),
        "time_variation": d.time.nunique()}
    if attempts is not None:
        attempts.extend(history)
    return row, fit


def marginal_predictions(fit, time_grid):
    """Population fixed-effect prediction and covariance-derived 95% CI."""
    params = getattr(fit, "fe_params", fit.params)
    names = ["Intercept", "time"]
    beta = params.loc[names].to_numpy(dtype=float)
    cov = fit.cov_params().loc[names, names].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(time_grid)), time_grid])
    prediction = design @ beta
    variance = np.einsum("ij,jk,ik->i", design, cov, design)
    if not np.isfinite(variance).all() or (variance < -SINGULAR_TOL).any():
        raise ValueError("invalid prediction covariance")
    se = np.sqrt(np.maximum(variance, 0))
    return pd.DataFrame({"time": time_grid, "prediction": prediction,
                         "ci95_low": prediction - norm.ppf(.975)*se,
                         "ci95_high": prediction + norm.ppf(.975)*se})
