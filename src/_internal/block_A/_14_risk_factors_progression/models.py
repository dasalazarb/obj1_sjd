"""Statistical models and inference for the study."""

from __future__ import annotations

import json
import warnings
import numpy as np
import patsy
from scipy.stats import norm
from statsmodels.genmod.cov_struct import Exchangeable, Independence
from statsmodels.genmod.families import Gaussian, Poisson
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.regression.mixed_linear_model import MixedLM
from src._internal.block_A import _13_disease_activity_progression as step13
from .contracts import EVENT_NOTE, HYPOTHESIS_RULE_VERSION, LEAVE_SOURCE_SENSITIVITY, LOG, TV_NOTE
from .model_design import build_cox_design_diagnostics, _family, _json_safe


def result_template(task, meta):
    scale = "per 1 SD higher value" if task.spec.transform == "zscore" else (
        "active vs inactive" if task.spec.transform == "binary_active" else
        "positive vs negative" if task.spec.variable_type == "binary" else "per +1 ordinal level")
    estimand = {"trajectory": "difference in annual ESSDAI slope",
        "lagged": "difference in subsequent ESSDAI conditional on starting ESSDAI",
        "cox": "first-observed-event hazard association", "poisson": "subsequent first-observed-event rate association"}[task.kind]
    if task.sensitivity == LEAVE_SOURCE_SENSITIVITY:
        estimand = "difference in subsequent ESSDAI outside source domain conditional on prior ESSDAI outside source domain"
    return {**meta, "analysis_type": task.analysis_type, "predictor": task.spec.name,
        "predictor_label": task.spec.label, "predictor_family": task.spec.family,
        "predictor_type": task.spec.variable_type, "baseline_column": task.spec.baseline_column,
        "time_varying_column": task.spec.time_varying_column,
        "transform": task.spec.transform, "effect_scale": scale, "outcome": task.outcome,
        "hypothesis_group_id": task.spec.hypothesis_group_id or task.spec.name,
        "primary_canonical": task.spec.primary_canonical,
        "alternative_to": task.spec.alternative_to, "analysis_role": task.spec.analysis_role,
        "redundancy_evidence": task.spec.redundancy_evidence,
        "hypothesis_rule_version": HYPOTHESIS_RULE_VERSION,
        "fdr_eligibility": task.spec.fdr_eligibility and task.sensitivity == "none",
        "claim_status": "sensitivity" if task.sensitivity != "none" else "unsupported", "inference_tier": "unsupported",
        "estimand": estimand, "sensitivity": task.sensitivity,
        "model_attempted": "none", "model_used": "none",
        "effect_measure": "HR" if task.kind == "cox" else "IRR" if task.kind == "poisson" else "beta",
        "estimate": np.nan, "standard_error": np.nan, "ci95_low": np.nan, "ci95_high": np.nan,
        "p_value": np.nan, "q_value": np.nan, "fdr_family": _family(task),
        "converged": False, "singular_fit": False, "fallback_used": False,
        "ph_assumption_p_value": np.nan, "ph_assumption_status": "not_tested",
        "model_status": "not_estimable", "interpretation_status": "descriptive_only",
        "valid_for_inference": False, "cluster_variable": "patient_id",
        "warning": (EVENT_NOTE if task.kind in {"cox", "poisson"} else "Association, not a causal effect; not a validated prediction model.") +
            ("; ESSDAI total includes this domain; review weighted other-domains sensitivity" if task.spec.family == "essdai_domain" else "") +
            ("; sensitivity state equals original numerically, not independent evidence" if meta["sensitivity_numerically_identical_state"] else ""),
        "model_selection_note": TV_NOTE if task.kind == "poisson" else "",
        "treatment_adjustment": "canonical as-of systemic treatment sensitivity" if task.extra_covariates else "primary models unchanged; see 14_treatment_adjustment_decision.csv"}


def _extract_fit(row, fit, term, exponential=False):
    e, se, p = float(fit.params[term]), float(fit.bse[term]), float(fit.pvalues[term])
    vals = np.array([e, e-norm.ppf(.975)*se, e+norm.ppf(.975)*se])
    if exponential:
        with np.errstate(over="ignore"):
            vals = np.exp(vals)
    if not np.isfinite(vals).all() or se <= 0 or not (0 <= p <= 1):
        raise ValueError("invalid coefficient inference")
    row.update(estimate=vals[0], standard_error=se, ci95_low=vals[1], ci95_high=vals[2], p_value=p,
               valid_for_inference=True, converged=True, model_status="ok")
    row["interpretation_status"] = "sensitivity_valid" if row["sensitivity"] != "none" else (
        "exploratory_sparse" if row["adjustment_status"] != "full" else "primary_valid")


def _attempt_statistics(fit, term, exponential=False):
    """Retain attempted coefficients for QC without promoting invalid inference."""
    if fit is None or term not in fit.params:
        return {}
    e, se = float(fit.params[term]), float(fit.bse[term])
    values = np.array([e, e-norm.ppf(.975)*se, e+norm.ppf(.975)*se])
    if exponential:
        with np.errstate(over="ignore"):
            values = np.exp(values)
    return {"estimate": values[0], "ci95_low": values[1], "ci95_high": values[2],
            "standard_error": se, "p_value": float(fit.pvalues[term])}


def fit_baseline_essdai_model(task, data, row, attempts):
    term = "x:time"
    mixed_valid = False
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mixed = MixedLM.from_formula(row["formula"], groups="patient_id", re_formula="1", data=data).fit(
                reml=False, method="lbfgs", disp=False)
        diag = step13.assess_mixedlm_fit(mixed, caught)
        mixed_valid = diag["valid_for_primary_inference"] and step13._fixed_effect_inference_valid(mixed, term)
        attempts.append({**row, **diag, **_attempt_statistics(mixed, term), "model_attempted": "MixedLM", "selected": mixed_valid,
            "model_status": "ok" if mixed_valid else "invalid_inference",
            "singular_fit": diag["singular"], "valid_for_inference": mixed_valid})
        if mixed_valid:
            _extract_fit(row, mixed, term)
            row.update(model_used="MixedLM random intercept", model_attempted="MixedLM")
            return row
        row["warning"] += "; MixedLM rejected: " + diag["invalid_reason"]
        row["mixedlm_singular"] = diag["singular"]
    except (ValueError, np.linalg.LinAlgError, RuntimeError, FloatingPointError) as exc:
        attempts.append({**row, "model_attempted": "MixedLM", "model_status": "model_failed",
                         "warning": str(exc), "selected": False})
        row["warning"] += "; MixedLM rejected: " + str(exc)
    row.update(fallback_used=True, model_attempted="MixedLM; Gaussian GEE")
    return _fit_gee(task, data, row, attempts, Gaussian(), term, Exchangeable())


def _fit_gee(task, data, row, attempts, family, term="x", correlation=None):
    name = "Poisson GEE piecewise exponential" if isinstance(family, Poisson) else "Gaussian GEE exchangeable"
    if row["model_attempted"] == "none":
        row["model_attempted"] = name
    recorded = False
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            kwargs = {"offset": np.log(data.interval_years)} if isinstance(family, Poisson) else {}
            fit = GEE.from_formula(row["formula"], data=data, groups="patient_id", family=family,
                cov_struct=correlation or Exchangeable(), **kwargs).fit(cov_type="robust")
        text = "; ".join(str(w.message) for w in caught)
        valid = step13._fixed_effect_inference_valid(fit, term)
        if "iteration limit" in text.lower() or "overflow" in text.lower():
            valid = False
        attempts.append({**row, **_attempt_statistics(fit, term, isinstance(family, Poisson)),
            "model_attempted": name, "converged": bool(fit.converged),
            "selected": valid, "valid_for_inference": valid, "warning": text,
            "model_status": "ok" if valid else "invalid_inference"})
        recorded = True
        if not valid:
            raise ValueError("GEE non-converged or invalid robust covariance/inference")
        row.update(model_used=name, model_attempted=row["model_attempted"] if row["fallback_used"] and
                   task.kind != "poisson" else name)
        _extract_fit(row, fit, term, isinstance(family, Poisson))
        row["warning"] += "; " + text if text else ""
    except (ValueError, np.linalg.LinAlgError, RuntimeError, FloatingPointError) as exc:
        row.update(model_status="model_failed", interpretation_status="model_failed",
                   valid_for_inference=False, warning=row["warning"] + "; " + str(exc))
        if not recorded:
            attempts.append({**row, "model_attempted": name, "selected": False})
    return row


def fit_baseline_cox_model(task, data, row, attempts):
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test
    from lifelines.exceptions import ConvergenceError, ConvergenceWarning
    row["model_attempted"] = "Cox proportional hazards"
    diagnostics = {"cox_failure_reason": "none", "cox_exception_type": "",
        "cox_warning_types": "", "cox_warning_messages": "", "cox_raw_coefficients": "",
        "cox_covariance": "", "covariance_min_eigenvalue": np.nan,
        "information_condition_number": np.nan, "hessian_min_information_eigenvalue": np.nan}
    failure_reason = "design_construction_failed"
    try:
        _, design = patsy.dmatrices(row["formula"], data, return_type="dataframe", NA_action="raise")
        design = design.drop(columns="Intercept")
        if not design.index.equals(data.index):
            failure_reason = "row_alignment_mismatch"
            raise ValueError("Cox design must preserve the exact selected rows and order")
        diagnostics.update(build_cox_design_diagnostics(design, data))
        if not diagnostics["design_finite"]:
            failure_reason = "nonfinite_design"
            raise ValueError("Cox design contains nonfinite values")
        if diagnostics["design_rank"] < diagnostics["design_parameters"]:
            failure_reason = "rank_deficient_design"
            raise ValueError("Cox selected design is rank deficient")
        if diagnostics["n_nonpositive_times"] or diagnostics["n_time_nonfinite"] or diagnostics["n_invalid_event_values"]:
            failure_reason = "invalid_time_or_event_coding"
            raise ValueError("Cox requires positive finite observed times and binary events")
        design["time_years"], design["event"] = data.time_years.to_numpy(), data.y.to_numpy()
        failure_reason = "cox_fit_exception"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fitter = CoxPHFitter(penalizer=0.)
            try:
                fitter.fit(design, duration_col="time_years", event_col="event")
            finally:
                diagnostics["cox_warning_types"] = ";".join(w.category.__name__ for w in caught)
                diagnostics["cox_warning_messages"] = "; ".join(str(w.message) for w in caught)
        bad = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        covariance = fitter.variance_matrix_.to_numpy(dtype=float)
        diagnostics["cox_raw_coefficients"] = json.dumps(_json_safe(fitter.summary[["coef", "se(coef)", "p"]].to_dict()), allow_nan=False)
        diagnostics["cox_covariance"] = json.dumps(_json_safe(covariance.tolist()), allow_nan=False)
        covariance_valid = np.isfinite(covariance).all() and np.allclose(covariance, covariance.T)
        if covariance_valid:
            minimum = float(np.linalg.eigvalsh(covariance).min())
            diagnostics["covariance_min_eigenvalue"] = minimum
            covariance_valid = minimum > 0
            diagnostics["information_condition_number"] = float(np.linalg.cond(covariance))
        hessian = getattr(fitter, "_hessian_", None)
        if hessian is not None and np.isfinite(np.asarray(hessian)).all():
            diagnostics["hessian_min_information_eigenvalue"] = float(np.linalg.eigvalsh(-hessian).min())
        if bad or not covariance_valid:
            failure_reason = "cox_convergence_warning" if bad else "invalid_covariance"
            raise ValueError(failure_reason)
        summary = fitter.summary.loc["x"]
        values = summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].astype(float)
        if (not np.isfinite(values).all() or not np.isfinite(summary["se(coef)"]) or
                values.iloc[1] <= 0 or not 0 <= values.iloc[3] <= 1 or summary["se(coef)"] <= 0):
            failure_reason = "invalid_coefficient_inference"
            raise ValueError("Cox invalid coefficient inference")
        row.update(model_used="Cox proportional hazards", converged=True, valid_for_inference=True,
            model_status="ok", estimate=values.iloc[0], ci95_low=values.iloc[1],
            ci95_high=values.iloc[2], p_value=values.iloc[3], standard_error=float(summary["se(coef)"]), interpretation_status=
            "sensitivity_valid" if task.sensitivity != "none" else
            "exploratory_sparse" if row["adjustment_status"] != "full" else "primary_valid")
        try:
            ph = proportional_hazard_test(fitter, design, time_transform="rank")
            p = float(ph.summary.loc["x", "p"])
            row.update(ph_assumption_p_value=p,
                       ph_assumption_status="warning" if p < .05 else "pass" if np.isfinite(p) else "not_estimable")
            if p < .05:
                row["interpretation_status"] = "exploratory_ph_warning"
                row["warning"] += "; Predictor proportional-hazards assumption warning"
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
            row.update(ph_assumption_status="not_estimable", warning=row["warning"] + "; PH test: " + str(exc),
                       interpretation_status="exploratory_ph_warning")
    except (ValueError, TypeError, KeyError, np.linalg.LinAlgError, RuntimeError, FloatingPointError, ConvergenceError, patsy.PatsyError) as exc:
        diagnostics.update(cox_failure_reason=failure_reason, cox_exception_type=type(exc).__name__)
        row.update(model_status="model_failed", interpretation_status="model_failed", converged=False,
            valid_for_inference=False, warning=row["warning"] + "; " + str(exc))
        for column in ("estimate", "standard_error", "ci95_low", "ci95_high", "p_value", "q_value"):
            row[column] = np.nan
    row["cox_failure_reason"] = diagnostics["cox_failure_reason"]
    attempts.append({**row, **diagnostics, "selected": row["valid_for_inference"]})
    return row


def fit_lagged_essdai_model(task, data, row, attempts):
    return _fit_gee(task, data, row, attempts, Gaussian())


def fit_timevarying_event_model(task, data, row, attempts):
    row["fallback_used"] = True
    return _fit_gee(task, data, row, attempts, Poisson(), correlation=Independence())


def fit_task(task, data, metadata, attempts):
    row = result_template(task, metadata)
    if not metadata["supported_for_model"]:
        if task.analysis_type == "cross_domain":
            row["model_status"] = "descriptive_only"
        LOG.info("Skipped %s / %s / %s: %s", task.analysis_type, task.spec.name, task.outcome, row["support_reason"])
        return row
    LOG.info("Attempt %s / %s / %s (%s)", task.analysis_type, task.spec.name, task.outcome, task.sensitivity)
    row = {"trajectory": fit_baseline_essdai_model, "cox": fit_baseline_cox_model,
           "lagged": fit_lagged_essdai_model, "poisson": fit_timevarying_event_model}[task.kind](task, data, row, attempts)
    status = "failed" if not row["valid_for_inference"] else (
        "alternative_representation" if not task.spec.primary_canonical else
        "sensitivity" if task.sensitivity != "none" else "primary")
    row.update(claim_status="sensitivity" if task.sensitivity != "none" else status, inference_tier=status)
    return row
