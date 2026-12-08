"""Sensitivity analyses for the study."""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from statsmodels.regression.mixed_linear_model import MixedLM
from config import (
    ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS,
    ESSDAI_FOLLOWUP_DURATION_BANDS_YEARS,
    ESSDAI_MAX_VALID,
)
from .continuous_models import (
    assess_mixedlm_fit,
    continuous_model_data,
    _fixed_effect_inference_valid,
    MIN_REPEATED_PATIENTS,
    _warning_text,
)
from .endpoints import absolute_change_strata, _delta_proportion


def observation_opportunity_bands(endpoints):
    """Assign every evaluable patient once per dimension, retaining date ties."""
    a, b = ESSDAI_FOLLOWUP_DURATION_BANDS_YEARS
    if not (0 < a < b < np.inf):
        raise ValueError("Follow-up band boundaries must be positive, finite and increasing")
    duration_labels = (f"<{a:g}y", f"{a:g}-<{b:g}y", f">={b:g}y")
    duration = pd.to_numeric(endpoints.followup_years, errors="coerce")
    visits = pd.to_numeric(endpoints.n_essdai_followup_assessments, errors="coerce")
    return {
        "followup_duration": pd.cut(duration.where(duration.gt(0)), [0, a, b, np.inf],
                                    labels=duration_labels, right=False),
        "followup_assessment_count": pd.cut(visits.where(visits.ge(1) & visits.mod(1).eq(0)),
                                           [1, 2, 3, np.inf], labels=("1", "2", ">=3"), right=False),
    }


def summarize_observation_opportunity_sensitivity(endpoints: pd.DataFrame) -> pd.DataFrame:
    """Observed proportions conditional on post-baseline follow-up, not risks."""
    rows = []
    for stratifier, bands in observation_opportunity_bands(endpoints).items():
        for stype, state, group in absolute_change_strata(endpoints):
            for band in bands.cat.categories:
                g = group.loc[bands.loc[group.index].eq(band)]
                for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS:
                    row = {"stratifier": stratifier, "stratum_type": stype,
                           "baseline_state": state, "band": band, "threshold_abs": k,
                           "n_patients_evaluable": len(g)}
                    for assessment in ("ever", "last"):
                        n = int(g[f"{assessment}_worsened_ge{k}"].sum())
                        prop = _delta_proportion(n, len(g))
                        row.update({f"n_{assessment}_worsened": n,
                                    f"pct_{assessment}_worsened": prop["pct_patients"],
                                    f"ci95_low_{assessment}": prop["ci95_low"],
                                    f"ci95_high_{assessment}": prop["ci95_high"]})
                    row["n_ever_not_last"] = int((g[f"ever_worsened_ge{k}"] & ~g[f"last_worsened_ge{k}"]).sum())
                    for source, label in (("followup_years", "followup_years"),
                            ("n_essdai_followup_assessments", "n_followup_assessments"),
                            ("n_distinct_essdai_followup_dates", "n_distinct_followup_dates")):
                        row[f"median_{label}"] = g[source].median() if len(g) else np.nan
                    # Support annotation only, never a suppression or eligibility rule.
                    row["support_note"] = "not_estimable" if not len(g) else "sparse" if len(g) < 10 else "descriptive_only"
                    rows.append(row)
    return pd.DataFrame(rows)


def summarize_baseline_change_opportunity(endpoints: pd.DataFrame) -> pd.DataFrame:
    """Supplement primary denominators with mathematical floor/ceiling support."""
    rows = []
    for _, state, g in absolute_change_strata(endpoints):
        for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS:
            row = {"baseline_state": state, "threshold_abs": k, "n_evaluable": len(g)}
            for direction, possible in (("improve", g.baseline_essdai.ge(k)),
                    ("worsen", g.baseline_essdai.add(k).le(ESSDAI_MAX_VALID))):
                status = "improved" if direction == "improve" else "worsened"
                event = g[f"last_{status}_ge{k}"]
                n_possible, n_event = int(possible.sum()), int(event.sum())
                n_among = int((event & possible).sum())
                row.update({f"n_can_{direction}_by_k": n_possible,
                            f"n_cannot_{direction}_by_k": len(g) - n_possible,
                            f"n_last_{status}_all": n_event,
                            f"pct_last_{status}_all": _delta_proportion(n_event, len(g))["pct_patients"],
                            f"n_last_{status}_among_possible": n_among,
                            f"pct_last_{status}_among_possible": _delta_proportion(n_among, n_possible)["pct_patients"]})
            rows.append(row)
    return pd.DataFrame(rows)


def continuous_sensitivities(data, outcome, label):
    """Actual random-slope and quadratic fits, never used as primary results.

    ML AIC/BIC comparisons are only labeled comparable on identical rows and
    random-effect structure. Gaussian GEE AIC is deliberately not compared.
    """
    all_data = continuous_model_data(data, outcome)
    support = all_data.groupby("patient_id").time.nunique()
    slope_data = all_data.loc[all_data.patient_id.isin(support.index[support.ge(3)])]
    rows = []
    for analysis, d, formula, re_formula in (
        ("random_slope", slope_data, "y ~ time", "~time"),
        ("linear_same_cohort", all_data, "y ~ time", "1"),
        ("quadratic_time", all_data, "y ~ time + I(time ** 2)", "1")):
        fit = None
        diag = {"converged": False, "singular": False, "random_intercept_variance": np.nan}
        row = {"outcome": label, "analysis": analysis, "n_patients": d.patient_id.nunique(),
               "n_observations": len(d), "model_status": "insufficient_support",
               "interpretation_status": "descriptive_only", "AIC": np.nan,
               "BIC": np.nan, "logLik": np.nan, "random_slope_variance": np.nan,
               "random_effect_correlation": np.nan, "quadratic_estimate": np.nan,
               "quadratic_p_value": np.nan, "ic_comparable": False,
               "comparison_note": "No valid comparable ML fit"}
        if d.patient_id.nunique() >= MIN_REPEATED_PATIENTS and d.time.nunique() >= 3:
            caught = []
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fit = MixedLM.from_formula(formula, groups="patient_id", re_formula=re_formula,
                        data=d).fit(reml=False, method="lbfgs", disp=False)
                diag = assess_mixedlm_fit(fit, caught)
                valid = diag["valid_for_primary_inference"] and _fixed_effect_inference_valid(fit)
                row.update(model_status="ok" if valid else "singular_not_interpretable"
                           if diag["singular"] or diag["boundary"] else "unstable",
                           interpretation_status="sensitivity_valid" if valid else "not_interpretable",
                           AIC=float(fit.aic), BIC=float(fit.bic), logLik=float(fit.llf),
                           estimate=float(fit.params.time), ci95_low=float(fit.conf_int().loc["time", 0]),
                           ci95_high=float(fit.conf_int().loc["time", 1]), p_value=float(fit.pvalues.time))
                if analysis == "random_slope":
                    cov = np.asarray(fit.cov_re, dtype=float)
                    row["random_slope_variance"] = cov[1, 1]
                    denom = np.sqrt(cov[0, 0]*cov[1, 1]) if cov[0, 0]*cov[1, 1] > 0 else 0
                    row["random_effect_correlation"] = cov[0, 1]/denom if denom else np.nan
                if analysis == "quadratic_time":
                    row.update(quadratic_estimate=float(fit.params["I(time ** 2)"]),
                               quadratic_p_value=float(fit.pvalues["I(time ** 2)"]),
                               note="Descriptive evidence of non-linear observed trajectory only")
            except Exception as exc:
                row.update(model_status="failed", note=str(exc))
                diag["warning_text"] = _warning_text(caught)
        rows.append({**row, **diag})
    linear, quadratic = rows[1:]
    if linear["model_status"] == quadratic["model_status"] == "ok":
        for row in (linear, quadratic):
            row.update(ic_comparable=True, comparison_note="ML; identical cohort and random intercept")
    return pd.DataFrame(rows)
