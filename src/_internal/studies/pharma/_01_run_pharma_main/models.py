"""Statistical models and inference for the study."""

from __future__ import annotations

import logging
import math
import warnings
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning
from src.studies._shared import validate_predictors
from .datasets import _binary, _numeric, POPS


def transition_associations(frame: pd.DataFrame, availability: pd.DataFrame, resolved: dict, config: dict) -> pd.DataFrame:
    """Fit transition-specific proportional intensity models with FROM covariates.

    A Poisson likelihood with log(interval_years) offset estimates a cause-specific
    continuous-time transition intensity ratio for each pre-transition exposure.
    """
    minimum = int(config["minimum_counts"]["events_for_multivariable_model"])
    eligible = availability.loc[availability.available_for_transition_model &
                                ~availability.feature.isin(["essdai_total", "esspri_total"]), "feature"]
    rows = []
    for origin in POPS:
        origin_frame = frame[frame.from_pop.eq(origin)]
        for destination in POPS:
            if destination == origin: continue
            events = int(origin_frame.to_pop.eq(destination).sum())
            for feature in eligible:
                source = resolved[feature][1]
                if source.endswith("_ordinal_score"):
                    predictor_type = "ordinal"
                    effect_scale = "per_1_level_increase"
                elif source.endswith("_active"):
                    predictor_type = "binary"
                    effect_scale = "active_vs_inactive"
                else:
                    predictor_type = "continuous"
                    effect_scale = "per_1_unit_increase"
                canonical_exposure = f"from_{feature}"
                source_exposure = f"from_{source}"
                exposure = (
                    canonical_exposure
                    if canonical_exposure in origin_frame.columns
                    else source_exposure
                )
                validate_predictors([exposure])
                sample = origin_frame[["patient_id", "to_pop", "interval_years", exposure]].dropna().copy()
                sample["event"] = sample.to_pop.eq(destination).astype(int)
                x = sample[exposure]
                if not pd.api.types.is_numeric_dtype(x):
                    numeric_candidate = pd.to_numeric(x, errors="coerce")
                    nonmissing = int(x.notna().sum())
                    numeric_fraction = (numeric_candidate.notna().sum() / nonmissing
                                        if nonmissing else 0.0)
                    if numeric_fraction >= 0.8:
                        x = numeric_candidate
                    else:
                        interpreted = _binary(x)
                        if interpreted.notna().sum() == 0 and x.dropna().nunique() == 2:
                            interpreted = pd.Series(
                                pd.factorize(x)[0], index=x.index
                            ).where(x.notna())
                        x = interpreted
                fitdata = pd.DataFrame({"patient_id": sample.patient_id,
                                        "event": sample.event, "x": _numeric(x),
                                        "time": sample.interval_years}).dropna()
                fitdata["event"] = pd.to_numeric(fitdata["event"], errors="coerce").astype(float)
                fitdata["x"] = pd.to_numeric(fitdata["x"], errors="coerce").astype(float)
                fitdata["time"] = pd.to_numeric(fitdata["time"], errors="coerce").astype(float)
                fitdata = fitdata.dropna()
                modeled_as_binary = predictor_type == "binary"
                cell_counts = {"n_exposed_events": np.nan, "n_unexposed_events": np.nan,
                               "n_exposed_nonevents": np.nan, "n_unexposed_nonevents": np.nan}
                if modeled_as_binary:
                    cell_counts = {
                        "n_exposed_events": int(((fitdata.x == 1) & (fitdata.event == 1)).sum()),
                        "n_unexposed_events": int(((fitdata.x == 0) & (fitdata.event == 1)).sum()),
                        "n_exposed_nonevents": int(((fitdata.x == 1) & (fitdata.event == 0)).sum()),
                        "n_unexposed_nonevents": int(((fitdata.x == 0) & (fitdata.event == 0)).sum()),
                    }
                status = "insufficient_events"; estimate = low = high = pvalue = np.nan
                perfect_separation = False
                if int(sample.event.sum()) >= minimum and int((1-sample.event).sum()) >= minimum and sample[exposure].nunique() > 1:
                    try:
                        import statsmodels.api as sm
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            model = sm.GLM(
                                fitdata.event,
                                sm.add_constant(fitdata.x),
                                family=sm.families.Poisson(),
                                offset=np.log(fitdata.time),
                            ).fit(cov_type="cluster", cov_kwds={"groups": fitdata.patient_id.to_numpy()})
                            perfect_separation = any(
                                issubclass(warning.category, PerfectSeparationWarning)
                                for warning in caught
                            )
                        beta, se = model.params["x"], model.bse["x"]
                        estimate, low, high, pvalue = math.exp(beta), math.exp(beta-1.96*se), math.exp(beta+1.96*se), model.pvalues["x"]
                        status = "success"
                    except Exception as exc:
                        logging.warning("Intensity model failed for %s %s->%s: %s", feature, origin, destination, exc)
                        status = "model_failed"
                interpretability_status, interpretability_reason = "not_estimable", f"model_status_{status}"
                if status == "success":
                    if perfect_separation:
                        interpretability_status = "unstable_perfect_separation"
                        interpretability_reason = "perfect_separation_detected"
                    elif modeled_as_binary and any(value < 5 for value in cell_counts.values()):
                        interpretability_status = "unstable_sparse_cells"
                        interpretability_reason = "one_or_more_2x2_cells_lt_5"
                    elif not all(np.isfinite(value) and value > 0 for value in (estimate, low, high)):
                        interpretability_status = "unstable_extreme_estimate"
                        interpretability_reason = "ci_or_estimate_non_finite_or_nonpositive"
                    elif estimate < 0.1 or estimate > 10:
                        interpretability_status = "unstable_extreme_estimate"
                        interpretability_reason = "estimate_outside_0.1_to_10"
                    elif low < 0.1 or high > 10:
                        interpretability_status = "unstable_extreme_estimate"
                        interpretability_reason = "ci_extends_outside_0.1_to_10"
                    else:
                        interpretability_status = "interpretable"
                        interpretability_reason = ""
                rows.append({"from_pop": origin, "to_pop": destination,
                             "transition_pair": f"{origin} -> {destination}",
                             "exposure": feature, "exposure_family": resolved[feature][0],
                             "predictor_type": predictor_type, "effect_scale": effect_scale,
                             "n_intervals": len(fitdata), "n_patients": int(fitdata.patient_id.nunique()),
                             "n_clusters": int(fitdata.patient_id.nunique()),
                             "se_type": "cluster_patient", "cluster_variable": "patient_id",
                             "events": int(fitdata.event.sum()),
                             "nonevents": int((1-fitdata.event).sum()), **cell_counts,
                             "estimate": estimate, "ci95_low": low, "ci95_high": high,
                             "p_value": pvalue, "model_status": status,
                             "interpretability_status": interpretability_status,
                             "interpretability_reason": interpretability_reason})
    return pd.DataFrame(rows)


def ml_feasibility(frame: pd.DataFrame, availability: pd.DataFrame, config: dict) -> pd.DataFrame:
    thresholds, rows = config["minimum_counts"], []
    candidates = availability[~availability.family.isin(["essdai"])]
    covered = int(candidates.available_for_transition_model.sum())
    for origin in POPS:
        g = frame[frame.from_pop.eq(origin)]
        for destination in POPS:
            if destination == origin: continue
            events = int(g.to_pop.eq(destination).sum()); nonevents = len(g) - events
            if g.patient_id.nunique() < thresholds["patients_for_prediction"]: status = "insufficient_patients"
            elif events < thresholds["events_for_prediction"]: status = "insufficient_events"
            elif nonevents < thresholds["nonevents_for_prediction"]: status = "insufficient_nonevents"
            elif covered == 0: status = "insufficient_variable_coverage"
            else: status = "potentially_feasible"
            rows.append({"target": f"{origin} -> {destination}", "origin_pop": origin,
                         "destination_pop": destination, "n_intervals": len(g),
                         "n_patients": int(g.patient_id.nunique()), "events": events,
                         "nonevents": nonevents, "n_candidate_variables": len(candidates),
                         "n_variables_with_sufficient_coverage": covered, "status": status})
    return pd.DataFrame(rows)


def longitudinal_models(master: pd.DataFrame, resolved: dict) -> pd.DataFrame:
    """Fit simple time-aware repeated-measure models when data support them."""
    rows = []
    for feature, (family, source) in resolved.items():
        if feature not in ("essdai_total", "esspri_total") and family != "essdai_domain":
            continue
        baseline = master.loc[master.is_clinical_baseline.fillna(False).astype(bool),
                              ["patient_id", "clinical_anchor_date"]].rename(
                                  columns={"clinical_anchor_date": "baseline_date"})
        work = master[["patient_id", "clinical_anchor_date", source]].merge(
            baseline, on="patient_id", how="left", validate="many_to_one")
        binary_domain = family == "essdai_domain" and source.endswith("_active")
        work["value"] = _binary(work[source]) if binary_domain else _numeric(work[source])
        work.dropna(subset=["value", "clinical_anchor_date", "baseline_date"], inplace=True)
        work["time_years"] = (pd.to_datetime(work.clinical_anchor_date) -
                              pd.to_datetime(work.baseline_date)).dt.days / 365.25
        repeated = work.groupby("patient_id").size().ge(2).sum()
        status, estimate, low, high, pvalue = "insufficient_repeated_measures", *([np.nan] * 4)
        if len(work) >= 10 and repeated >= 3 and work.time_years.nunique() > 1:
            try:
                import statsmodels.api as sm
                if binary_domain:
                    fit = sm.GEE(work.value.astype(float), sm.add_constant(work.time_years),
                                 groups=work.patient_id, family=sm.families.Binomial()).fit()
                    model = "GEE_binomial"; beta, se = fit.params["time_years"], fit.bse["time_years"]
                    estimate, low, high = math.exp(beta), math.exp(beta-1.96*se), math.exp(beta+1.96*se)
                else:
                    fit = sm.MixedLM.from_formula("value ~ time_years", groups="patient_id", data=work).fit(reml=False)
                    model = "linear_mixed_effects"; estimate, se = fit.params["time_years"], fit.bse["time_years"]
                    low, high = estimate-1.96*se, estimate+1.96*se
                pvalue, status = fit.pvalues["time_years"], "success"
            except Exception as exc:
                logging.warning("Longitudinal model failed for %s: %s", feature, exc)
                model, status = ("GEE_binomial" if binary_domain else "linear_mixed_effects"), "model_failed"
        else:
            model = "GEE_binomial" if binary_domain else "linear_mixed_effects"
        rows.append({"feature": feature, "model": model, "n_observations": len(work),
                     "n_patients": int(work.patient_id.nunique()), "patients_with_repeated_measures": int(repeated),
                     "time_effect": estimate, "ci95_low": low, "ci95_high": high,
                     "p_value": pvalue, "model_status": status})
    return pd.DataFrame(rows)
