"""Laboratory summaries and associations by Pop transition."""

from __future__ import annotations

import logging
import math
import warnings
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning
from .datasets import _binary, _numeric, POPS, _transition_pairs


def _change_table(frame: pd.DataFrame, variables: dict[str, str]) -> pd.DataFrame:
    rows = []
    for pair, group in frame.groupby("transition_pair", sort=True):
        for label, stem in variables.items():
            endpoint_stem = "essdai_total" if stem == "essdai" else stem
            fcol, tcol, dcol = f"from_{endpoint_stem}", f"to_{endpoint_stem}", f"delta_{stem}"
            if not {fcol, tcol, dcol}.issubset(group):
                continue
            paired = group[group[fcol].notna() & group[tcol].notna()]
            delta = _numeric(paired[dcol])
            rows.append({"transition_pair": pair, "variable": label, "n_paired": len(paired),
                         "from_median": _numeric(paired[fcol]).median(), "to_median": _numeric(paired[tcol]).median(),
                         "median_change": delta.median(), "q1_change": delta.quantile(.25),
                         "q3_change": delta.quantile(.75),
                         "median_change_per_year": (delta / paired.interval_years).median()})
    return pd.DataFrame(rows, columns=["transition_pair", "variable", "n_paired", "from_median",
        "to_median", "median_change", "q1_change", "q3_change", "median_change_per_year"])


def _lab_unit(group: pd.DataFrame, spec: dict) -> str:
    column = spec.get("unit_column", "")
    if not column:
        return ""
    values = pd.concat([group.get(f"from_{column}", pd.Series(dtype=object)),
                        group.get(f"to_{column}", pd.Series(dtype=object))]).dropna()
    return " | ".join(map(str, values.astype(str).str.strip().replace("", np.nan).dropna().unique()))


def lab_availability(frame: pd.DataFrame, labs: list[dict], config: dict) -> pd.DataFrame:
    """Assess each profiled lab in each transition, rather than globally."""
    change_minimum = int(config["minimum_counts"]["cell_for_modeling"])
    association_minimum = int(config["minimum_counts"]["events_for_multivariable_model"])
    rows = []
    for spec in labs:
        lab = spec["lab"]
        fcol, tcol = f"from_lab__{lab}", f"to_lab__{lab}"
        for pair in _transition_pairs():
            origin, destination = pair.split(" -> ")
            group = frame[frame.transition_pair.eq(pair)]
            origin_group = frame[frame.from_pop.eq(origin)]
            before, after = group[fcol].notna(), group[tcol].notna()
            paired = before & after
            association_sample = origin_group[origin_group[fcol].notna()]
            events = int(association_sample.to_pop.eq(destination).sum())
            nonevents = len(association_sample) - events
            n_unique_from = int(group.loc[before, fcol].nunique())
            n_unique_to = int(group.loc[after, tcol].nunique())
            eligible_change = bool(paired.sum() >= change_minimum and
                                   n_unique_from > 1 and n_unique_to > 1)
            if association_sample.empty:
                reason = "insufficient_coverage"
            elif association_sample[fcol].nunique() <= 1:
                reason = "insufficient_variability"
            elif events < association_minimum:
                reason = "insufficient_events"
            elif nonevents < association_minimum:
                reason = "insufficient_nonevents"
            else:
                reason = ""
            rows.append({"lab": lab, "transition_pair": pair,
                         "result_source": spec["result_source"], "unit": _lab_unit(group, spec),
                         "n_from": int(before.sum()), "n_to": int(after.sum()),
                         "n_paired": int(paired.sum()),
                         "n_patients_paired": int(group.loc[paired, "patient_id"].nunique()),
                         "pct_from_available": float(before.mean()) if len(group) else 0.0,
                         "pct_to_available": float(after.mean()) if len(group) else 0.0,
                         "pct_paired": float(paired.mean()) if len(group) else 0.0,
                         "n_unique_from": n_unique_from, "n_unique_to": n_unique_to,
                         "eligible_for_change": eligible_change,
                         "eligible_for_association": not bool(reason),
                         "exclusion_reason": reason})
    return pd.DataFrame(rows, columns=[
        "lab", "transition_pair", "result_source", "unit", "n_from", "n_to",
        "n_paired", "n_patients_paired", "pct_from_available", "pct_to_available",
        "pct_paired", "n_unique_from", "n_unique_to", "eligible_for_change",
        "eligible_for_association", "exclusion_reason",
    ])


def lab_changes_by_transition(frame: pd.DataFrame, labs: list[dict]) -> pd.DataFrame:
    rows = []
    for spec in labs:
        lab = spec["lab"]
        fcol, tcol = f"from_lab__{lab}", f"to_lab__{lab}"
        for pair in _transition_pairs():
            group = frame[frame.transition_pair.eq(pair)]
            paired = group[fcol].notna() & group[tcol].notna()
            values = group.loc[paired]
            delta = values[f"delta_lab__{lab}"]
            rows.append({"transition_pair": pair, "lab": lab, "unit": _lab_unit(group, spec),
                         "n_paired": int(paired.sum()),
                         "n_patients": int(values.patient_id.nunique()),
                         "from_median": values[fcol].median(), "to_median": values[tcol].median(),
                         "median_change": delta.median(), "q1_change": delta.quantile(.25),
                         "q3_change": delta.quantile(.75),
                         "median_change_per_year": values[f"delta_per_year_lab__{lab}"].median(),
                         "median_standardized_change": values[f"delta_z_lab__{lab}"].median()})
    return pd.DataFrame(rows, columns=[
        "transition_pair", "lab", "unit", "n_paired", "n_patients",
        "from_median", "to_median", "median_change", "q1_change", "q3_change",
        "median_change_per_year", "median_standardized_change",
    ])


def lab_reference_transitions(frame: pd.DataFrame, labs: list[dict]) -> pd.DataFrame:
    rows = []
    for spec in labs:
        lab = spec["lab"]
        for pair in _transition_pairs():
            group = frame[frame.transition_pair.eq(pair)]
            fcol, tcol = f"from_lab__{lab}", f"to_lab__{lab}"
            known = group[fcol].notna() & group[tcol].notna()
            counts = group.loc[known].groupby([fcol, tcol], dropna=False).size()
            total = int(counts.sum())
            for (before, after), count in counts.items():
                rows.append({"transition_pair": pair, "lab": lab,
                             "from_status": before, "to_status": after,
                             "n": int(count), "pct": count / total if total else np.nan})
    return pd.DataFrame(rows, columns=["transition_pair", "lab", "from_status", "to_status", "n", "pct"])


def _bh_adjust(pvalues: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=pvalues.index, dtype=float)
    valid = pvalues.dropna().sort_values()
    if valid.empty:
        return result
    adjusted = valid * len(valid) / np.arange(1, len(valid) + 1)
    adjusted = adjusted.iloc[::-1].cummin().iloc[::-1].clip(upper=1)
    result.loc[adjusted.index] = adjusted
    return result


def lab_transition_associations(frame: pd.DataFrame, labs: list[dict], config: dict) -> pd.DataFrame:
    """Fit exploratory univariable intensity models using FROM labs only."""
    minimum = int(config["minimum_counts"]["events_for_multivariable_model"])
    rows = []
    for origin in POPS:
        origin_frame = frame[frame.from_pop.eq(origin)]
        for destination in POPS:
            if destination == origin:
                continue
            for spec in labs:
                lab, exposure = spec["lab"], f"from_lab__{spec['lab']}"
                sample = origin_frame[["patient_id", "to_pop", "interval_years", exposure]].copy()
                sample["x"] = _numeric(sample[exposure])
                sample["event"] = sample.to_pop.eq(destination).astype(int)
                fitdata = sample.dropna(subset=["x", "interval_years"]).copy()
                events = int(fitdata.event.sum()); nonevents = len(fitdata) - events
                if fitdata.empty:
                    status = "insufficient_coverage"
                elif fitdata.x.nunique() <= 1:
                    status = "insufficient_variability"
                elif events < minimum:
                    status = "insufficient_events"
                elif nonevents < minimum:
                    status = "insufficient_nonevents"
                else:
                    status = "ready"
                estimate = low = high = pvalue = np.nan
                perfect_separation = False
                if status == "ready":
                    try:
                        import statsmodels.api as sm
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            fit = sm.GLM(
                                fitdata.event.astype(float),
                                sm.add_constant(fitdata.x.astype(float)),
                                family=sm.families.Poisson(),
                                offset=np.log(fitdata.interval_years.astype(float)),
                            ).fit(cov_type="cluster", cov_kwds={"groups": fitdata.patient_id.to_numpy()})
                            perfect_separation = any(
                                issubclass(warning.category, PerfectSeparationWarning)
                                for warning in caught
                            )
                        beta, se = fit.params["x"], fit.bse["x"]
                        estimate, low, high = math.exp(beta), math.exp(beta - 1.96*se), math.exp(beta + 1.96*se)
                        pvalue, status = fit.pvalues["x"], "success"
                    except Exception as exc:
                        logging.warning("Lab intensity model failed for %s %s->%s: %s", lab, origin, destination, exc)
                        status = "model_failed"
                interpretation, reason = "not_estimable", f"model_status_{status}"
                if status == "success":
                    if perfect_separation:
                        interpretation, reason = ("unstable_perfect_separation",
                                                  "perfect_separation_detected")
                    elif not all(np.isfinite(x) and x > 0 for x in (estimate, low, high)):
                        interpretation, reason = "unstable_extreme_estimate", "ci_or_estimate_non_finite_or_nonpositive"
                    elif estimate < .1 or estimate > 10:
                        interpretation, reason = "unstable_extreme_estimate", "estimate_outside_0.1_to_10"
                    elif low < .1 or high > 10:
                        interpretation, reason = "unstable_extreme_estimate", "ci_extends_outside_0.1_to_10"
                    else:
                        interpretation, reason = "interpretable", ""
                rows.append({"from_pop": origin, "to_pop": destination, "lab": lab,
                             "transition_pair": f"{origin} -> {destination}",
                             "exposure": lab, "exposure_family": "laboratory",
                             "predictor_type": "continuous", "effect_scale": "per_1_unit_increase",
                             "n_intervals": len(fitdata), "n_patients": int(fitdata.patient_id.nunique()),
                             "n_clusters": int(fitdata.patient_id.nunique()),
                             "se_type": "cluster_patient", "cluster_variable": "patient_id",
                             "events": events, "nonevents": nonevents, "estimate": estimate,
                             "ci95_low": low, "ci95_high": high, "p_value": pvalue,
                             "q_value": np.nan, "model_status": status,
                             "interpretability_status": interpretation,
                             "interpretability_reason": reason})
    output = pd.DataFrame(rows, columns=[
        "from_pop", "to_pop", "transition_pair", "lab", "exposure", "exposure_family",
        "predictor_type", "effect_scale", "n_intervals", "n_patients", "n_clusters",
        "se_type", "cluster_variable", "events",
        "nonevents", "estimate", "ci95_low", "ci95_high", "p_value", "q_value",
        "model_status", "interpretability_status", "interpretability_reason",
    ])
    if not output.empty:
        output["q_value"] = output.groupby(
            ["from_pop", "to_pop"])["p_value"].transform(_bh_adjust)
    return output


def _serology(frame: pd.DataFrame, resolved: dict) -> pd.DataFrame:
    rows = []
    for feature, (family, source) in resolved.items():
        if family != "serology": continue
        before, after = _binary(frame[f"from_{source}"]), _binary(frame[f"to_{source}"])
        status = pd.Series("unknown", index=frame.index)
        known = before.notna() & after.notna()
        status.loc[known] = before[known].map({0.: "negative", 1.: "positive"}) + " -> " + after[known].map({0.: "negative", 1.: "positive"})
        work = pd.DataFrame({"transition_pair": frame.transition_pair, "marker": feature, "status": status})
        counts = work.groupby(["transition_pair", "marker", "status"]).size().rename("n").reset_index()
        counts["n_intervals"] = counts.groupby(["transition_pair", "marker"])["n"].transform("sum")
        counts["pct"] = counts.n / counts.n_intervals
        rows.append(counts)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["transition_pair", "marker", "status", "n", "n_intervals", "pct"])
