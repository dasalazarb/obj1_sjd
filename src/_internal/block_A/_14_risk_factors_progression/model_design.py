"""Progression model design, support and diagnostics."""

from __future__ import annotations

import hashlib
import json
import numpy as np
import pandas as pd
import patsy
from .composition import canonical_domain_weights
from .contracts import (
    ADJUSTMENT_LEVELS,
    ADJUSTMENT_RULE_VERSION,
    ADJUSTMENT_SELECTION_RULE,
    ESSDAI,
    EVENTS_PER_PARAMETER,
    MIN_DOMAIN_EVENTS,
    MIN_EVENTS_COX,
    MIN_EXPOSED,
    MIN_EXPOSED_EVENTS,
    MIN_INTERVALS,
    MIN_PATIENTS_MODEL,
    MIN_PREDICTOR_VARIATION,
    MIN_REPEATED_PATIENTS,
    MIN_UNEXPOSED,
)


def _family(task):
    group = {"essdai_domain": "organ_domains", "glandular": "clinical",
             "extended_clinical": "clinical"}.get(task.spec.family, task.spec.family)
    if task.analysis_type == "cross_domain":
        return "cross_domain__incident_domain"
    scope = task.analysis_type
    if task.sensitivity != "none" or task.spec.primary_role == "sensitivity":
        scope = "sensitivity_" + scope + "_" + task.sensitivity
    return f"{scope}_{group}__{task.outcome}"


def _scaled_values(values, spec):
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    if spec.transform == "binary_active":
        return numeric.gt(0).astype(float).where(numeric.notna()), np.nan, np.nan
    mean, sd = numeric.mean(), numeric.std(ddof=1)
    if spec.transform == "zscore":
        return (numeric-mean)/sd if pd.notna(sd) and sd > 0 else numeric*np.nan, mean, sd
    return numeric, np.nan, np.nan


def _design_formula(task, adjustment, data=None):
    if task.kind == "trajectory":
        terms = ["x * time"]
    elif task.kind == "lagged":
        terms = ["x"] + [c for c in (task.state_covariate, "interval_years")
                           if data is None or data[c].nunique(dropna=True) > 1]
    elif task.kind == "poisson":
        terms = ["x", "C(time_band)"]
    else:
        terms = ["x"]
    terms += ["C(sex)" if c == "sex" else c for c in adjustment]
    return "y ~ " + " + ".join(terms)


def _support_counts(data, task):
    numeric = pd.to_numeric(data.x, errors="coerce")
    categorical = task.spec.variable_type in {"binary", "ordinal"} or task.spec.transform == "binary_active"
    # Exposure counts for ordinal scores use active >0, but effect is per level.
    positive = numeric.gt(0) if categorical else pd.Series(False, index=data.index)
    negative = numeric.eq(0) if categorical else pd.Series(False, index=data.index)
    events = data.y.eq(1) if task.kind in {"cox", "poisson"} else pd.Series(False, index=data.index)
    repeated = data.groupby("patient_id").size().ge(2).sum()
    return {"n_patients": data.patient_id.nunique(), "n_observations": len(data),
        "n_intervals": len(data) if task.kind in {"lagged", "poisson"} else 0,
        "n_events": int(events.sum()) if task.kind in {"cox", "poisson"} else np.nan,
        "n_exposed": data.loc[positive, "patient_id"].nunique() if categorical else np.nan,
        "n_unexposed": data.loc[negative, "patient_id"].nunique() if categorical else np.nan,
        "n_exposed_events": int((events & positive).sum()) if categorical else np.nan,
        "n_unexposed_events": int((events & negative).sum()) if categorical else np.nan,
        "n_unique_predictor_levels": numeric.nunique(), "n_repeated_patients": int(repeated)}


def _check_support(data, task, minimum_events, formula):
    counts = _support_counts(data, task)
    reasons = []
    if task.support_exclusion:
        reasons.append(task.support_exclusion)
    if counts["n_patients"] < MIN_PATIENTS_MODEL:
        reasons.append(f"fewer than {MIN_PATIENTS_MODEL} complete-case patients")
    if counts["n_unique_predictor_levels"] < MIN_PREDICTOR_VARIATION:
        reasons.append("insufficient predictor variation")
    if task.kind == "trajectory" and counts["n_repeated_patients"] < MIN_REPEATED_PATIENTS:
        reasons.append(f"fewer than {MIN_REPEATED_PATIENTS} repeated patients")
    if task.kind in {"lagged", "poisson"} and len(data) < MIN_INTERVALS:
        reasons.append(f"fewer than {MIN_INTERVALS} complete intervals")
    if pd.notna(counts["n_exposed"]):
        if counts["n_exposed"] < MIN_EXPOSED or counts["n_unexposed"] < MIN_UNEXPOSED:
            reasons.append("insufficient exposed/unexposed patients")
    parameters = 0
    if len(data):
        try:
            _, design = patsy.dmatrices(formula, data, return_type="dataframe")
            parameters = design.shape[1] - (1 if task.kind == "cox" else 0)
            if np.linalg.matrix_rank(design) < design.shape[1]:
                reasons.append("rank-deficient model design")
        except (ValueError, TypeError, patsy.PatsyError) as exc:
            reasons.append(f"design not estimable: {exc}")
    if task.kind in {"cox", "poisson"}:
        minimum = max(minimum_events, MIN_DOMAIN_EVENTS) if "domain" in task.outcome else minimum_events
        if counts["n_events"] < minimum:
            reasons.append(f"fewer than {minimum} events")
        if pd.notna(counts["n_exposed_events"]) and counts["n_exposed_events"] < task.minimum_exposed_events:
            reasons.append(f"fewer than {task.minimum_exposed_events} exposed events")
        if pd.notna(counts["n_unexposed_events"]) and counts["n_unexposed_events"] < MIN_EXPOSED_EVENTS:
            reasons.append(f"fewer than {MIN_EXPOSED_EVENTS} unexposed events")
        if counts["n_events"] / max(parameters, 1) < EVENTS_PER_PARAMETER:
            reasons.append(f"fewer than {EVENTS_PER_PARAMETER} events per parameter")
    return counts, parameters, reasons


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def prepare_model(task, n_source_patients, minimum_events=MIN_EVENTS_COX):
    """One auditable complete-case cohort drives support, attrition and fitting.

    Select the highest supported prespecified level using missingness, design and
    event support only. Numerical failures do not trigger covariate reselection.
    """
    d = task.data.copy()
    xcol = "pred__" + task.spec.name
    if xcol not in d:
        d[xcol] = np.nan
    scaling_cohort = d.drop_duplicates("patient_id")[xcol] if task.analysis_type == "baseline" else d[xcol]
    _, mean, sd = _scaled_values(scaling_cohort, task.spec)
    if task.spec.transform == "zscore":
        numeric = pd.to_numeric(d[xcol], errors="coerce").astype(float)
        d["x"] = (numeric-mean)/sd if pd.notna(sd) and sd > 0 else numeric*np.nan
    else:
        d["x"], _, _ = _scaled_values(d[xcol], task.spec)
    for name in ("age", "sex", "duration"):
        if name not in d:
            d[name] = d.get("pred__" + name, np.nan)
    if "sex" in d:
        d["sex"] = d.sex.astype("string").str.strip().replace("", pd.NA).astype(object)
    d["y"] = pd.to_numeric(d.get("y", pd.Series(np.nan, index=d.index)), errors="coerce")
    required = ["patient_id", "y", "x"]
    if task.kind == "trajectory":
        required += ["time"]
    elif task.kind == "lagged":
        required += [task.state_covariate, "interval_years"]
    elif task.kind == "cox":
        required += ["time_years"]
    elif task.kind == "poisson":
        required += ["interval_years", "start_time"]
        # Fixed bands on FROM time preserve the original canonical intervals.
        d["time_band"] = pd.cut(d.start_time, [-np.inf, 1, 3, np.inf],
                                labels=["<1y", "1-3y", ">=3y"], right=False).astype(object)
        required += ["time_band"]
    core = [] if task.omit_baseline_essdai or task.kind == "lagged" else ["baseline_essdai"]
    core += list(task.extra_covariates)
    desired = core + ["age", "sex", "duration"]
    for name in set(required + desired):
        if name not in d:
            d[name] = np.nan
    d = d.replace([np.inf, -np.inf], np.nan)
    # Nonpositive follow-up/offsets cannot enter a model; source rows stay intact.
    positive_time = "time_years" if task.kind == "cox" else "interval_years" if task.kind in {"lagged", "poisson"} else "time"
    d.loc[~pd.to_numeric(d[positive_time], errors="coerce").gt(0), positive_time] = np.nan
    n_outcome = d.dropna(subset=[c for c in required if c != "x"]).patient_id.nunique()
    n_predictor = d.loc[d.x.notna()].patient_id.nunique()
    levels = [core + extra for extra in (["age", "sex", "duration"], ["age", "sex"], ["age"], [])]
    evaluated, candidate_qc = [], []
    selected = None
    for level, candidate in zip(ADJUSTMENT_LEVELS, levels):
        subset = d.dropna(subset=list(dict.fromkeys(required + candidate))).copy()
        if task.kind == "trajectory":
            ids = subset.groupby("patient_id").time.nunique()
            subset = subset.loc[subset.patient_id.isin(ids.index[ids.ge(2)])].copy()
        unavailable = [c for c in candidate if not d[c].notna().any()]
        constants = [c for c in candidate if c not in unavailable and subset[c].nunique(dropna=True) <= 1]
        usable = [c for c in candidate if c not in constants]
        # Observed categories only. Never turn missing sex into a string/category.
        if "sex" in usable:
            subset["sex"] = subset.sex.astype(str)
        formula = _design_formula(task, usable, subset)
        counts, parameters, reasons = _check_support(subset, task, minimum_events, formula)
        if unavailable:
            reasons.append("unavailable adjustment: " + ",".join(unavailable))
        demographic_constants = [c for c in constants if c not in core]
        if demographic_constants:
            reasons.append("constant adjustment: " + ",".join(demographic_constants))
        for covariate in task.extra_covariates:
            if covariate in constants:
                reasons.append("constant required sensitivity adjustment: " + covariate)
            if covariate == "treatment_exposure":
                treated = subset.loc[subset[covariate].eq(1), "patient_id"].nunique()
                untreated = subset.loc[subset[covariate].eq(0), "patient_id"].nunique()
                if treated < MIN_EXPOSED or untreated < MIN_UNEXPOSED:
                    reasons.append("insufficient treated/untreated patients for sensitivity")
        unit_col = "pred_unit__" + task.spec.name
        units = sorted(map(str, subset[unit_col].dropna().unique())) if unit_col in subset else []
        if task.spec.family == "laboratory" and len(units) > 1:
            reasons.append("mixed laboratory units; no conversion defined in Step 14")
        supported = not reasons
        if supported and selected is None and (not task.fixed_adjustment_level or task.fixed_adjustment_level == level):
            selected = len(evaluated)
        evaluated.append((subset, usable, formula, counts, parameters, reasons, units))
        candidate_qc.append({"level": level, "candidate_covariates": candidate,
            "effective_covariates": usable, "unavailable": unavailable, "constant": constants,
            "n_missing_by_covariate": {c: int(d[c].isna().sum()) for c in candidate},
            "n_complete_cases": len(subset), **counts, "candidate_parameters": parameters,
            "formula": formula, "supported": supported,
            "support_reason": "; ".join(dict.fromkeys(reasons)) or "supported"})
    # Unsupported tasks retain the Minimal attempted design and its exact counts.
    chosen = selected if selected is not None else (
        ADJUSTMENT_LEVELS.index(task.fixed_adjustment_level) if task.fixed_adjustment_level else len(evaluated) - 1)
    full, usable, formula, counts, parameters, reasons, units = evaluated[chosen]
    adjustment_status = ADJUSTMENT_LEVELS[chosen]
    full_support_reason = candidate_qc[0]["support_reason"]
    full_complete_cases = candidate_qc[0]["n_complete_cases"]
    full_parameters = candidate_qc[0]["candidate_parameters"]
    missing = sorted(set(candidate_qc[0]["unavailable"] + candidate_qc[0]["constant"]))
    # pandas extension strings are converted for patsy/statsmodels compatibility.
    if "time_band" in full:
        full["time_band"] = full.time_band.astype(str)
    full["patient_id"] = full.patient_id.astype(str)
    full = full.reset_index(drop=True)
    metadata = {**counts, "n_source_cohort": n_source_patients,
        "n_with_outcome_support": n_outcome, "n_with_predictor_available": n_predictor,
        "n_complete_cases": len(full), "candidate_parameters": parameters,
        "n_full_complete_cases": full_complete_cases, "full_candidate_parameters": full_parameters,
        "full_model_support_reason": full_support_reason,
        "events_per_candidate_parameter": counts["n_events"]/max(parameters, 1),
        "supported_for_model": not reasons, "support_reason": "; ".join(dict.fromkeys(reasons)) or "supported",
        "adjustment_status": adjustment_status, "adjustment_covariates": ",".join(usable),
        "adjustment_status_legacy": "full" if adjustment_status == "full" else "prespecified_reduced",
        "adjustment_selection_rule": ADJUSTMENT_SELECTION_RULE,
        "candidate_adjustment_levels": ",".join(ADJUSTMENT_LEVELS),
        "selected_adjustment_level": adjustment_status if selected is not None else "none",
        "selection_reason": "highest supported estimable prespecified level" if selected is not None else "no candidate level supported",
        "adjustment_rule_version": ADJUSTMENT_RULE_VERSION,
        "candidate_adjustment_qc": json.dumps(_json_safe(candidate_qc), allow_nan=False),
        "unavailable_or_constant_adjustment": ",".join(missing), "formula": formula,
        "constant_state_covariates": ",".join(c for c in (task.state_covariate, "interval_years")
            if task.kind == "lagged" and c in full and full[c].nunique(dropna=True) <= 1),
        "state_covariate": task.state_covariate if task.kind == "lagged" else "baseline_essdai",
        "domain_weight": canonical_domain_weights().get(task.spec.name.removeprefix("domain_"), np.nan),
        "composition_source_columns": json.dumps([ESSDAI, task.spec.time_varying_column]) if task.spec.family == "essdai_domain" else "",
        "sensitivity_numerically_identical_state": bool(task.kind == "lagged" and task.state_covariate != "from_essdai" and len(full) and np.allclose(full[task.state_covariate], full.from_essdai)),
        "laboratory_units": ",".join(units) or "not_available",
        "standardization_mean": mean, "standardization_sd": sd,
        "standardization_cohort": "available as-of predictors in outcome-eligible source cohort, before covariate complete-case restriction",
        "structural_relationship": "ESSDAI total includes predictor domain" if task.spec.family == "essdai_domain" else "none"}
    sample_columns = [c for c in ("patient_id", "from_clinical_episode_id", "to_clinical_episode_id", "clinical_anchor_date", "time_years") if c in full]
    keys = full[sample_columns].astype(str).sort_values(sample_columns, kind="stable").values.tolist()
    metadata["analysis_sample_hash"] = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    metadata["matched_sample_hash"] = metadata["analysis_sample_hash"] if task.comparison_role and task.comparison_role != "primary_full_sample" else ""
    metadata["comparison_role"] = task.comparison_role
    metadata["fixed_adjustment_level"] = task.fixed_adjustment_level
    return full, metadata


def build_cox_design_diagnostics(design, data):
    """Aggregate diagnostics only: no keys, row values or clinical dates."""
    matrix = design.to_numpy(dtype=float)
    finite = np.isfinite(matrix).all()
    rank = int(np.linalg.matrix_rank(matrix)) if finite and len(matrix) else 0
    variances = design.var(ddof=1)
    standardized = (design - design.mean()) / design.std(ddof=1).replace(0, np.nan)
    condition = float(np.linalg.cond(matrix)) if finite and len(matrix) else np.nan
    standard_condition = float(np.linalg.cond(standardized)) if len(matrix) and np.isfinite(standardized).all().all() else np.nan
    summaries, contingency, separation = {}, {}, []
    for column in design:
        groups = {}
        for event in (0, 1):
            values = design.loc[data.y.eq(event), column]
            groups[str(event)] = {"n": len(values), "min": values.min(), "max": values.max(),
                "mean": values.mean(), "sd": values.std(ddof=1), "n_unique": values.nunique()}
        summaries[column] = groups
        if design[column].nunique() == 2:
            table = pd.crosstab(design[column], data.y).reindex(columns=[0, 1], fill_value=0)
            contingency[column] = table.to_dict()
            if (table == 0).any().any():
                separation.append(column)
    times = pd.to_numeric(data.time_years, errors="coerce")
    return {"design_columns": json.dumps(design.columns.tolist()), "design_rank": rank,
        "design_parameters": design.shape[1], "design_finite": bool(finite),
        "design_condition_number": condition, "standardized_design_condition_number": standard_condition,
        "design_variances": json.dumps(_json_safe(variances.to_dict()), allow_nan=False),
        "design_correlations": json.dumps(_json_safe(design.corr().to_dict()), allow_nan=False),
        "event_group_summaries": json.dumps(_json_safe(summaries), allow_nan=False),
        "binary_event_contingencies": json.dumps(_json_safe(contingency), allow_nan=False),
        "separation_pattern_columns": ",".join(separation),
        "separation_note": "zero event/censor cells flag possible separation; not proof of Cox time-order separation",
        "n_tied_event_times": int(times.loc[data.y.eq(1)].duplicated(keep=False).sum()),
        "n_nonpositive_times": int(times.le(0).sum()), "n_invalid_event_values": int((~data.y.isin([0, 1])).sum()),
        "n_time_nonfinite": int((~np.isfinite(times)).sum()),
        "n_sex_levels": data.sex.nunique(dropna=True) if "sex" in data else 0}
