"""Progression model families and sensitivity tasks."""

from __future__ import annotations

from dataclasses import replace
import json
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from src._internal.block_A import _13_disease_activity_progression as step13
from .contracts import (
    DOMAINS,
    ESSDAI,
    FDR_RULE_VERSION,
    HYPOTHESIS_RULE_VERSION,
    KEYS,
    LEAVE_SOURCE_SENSITIVITY,
    MIN_CROSS_EXPOSED_EVENTS,
    ModelTask,
    TIME,
)
from .datasets import build_worsening_sensitivity_risk_set
from .model_design import prepare_model
from .models import fit_timevarying_event_model


def apply_fdr_by_family(results):
    results = results.copy()
    results["q_value"] = np.nan
    qc = []
    for family, group in results.groupby("fdr_family", sort=True):
        valid = group.valid_for_inference.fillna(False) & group.p_value.between(0, 1)
        # New leave-source and matched comparisons are reported without BH.
        if "sensitivity" in group:
            valid &= ~group.sensitivity.isin([LEAVE_SOURCE_SENSITIVITY,
                "domain_primary_matched_sample", "domain_other_domains_matched_sample"])
        indices = group.index[valid]
        if len(indices):
            results.loc[indices, "q_value"] = multipletests(group.loc[indices, "p_value"], method="fdr_bh")[1]
        qc.append({"fdr_family": family, "n_planned": len(group), "n_valid_tests": len(indices),
                   "n_excluded": len(group)-len(indices), "method": "Benjamini-Hochberg",
                   "support_reason": "valid inference only; unsupported/failed models excluded"})
    results["q_value_family"] = results.q_value
    return results, pd.DataFrame(qc)


def apply_outcome_wide_fdr(results):
    """Independent BH across prespecified canonical primary contrasts only.

    Family q-values are untouched. Baseline/TV/cross-domain and HR/IRR/beta
    cannot pool. Duplicate representation policy precedes inference filtering.
    """
    out = results.copy()
    out["q_value_outcome_wide"] = np.nan
    out["outcome_wide_fdr_reason"] = "sensitivity_excluded"
    groups = ["analysis_type", "outcome", "effect_measure"]
    qc = []
    for key, group in out.groupby(groups, sort=True, dropna=False):
        primary = group.sensitivity.eq("none")
        canonical = group.primary_canonical.eq(True) & group.fdr_eligibility.eq(True)
        candidates = group.loc[primary & canonical].sort_values("predictor", kind="stable")
        duplicate = candidates.duplicated("hypothesis_group_id", keep="first")
        unique_indices = candidates.index[~duplicate]
        duplicate_indices = group.index[primary & ~canonical].union(candidates.index[duplicate])
        out.loc[duplicate_indices, "outcome_wide_fdr_reason"] = "duplicate_or_nonprimary_representation_excluded"
        out.loc[unique_indices, "outcome_wide_fdr_reason"] = "invalid_inference_or_nonfinite_p"
        valid = group.valid_for_inference.eq(True) & group.p_value.between(0, 1) & np.isfinite(group.p_value)
        indices = unique_indices.intersection(group.index[valid], sort=False)
        if len(indices):
            out.loc[indices, "q_value_outcome_wide"] = multipletests(group.loc[indices, "p_value"], method="fdr_bh")[1]
            out.loc[indices, "outcome_wide_fdr_reason"] = "included_canonical_primary"
        qc.append({"analysis_type": key[0], "outcome": key[1], "effect_measure": key[2],
            "n_planned": int(primary.sum()), "n_valid_primary": int((primary & valid).sum()),
            "n_duplicate_excluded": len(duplicate_indices), "n_tests_bh": len(indices),
            "method": "Benjamini-Hochberg", "scope": "analysis_type x outcome x effect_measure; canonical primary only",
            "included_predictor_ids": json.dumps(group.loc[indices, "predictor"].tolist()),
            "rule_version": FDR_RULE_VERSION, "hypothesis_rule_version": HYPOTHESIS_RULE_VERSION})
    return out, pd.DataFrame(qc)


def build_cross_domain_support(tasks, n_source, minimum_events):
    rows = []
    for task in tasks:
        if task.analysis_type == "cross_domain":
            _, metadata = prepare_model(task, n_source, minimum_events)
            rows.append({**metadata, "predictor": task.spec.name,
                "target_domain": task.outcome.removeprefix("new_domain_"), "analysis_type": "cross_domain",
                "model_status": "supported" if metadata["supported_for_model"] else "descriptive_only"})
    return pd.DataFrame(rows)


def fit_cross_domain_models(task, data, row, attempts):
    return fit_timevarying_event_model(task, data, row, attempts)


def build_analysis_tasks(df, baseline, intervals, domain_risks, registry):
    # Audit attrs stay on the saved interval product. Avoid deep-copying a large
    # aggregate audit into every candidate cohort and estimator design.
    intervals = intervals.copy(deep=False)
    intervals.attrs = {}
    tasks = []
    cols = ["patient_id", "baseline_essdai"] + ["pred__" + s.name for s in registry]
    cols += ["pred_unit__" + s.name for s in registry if s.family == "laboratory"]
    long = df[["patient_id", "clinical_anchor_date", TIME, ESSDAI]].merge(
        baseline[cols], on="patient_id", validate="many_to_one")
    # Baseline predictor -> strictly subsequent ESSDAI assessments.
    long = long.loc[long[TIME].gt(0)].rename(columns={TIME: "time", ESSDAI: "y"})
    tte = {}
    for origin, outcome in (("low", "essdai_ge5"), ("moderate", "high_activity")):
        risk = step13.build_tte_risk_set(df, origin).drop(columns="baseline_essdai").rename(columns={"event": "y"})
        tte[outcome] = risk.merge(baseline, on="patient_id", validate="one_to_one")
    legacy = build_worsening_sensitivity_risk_set(df, baseline).rename(columns={"event": "y"})
    for spec in registry:
        if spec.primary_role == "adjustment":
            continue
        lab = spec.primary_role == "sensitivity"
        sens = "continuous_laboratory" if lab else "none"
        tasks.append(ModelTask(spec, long, "baseline", "essdai_slope", "trajectory", sens))
        for outcome, frame in tte.items():
            tasks.append(ModelTask(spec, frame, "baseline", outcome, "cox", sens))
        for domain in ["any_new_domain", *DOMAINS]:
            risk = domain_risks.loc[domain_risks.target_domain.eq(domain)].rename(columns={"event": "y"})
            tasks.append(ModelTask(spec, risk, "baseline", "new_domain_" + domain, "cox", sens,
                support_exclusion="predictor equals target domain" if spec.name == "domain_" + domain else ""))
        subsequent = intervals.rename(columns={"to_essdai": "y"})
        unavailable = "time-varying column unavailable" if not spec.time_varying_column else ""
        tasks.append(ModelTask(spec, subsequent, "timevarying", "subsequent_essdai", "lagged", sens,
                               support_exclusion=unavailable))
        risk = intervals.loc[intervals.at_risk_first_ge5.eq(True)].assign(
            y=lambda d: d.event_first_ge5)
        tasks.append(ModelTask(spec, risk, "timevarying", "essdai_ge5", "poisson", sens,
                               support_exclusion=unavailable))
        for domain in ["any_new_domain", *DOMAINS]:
            risk_col = "at_risk_any_new_domain" if domain == "any_new_domain" else "at_risk_new_" + domain
            event_col = "event_any_new_domain" if domain == "any_new_domain" else "event_new_domain_" + domain
            frame = intervals.loc[intervals[risk_col].eq(True)].assign(y=lambda d: d[event_col])
            tasks.append(ModelTask(spec, frame, "timevarying", "new_domain_" + domain, "poisson", sens,
                support_exclusion="predictor equals target domain" if spec.name == "domain_" + domain else unavailable))
        tasks.append(ModelTask(spec, legacy, "baseline", "essdai_legacy_plus5", "cox", "total_plus5"))
        spans = long.groupby("patient_id").time.agg(lambda s: s.max()-s.min())
        spaced = long.loc[long.patient_id.isin(spans.index[spans.ge(.5)])]
        tasks.append(ModelTask(spec, spaced, "baseline", "essdai_slope", "trajectory", "minimum_followup_0.5y"))
        if spec.family == "essdai_domain":
            binary = replace(spec, transform="binary_active")
            for candidate, sensitivity, omit in ((binary, "domain_binary", False),
                                                  (spec, "without_baseline_total", True)):
                tasks.extend([ModelTask(candidate, long, "baseline", "essdai_slope", "trajectory", sensitivity, omit),
                    ModelTask(candidate, tte["essdai_ge5"], "baseline", "essdai_ge5", "cox", sensitivity, omit)])
            tasks.append(ModelTask(binary, subsequent, "timevarying", "subsequent_essdai", "lagged", "domain_binary"))
            domain = spec.name.removeprefix("domain_")
            tasks.append(ModelTask(spec, subsequent, "timevarying", "subsequent_essdai", "lagged",
                "domain_from_other_domains_adjusted", state_covariate="from_essdai_other_domains_" + domain))
            state, future = "from_essdai_other_domains_" + domain, "to_essdai_other_domains_" + domain
            eligible = intervals.loc[intervals[state].notna() & intervals[future].notna()].assign(y=lambda d: d[future])
            leave = ModelTask(spec, eligible, "timevarying", "subsequent_essdai", "lagged",
                LEAVE_SOURCE_SENSITIVITY, state_covariate=state,
                comparison_role="leave_source_domain_outcome_matched_sample")
            # Select once before fitting and freeze the complete cases and level
            # for all three comparisons. Total = other-state + weighted x makes
            # the two state designs equivalent in rank, but not in estimand.
            matched, selected = prepare_model(leave, len(baseline))
            level = selected["adjustment_status"]
            tasks.extend([
                replace(leave, data=matched, fixed_adjustment_level=level),
                ModelTask(spec, matched.assign(y=matched.to_essdai), "timevarying", "subsequent_essdai", "lagged",
                    "domain_primary_matched_sample", fixed_adjustment_level=level, comparison_role="primary_matched_sample"),
                ModelTask(spec, matched.assign(y=matched.to_essdai), "timevarying", "subsequent_essdai", "lagged",
                    "domain_other_domains_matched_sample", state_covariate=state, fixed_adjustment_level=level,
                    comparison_role="other_domains_matched_sample")])
        if spec.family == "laboratory" and spec.time_varying_column:
            stem = spec.time_varying_column.removesuffix("__value")
            days_col = stem + "__days_from_anchor"
            if days_col in df:
                anchor_days = df.set_index(KEYS)[days_col]
                days = [anchor_days.loc[(r.patient_id, r.from_clinical_episode_id)] for r in intervals.itertuples()]
                # Upstream episode-selected anchor-day evidence; no new universal recency window.
                proximal = subsequent.loc[pd.to_numeric(pd.Series(days, index=intervals.index), errors="coerce").eq(0)]
                tasks.append(ModelTask(spec, proximal, "timevarying", "subsequent_essdai", "lagged", "lab_anchor_day"))
    domain_specs = [s for s in registry if s.family == "essdai_domain"]
    for spec in domain_specs:
        for domain in DOMAINS:
            if spec.name == "domain_" + domain:
                continue
            frame = intervals.loc[intervals["at_risk_new_" + domain].eq(True)].assign(
                y=lambda d: d["event_new_domain_" + domain])
            tasks.append(ModelTask(replace(spec, transform="binary_active"), frame, "cross_domain",
                "new_domain_" + domain, "poisson", minimum_exposed_events=MIN_CROSS_EXPOSED_EVENTS))
    return tasks


def treatment_adjustment_decision(sources, variable_registry=None):
    """Use only a registered binary systemic exposure with dated as-of evidence.

    Names alone, raw drugs, and retrospective ever-exposure are insufficient.
    A future or unknown measurement remains missing, never untreated.
    """
    rows, valid_sources = [], {}
    registry = variable_registry if variable_registry is not None else pd.DataFrame()
    for source_name, frame in sources.items():
        candidates = [c for c in frame if any(word in c.lower() for word in ("treat", "therap", "medication", "drug_exposure"))]
        usable = []
        for column in candidates:
            if not {"public_variable", "canonical_concept", "temporal_scope", "producer_script"}.issubset(registry):
                continue
            evidence = registry.loc[registry.public_variable.eq(column) &
                registry.canonical_concept.eq("systemic_treatment_exposure") &
                registry.temporal_scope.isin(["as_of_episode", "baseline"]) & registry.producer_script.fillna("").ne("")]
            if len(evidence) != 1 or "ever" in column.lower():
                continue
            scope = evidence.temporal_scope.iloc[0]
            if scope == "baseline" and source_name != "baseline":
                continue
            date_column = column + "__measurement_date"
            if date_column not in frame:
                continue
            values = pd.to_numeric(frame[column], errors="coerce")
            if not values.dropna().isin([0, 1]).all() or (frame[column].notna() & values.isna()).any():
                continue
            dates = pd.to_datetime(frame[date_column], errors="coerce")
            known = dates.notna() & dates.le(frame.clinical_anchor_date) & values.notna()
            values = values.where(known).astype(float)
            if values.notna().any():
                usable.append((column, values, scope))
        accepted = len(usable) == 1
        if accepted:
            column, values, scope = usable[0]
            valid_sources[source_name] = values
        rows.append({"decision": "sensitivity_only" if accepted else "not_implemented",
            "source_checked": source_name, "candidate_columns": json.dumps(candidates),
            "temporal_scope": scope if accepted else "no_verified_baseline_or_asof_episode_exposure",
            "coverage": float(values.notna().mean()) if accepted and len(frame) else 0.,
            "n_available": int(values.notna().sum()) if accepted else 0,
            "selected_column": column if accepted else "",
            "reason": "registered binary systemic exposure known at or before canonical episode" if accepted else
                "no unique canonical temporally valid systemic treatment exposure; names/ever-exposure are insufficient",
            "primary_analysis_action": "unchanged",
            "sensitivity_action": "treatment_adjusted_sensitivity_subject_to_existing_support_gates" if accepted else "not_implemented; no ad hoc derivation",
            "protocol_consistency": 'allowed under "as appropriate"; observational limitation documented'})
    decision = pd.DataFrame(rows)
    metadata = {"status": "sensitivity_only" if valid_sources else "not_implemented",
        "reason": "registered as-of exposure available" if valid_sources else "no canonical temporally valid treatment exposure available to Step 14",
        "source_checked": list(sources), "candidate_columns": {r["source_checked"]: json.loads(r["candidate_columns"]) for r in rows},
        "temporal_validity": "measurement dated at/before canonical episode required; future/unknown excluded",
        "decision_rule": "registered binary systemic exposure, verified producer and temporal_scope; no raw derivation; existing model support gates",
        "producer_contracts_checked": ["10_build_integrated_longitudinal_dataset.py", "11_integrated_baseline_characterization.py"],
        "primary_analysis_action": "unchanged", "causal_interpretation": False}
    return decision, metadata, valid_sources


def add_treatment_sensitivities(tasks, df, baseline, exposures):
    if not exposures:
        return tasks
    baseline_values = exposures.get("baseline")
    if "integrated" in exposures:
        known = df[KEYS].assign(treatment_exposure=exposures["integrated"]).set_index(KEYS).treatment_exposure
        baseline_map = baseline[KEYS].merge(known.reset_index(), on=KEYS, how="left", validate="one_to_one")
        baseline_map = baseline_map.set_index("patient_id").treatment_exposure
    elif baseline_values is not None:
        baseline_map = baseline.assign(treatment_exposure=baseline_values).set_index("patient_id").treatment_exposure
    else:
        baseline_map = None
    extras = []
    for task in tasks:
        if task.sensitivity != "none" or not task.spec.primary_canonical or task.analysis_type == "cross_domain":
            continue
        frame = task.data.copy()
        if task.analysis_type == "baseline" and baseline_map is not None:
            frame["treatment_exposure"] = frame.patient_id.map(baseline_map)
        elif task.analysis_type == "timevarying" and "integrated" in exposures:
            keys = pd.MultiIndex.from_frame(frame[["patient_id", "from_clinical_episode_id"]].rename(columns={"from_clinical_episode_id": "clinical_episode_id"}))
            frame["treatment_exposure"] = known.reindex(keys).to_numpy()
        else:
            continue
        extras.append(replace(task, data=frame, sensitivity="treatment_adjusted", extra_covariates=("treatment_exposure",)))
    return tasks + extras
