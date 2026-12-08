"""Quality checks and diagnostic summaries."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from .composition import derive_domain_composition_side
from .contracts import ADJUSTMENT_RULE_VERSION, COMPOSITION_TOLERANCE, DOMAINS, ESSDAI, KEYS
from .predictors import domain_values, predictor_values


def run_temporal_leakage_qc(df, baseline, intervals, risk_sets, registry, hard_fail=True):
    """Audit copied predictor values against their exact source episodes."""
    violations = []
    def record(check, mask, frame, detail=""):
        for index in frame.index[pd.Series(mask, index=frame.index).fillna(True)]:
            row = frame.loc[index]
            violations.append({"check": check, "status": "violation", "patient_id": row.get("patient_id"),
                "from_clinical_episode_id": row.get("from_clinical_episode_id"),
                "to_clinical_episode_id": row.get("to_clinical_episode_id"), "detail": detail})
    record("strict_interval_order", ~intervals.from_date.lt(intervals.to_date), intervals)
    record("duplicate_intervals", intervals.duplicated(["patient_id", "from_clinical_episode_id", "to_clinical_episode_id"]), intervals)
    record("negative_followup", intervals.start_time.lt(0) | intervals.stop_time.le(intervals.start_time), intervals)
    indexed = df.assign(clinical_episode_id=df.clinical_episode_id.astype("string")).set_index(KEYS)
    episode_composition = pd.DataFrame({"from_essdai": df[ESSDAI]}, index=df.index)
    for domain in DOMAINS:
        episode_composition["from_domain_" + domain] = domain_values(df, domain)
    episode_composition, _ = derive_domain_composition_side(episode_composition, "from", registry)
    episode_composition.index = pd.MultiIndex.from_frame(df[KEYS].astype("string"))
    def same_value(expected, actual):
        return (pd.isna(expected) and pd.isna(actual)) or (
            pd.notna(expected) and pd.notna(actual) and bool(np.isclose(expected, actual, atol=COMPOSITION_TOLERANCE, rtol=0)))
    for i, row in intervals.iterrows():
        key = (row.patient_id, row.from_clinical_episode_id)
        source = indexed.loc[[key]].reset_index()
        fr = indexed.loc[key]
        record("from_episode_date", [fr.clinical_anchor_date != row.from_date], intervals.loc[[i]])
        for side in ("from", "to"):
            side_key = (row.patient_id, row[side + "_clinical_episode_id"])
            episode = indexed.loc[side_key]
            record(side + "_episode_date", [episode.clinical_anchor_date != row[side + "_date"]], intervals.loc[[i]])
            record(side + "_episode_essdai", [not same_value(episode[ESSDAI], row[side + "_essdai"])], intervals.loc[[i]])
            composition = episode_composition.loc[side_key]
            for domain in DOMAINS:
                for component in ("domain_", "essdai_other_domains_"):
                    column = side + "_" + component + domain
                    record(side + "_composition_source_episode", [not same_value(composition["from_" + component + domain], row[column])], intervals.loc[[i]], domain + ":" + component)
        ordered = df.loc[df.patient_id.eq(row.patient_id)].sort_values(
            ["clinical_anchor_date", "clinical_visit_number", "clinical_episode_id"], kind="stable")
        ids = ordered.clinical_episode_id.astype(str).tolist()
        expected = ids[ids.index(row.from_clinical_episode_id) + 1]
        record("adjacent_canonical_episodes", [expected != row.to_clinical_episode_id], intervals.loc[[i]])
        for spec in registry:
            if not spec.time_varying_column:
                continue
            expected_value = predictor_values(source, spec, False).iloc[0]
            actual = row.get("pred__" + spec.name, np.nan)
            equal = (pd.isna(expected_value) and pd.isna(actual)) or (
                pd.notna(expected_value) and pd.notna(actual) and expected_value == actual)
            record("predictor_from_episode", [not equal], intervals.loc[[i]], spec.name)
            col = spec.time_varying_column
            date_col = col.removesuffix("__value") + "__measurement_date"
            if pd.notna(actual) and date_col in source:
                date = pd.to_datetime(source[date_col].iloc[0], errors="coerce")
                record("no_future_measurement", [pd.isna(date) or date > row.from_date], intervals.loc[[i]], spec.name)
        for domain in DOMAINS:
            risk = bool(row["at_risk_new_" + domain])
            record("inactive_target_at_start", [risk and row["from_domain_" + domain] != 0], intervals.loc[[i]], domain)
    for spec in registry:
        expected = predictor_values(baseline, spec, True)
        actual = baseline["pred__" + spec.name]
        record("official_baseline_predictor", ~(expected.eq(actual) | (expected.isna() & actual.isna())), baseline, spec.name)
    record("riskset_inactive_at_entry", risk_sets.baseline_target_domain_score.ne(0), risk_sets)
    record("positive_risk_followup", risk_sets.time_years.le(0), risk_sets)
    official = baseline.set_index("patient_id")
    for i, row in risk_sets.iterrows():
        entry = official.loc[[row.patient_id]].reset_index()
        domain = row.target_domain
        eligible = [d for d in DOMAINS if domain_values(entry, d).iloc[0] == 0]
        record("riskset_official_inactive_entry", [domain not in eligible if domain != "any_new_domain" else not eligible], risk_sets.loc[[i]], domain)
        endpoint = df.loc[df.patient_id.eq(row.patient_id) & df.clinical_anchor_date.eq(row.risk_end_date)]
        scores = {d: domain_values(endpoint, d) for d in (eligible if domain == "any_new_domain" else [domain])}
        positive = any(s.gt(0).any() for s in scores.values())
        known = bool(scores) and all(s.notna().any() for s in scores.values())
        record("riskset_evaluable_endpoint", [not positive if row.event else not known or positive], risk_sets.loc[[i]], domain)
    out = pd.DataFrame(violations, columns=["check", "status", "patient_id", "from_clinical_episode_id", "to_clinical_episode_id", "detail"])
    if len(out) and hard_fail:
        raise ValueError(f"Structural temporal leakage: {len(out)} violations; {out.to_dict('records')}")
    if out.empty:
        out = pd.DataFrame([{"check": c, "status": "pass", "detail": "0 violations"} for c in (
            "strict_interval_order", "duplicate_intervals", "negative_followup", "adjacent_canonical_episodes",
            "predictor_from_episode", "no_future_measurement", "official_baseline_predictor",
            "inactive_target_at_start", "riskset_inactive_at_entry", "positive_risk_followup",
            "riskset_official_inactive_entry", "riskset_evaluable_endpoint")])
        out = pd.concat([out, pd.DataFrame([{"check": side + "_" + check, "status": "pass", "detail": "0 violations"}
            for side in ("from", "to") for check in ("episode_essdai", "composition_source_episode", "episode_date")])], ignore_index=True)
    return out


def build_adjustment_selection_qc(results):
    rows = []
    identifiers = ["analysis_type", "predictor", "outcome", "sensitivity", "transform"]
    for _, row in results.iterrows():
        for candidate in json.loads(row.candidate_adjustment_qc):
            rows.append({**row[identifiers].to_dict(), **candidate,
                "selected": candidate["level"] == row.selected_adjustment_level,
                "rule_version": ADJUSTMENT_RULE_VERSION})
    return pd.DataFrame(rows)


def build_domain_sensitivity_comparison(results):
    relevant = results.loc[results.predictor_family.eq("essdai_domain") &
                           results.analysis_type.eq("timevarying") & results.outcome.eq("subsequent_essdai")].copy()
    full = relevant.loc[relevant.sensitivity.eq("none")].assign(comparison_role="primary_full_sample")
    matched = relevant.loc[relevant.comparison_role.isin(["primary_matched_sample", "other_domains_matched_sample",
                                                        "leave_source_domain_outcome_matched_sample"])]
    out = pd.concat([full, matched], ignore_index=True)
    for domain, group in matched.groupby("predictor"):
        if group.matched_sample_hash.nunique() != 1 or group.n_complete_cases.nunique() != 1 or group.n_patients.nunique() != 1:
            raise ValueError(f"Domain comparison samples disagree: {domain}")
    return out


def build_attrition_tables(results):
    cols = ["analysis_type", "predictor", "outcome", "sensitivity", "transform",
            "n_source_cohort", "n_with_outcome_support", "n_with_predictor_available",
            "n_complete_cases", "n_patients", "n_observations", "n_intervals", "n_events",
            "adjustment_covariates", "model_status", "support_reason",
            "adjustment_status", "selected_adjustment_level", "selection_reason",
            "adjustment_selection_rule", "candidate_adjustment_qc", "formula"]
    return (results.loc[results.analysis_type.eq("baseline"), cols],
            results.loc[~results.analysis_type.eq("baseline"), cols])


def build_model_qc(results, attempts):
    history = pd.DataFrame(attempts)
    skipped = results.loc[results.model_attempted.eq("none")].assign(selected=False)
    out = pd.concat([history, skipped], ignore_index=True)
    valid = out.valid_for_inference.eq(True) & out.selected.eq(True)
    out["claim_status"] = np.select([
        out.model_attempted.eq("none"), ~valid,
        ~out.primary_canonical.eq(True), ~out.sensitivity.eq("none")],
        ["unsupported", "failed", "alternative_representation", "sensitivity"], default="primary")
    out["inference_tier"] = out.claim_status
    return out


def predictor_redundancy_qc(baseline, registry, min_pair_n=20):
    if min_pair_n < 20:
        raise ValueError("redundancy QC requires min_pair_n >= 20")
    rows = []
    candidates = [s for s in registry if s.primary_role != "adjustment"]
    for pos, a in enumerate(candidates):
        for b in candidates[pos+1:]:
            d = baseline[["pred__"+a.name, "pred__"+b.name]].apply(pd.to_numeric, errors="coerce").dropna()
            binary = a.variable_type == b.variable_type == "binary"
            variation = d.nunique().gt(1).all()
            enough = len(d) >= min_pair_n and variation
            coefficient = d.corr(method="pearson" if binary else "spearman").iloc[0, 1] if len(d) >= 3 and variation else np.nan
            glandular = {a.name, b.name} == {"domain_glandular", "glandular_salivary_gland_swelling_active"}
            active_a = d.iloc[:, 0].gt(0) if a.variable_type == "ordinal" else d.iloc[:, 0]
            active_b = d.iloc[:, 1].gt(0) if b.variable_type == "ordinal" else d.iloc[:, 1]
            contingency = pd.crosstab(active_a, active_b).to_json() if binary or glandular else ""
            rows.append({"predictor_a": a.name, "predictor_b": b.name,
                "method": "phi" if binary else "Spearman", "n_complete_pairs": len(d),
                "correlation": coefficient, "redundancy_flag": bool(enough and pd.notna(coefficient) and abs(coefficient) >= .9),
                "min_pair_n": min_pair_n, "construct_duplicate_prespecified": glandular,
                "concordance": float(active_a.eq(active_b).mean()) if (binary or glandular) and len(d) else np.nan,
                "contingency": contingency, "status": "evaluable" if enough else "not_evaluable",
                "canonical_predictor": "domain_glandular" if glandular else "",
                "policy": "QC only; correlation never changes prespecified canonical hypotheses",
                "support_reason": "insufficient_pair_support" if len(d) < min_pair_n else
                    "insufficient_pair_variation" if not variation else "supported"})
    return pd.DataFrame(rows)
