"""Laboratory catalog, review audits and Graph candidates."""

from __future__ import annotations

import json
import pandas as pd
from src.studies.graph._feature_catalog import (
    build_catalog,
    CONTRACT_VERSION as FEATURE_CONTRACT_VERSION,
)
from .inputs import lab_stem, load_registry
from .representations import extract_lab_representations, _safe_code, _valid_mask


GRAPH_COLUMNS = [
    "lab", "primary_result_source", "recommended_use", "graph_candidate_status",
    "graph_encoding_hint", "value_column", "text_column", "reference_status_column",
    "pct_baseline_any_result", "n_baseline_patients", "n_patients_with_ge2_results",
    "n_units", "units_unique", "review_reason",
]


def exploratory_lab_catalog(frame, context, profile, registry, coverage=.70, source_hash=""):
    """Parallel baseline route; never changes legacy recommended_use labels."""
    _, joined, _ = extract_lab_representations(frame, context)
    baseline = joined.loc[joined.is_clinical_baseline.fillna(False).astype(bool)].reset_index(drop=True)
    specs = []
    for row in profile.to_dict("records"):
        rule = registry["assays"].get(row["lab"], {})
        for field in ("value_column", "text_column"):
            if row.get(field):
                specs.append({"source_column": row[field], "clinical_approval_status": row["clinically_approved"],
                              "n_units": row["n_units"], "unit_assessment_status": row["unit_assessment_status"],
                              "conflict_assessment_status": row["conflict_assessment_status"],
                              "ordinal_values_json": json.dumps({str(v).lower(): i for i, v in enumerate(rule.get("ordinal_categories", []))})})
    manifest, _, _, _ = build_catalog(baseline, pd.DataFrame(specs), coverage, source_hash=source_hash)
    audit = manifest.loc[manifest.lab.ne("")].copy()
    indexed = profile.set_index("lab")
    for field in GRAPH_COLUMNS:
        if field not in audit:
            audit[field] = audit.lab.map(indexed[field]) if field in indexed else ""
    audit["longitudinal_graph_candidate_status"] = audit.lab.map(indexed.graph_candidate_status)
    audit["graph_use_mode"] = "exploratory"
    audit["feature_contract_version"] = FEATURE_CONTRACT_VERSION
    for field in ("n_units", "unit_assessment_status", "conflict_assessment_status"):
        audit[field] = audit.lab.map(indexed.get(field, pd.Series(dtype=object)))
    audit["ordinal_values_json"] = audit.lab.map(lambda lab: json.dumps({str(v).lower(): i for i, v in enumerate(registry["assays"].get(lab, {}).get("ordinal_categories", []))}))
    audit["primary_result_source"] = audit.source_column.map(lambda c: "value_column" if c.endswith("__value") else "text_column")
    for field, default in (("exploratory_graph_eligible", False), ("exploratory_graph_representation", ""),
                           ("exploratory_graph_reason", ""), ("baseline_numeric_coverage", 0.),
                           ("baseline_categorical_coverage", 0.)):
        profile[field] = default
    # Recompute representation-specific coverage independently of legacy longitudinal support.
    for i, row in profile.iterrows():
        part = audit.loc[audit.lab.eq(row.lab)]
        eligible = part.loc[part.included]
        profile.loc[i, "exploratory_graph_eligible"] = not eligible.empty
        profile.loc[i, "exploratory_graph_representation"] = " | ".join(eligible.encoding)
        profile.loc[i, "exploratory_graph_reason"] = "eligible" if len(eligible) else ";".join(sorted(set(part.exclusion_reason)))
        for name, suffix in (("numeric", "__value"), ("categorical", "__text")):
            profile.loc[i, "baseline_" + name + "_coverage"] = part.loc[part.source_column.str.endswith(suffix), "pct_nonmissing_baseline"].max() if part.source_column.str.endswith(suffix).any() else 0.
    profile["clinical_approval_status"] = profile.get("clinically_approved", pd.Series(dtype=str))
    profile["longitudinal_eligibility"] = profile.get("model_ready", pd.Series(dtype=bool))
    profile["baseline_graph_eligibility"] = profile.exploratory_graph_eligible
    return audit


def expected_lab_audit(profile: pd.DataFrame, *, registry: dict | None = None) -> pd.DataFrame:
    registry = registry if registry is not None else load_registry()
    stems = set(profile.lab)
    rows = []
    for concept, entry in registry["concepts"].items():
        preferred = entry["preferred_lab_stem"]
        aliases = [s for s in entry.get("approved_exact_aliases", []) if s in stems]
        related = [s for s in entry.get("related_not_equivalent", []) if s in stems]
        selected_stem = preferred if preferred in stems else aliases[0] if len(aliases) == 1 else ""
        selected = profile.loc[profile.lab.eq(selected_stem)].iloc[0] if selected_stem else {}
        distinct = related or (len(aliases) > 1 and preferred not in stems)
        status = "multiple_distinct_assays_review" if distinct else "found" if selected_stem else "not_found"
        rows.append({"expected_lab": concept, "matched_lab_stem": selected_stem,
                     "match_status": status, "preferred_lab_stem": preferred,
                     "preferred_match_status": "exact" if preferred in stems else "approved_exact_alias" if selected_stem else "not_found",
                     "related_lab_stems": " | ".join(related), "related_assays": " | ".join(related),
                     "related_match_status": "multiple_distinct_assays_review" if related else "none_present",
                     "concept_family": entry["concept_family"], "clinical_equivalence_status": entry["clinical_equivalence_status"],
                     "selected_source_column": selected.get("source_column", ""),
                     "requires_clinical_review": bool(related) or selected.get("clinically_approved", "pending") != "approved",
                     "note": entry.get("note", ""),
                     **{column: selected.get(column, "") for column in (
                         "value_column", "text_column", "reference_status_column", "primary_result_source",
                         "recommended_use", "n_any_result", "n_patients_any_result", "review_reason")}})
    return pd.DataFrame(rows)


def graph_candidates(profile: pd.DataFrame) -> pd.DataFrame:
    if profile.empty:
        return pd.DataFrame(columns=GRAPH_COLUMNS)
    return profile.loc[profile.graph_candidate_status.isin(
        {"include_numeric", "include_categorical", "review_before_graph"}), GRAPH_COLUMNS + [
            "source_column", "profile_contract_version", "clinical_review_required", "clinically_approved",
            "unit_assessment_status", "eligibility_reason"]].copy()


SEROLOGY_COLUMNS = ["column", "kind", "clinical_concept", "temporal_semantics", "grain",
                    "n_nonmissing_episodes", "n_patients", "n_baseline_patients", "source_status",
                    "usable_for_descriptive", "potential_baseline_predictor", "potential_time_varying_predictor",
                    "leakage_risk", "clinical_review_required"]


def serology_profile(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    baseline = frame.is_clinical_baseline.fillna(False).astype(bool)
    for column in sorted(c for c in frame if c.startswith("sero__")):
        tail = column[len("sero__"):]
        if tail.startswith("baseline_"):
            kind, temporal, grain = "baseline_summary", "baseline_definition_requires_upstream_review", "patient_summary_repeated_on_episodes"
        elif tail.endswith("__ever_positive_through_episode"):
            kind, temporal, grain = "cumulative_asof", "cumulative_history_not_current_result_asof_requires_audit", "patient_episode_derived_state"
        elif tail.endswith("__patient_consensus_value"):
            kind, temporal, grain = "patient_level_consensus", "may_use_future_observations_not_temporal_predictor", "patient_summary_repeated_on_episodes"
        elif tail.endswith("__asof_value"):
            kind, temporal, grain = "genetic_asof", "knowledge_date_requires_validation_not_dynamic_measurement", "patient_episode_known_genotype"
        else:
            kind, temporal, grain = "unknown_derived", "unverified", "unknown"
        mask = _valid_mask(frame[column], frame.index)
        rows.append({"column": column, "kind": kind, "clinical_concept": tail.removeprefix("baseline_").split("__")[0],
                     "temporal_semantics": temporal, "grain": grain,
                     "n_nonmissing_episodes": int(mask.sum()), "n_patients": int(frame.loc[mask, "patient_id"].nunique()),
                     "n_baseline_patients": int(frame.loc[mask & baseline, "patient_id"].nunique()),
                     "source_status": "derived_from_step10_not_episode_lab_measurement", "usable_for_descriptive": True,
                     "potential_baseline_predictor": False, "potential_time_varying_predictor": False,
                     "leakage_risk": "high_future_information" if kind == "patient_level_consensus" else "temporal_construction_unverified",
                     "clinical_review_required": True})
    return pd.DataFrame(rows, columns=SEROLOGY_COLUMNS)


def text_code_audit(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in sorted(c for c in frame if lab_stem(c) and c.endswith("__text")):
        codes = frame.loc[_valid_mask(frame[column], frame.index), column].map(_safe_code).value_counts()
        for code, count in sorted(codes.items()):
            rows.append({"lab": lab_stem(column), "source_column": column,
                         "original_code_or_redacted_type": code, "n_episodes": int(count)})
    return pd.DataFrame(rows, columns=["lab", "source_column", "original_code_or_redacted_type", "n_episodes"])


def downstream_impact(profile: pd.DataFrame, previous: pd.DataFrame | None) -> pd.DataFrame:
    """Compare genuine per-lab snapshots only; never invent historical rows."""
    if previous is not None and ("lab" not in previous or previous.lab.duplicated().any()):
        raise ValueError("Previous profile requires unique lab stems")
    old = previous.set_index("lab").to_dict("index") if previous is not None else {}
    new = profile.set_index("lab").to_dict("index")
    rows = []
    for lab in sorted(set(old) | set(new)):
        before, after = old.get(lab, {}), new.get(lab, {})
        eligibility = lambda r: r.get("recommended_use") in {"numeric_longitudinal", "categorical_longitudinal"}
        graph_eligible = lambda r: r.get("graph_candidate_status") in {"include_numeric", "include_categorical"}
        def impact(predicate):
            if previous is None:
                return "not_comparable_previous_snapshot_missing"
            return "enters" if predicate(after) and not predicate(before) else "exits" if predicate(before) and not predicate(after) else "retained" if predicate(after) else "remains_ineligible"
        rows.append({"lab": lab, "old_status": before.get("recommended_use", "not_provided" if previous is None else "not_in_snapshot"),
                     "new_status": after.get("recommended_use", "not_in_current_schema"),
                     "old_source_column": before.get("source_column", ""), "new_source_column": after.get("source_column", ""),
                     "old_eligible": eligibility(before) if previous is not None else "unknown",
                     "new_eligible": eligibility(after), "reason": after.get("eligibility_reason", "removed_from_schema"),
                     "impact_pharma01": impact(eligibility), "impact_graph01": impact(graph_eligible),
                     "requires_manual_approval": impact(eligibility) in {"enters", "exits"} or impact(graph_eligible) in {"enters", "exits"} or previous is None,
                     **{k: after.get(k, 0) for k in ("n_numeric_episodes", "n_numeric_patients", "n_numeric_baseline_patients",
                                                    "n_numeric_patients_ge2_dates", "n_categorical_interpretable_episodes", "n_categorical_patients_ge2_dates")}})
    return pd.DataFrame(rows, columns=["lab", "old_status", "new_status", "old_source_column", "new_source_column",
                                      "old_eligible", "new_eligible", "reason", "impact_pharma01", "impact_graph01",
                                      "requires_manual_approval", "n_numeric_episodes", "n_numeric_patients",
                                      "n_numeric_baseline_patients", "n_numeric_patients_ge2_dates",
                                      "n_categorical_interpretable_episodes", "n_categorical_patients_ge2_dates"])
