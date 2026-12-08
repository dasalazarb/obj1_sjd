"""Downstream eligibility of laboratory representations."""

from __future__ import annotations

import pandas as pd
from .catalogs import GRAPH_COLUMNS
from .inputs import load_registry, _validate_profile_frame
from .quality import assess_lab_quality_and_coverage
from .representations import extract_lab_representations, REPRESENTATIONS


def decide_downstream_eligibility(row: dict, rule: dict) -> dict:
    """Keep legacy consumer labels; approval and support are independent gates."""
    numeric = row["n_numeric_episodes"] > 0
    categorical = row["n_categorical_interpretable_episodes"] > 0
    primary = "value_numeric" if numeric else "text_categorical" if row["n_text_nonmissing"] else "mixed_review" if row["n_value_nonmissing"] else "none"
    source = row["value_column"] if primary in {"value_numeric", "mixed_review"} else row["text_column"] if primary == "text_categorical" else ""
    reasons = []
    approved = rule.get("approval_status") == "approved" and all(rule.get(k) for k in ("decision_id", "reviewer", "evidence"))
    genetic = row["lab"].startswith("lab__hla_")
    constant = (numeric and row["numeric_n_unique"] <= 1 and not row["n_text_nonmissing"])
    status = "requires_clinical_text_review" if row["n_text_nonmissing"] and not numeric else "limited_for_longitudinal"
    recommended = "descriptive_only"
    chosen_baseline = row["n_numeric_baseline_patients"] if numeric else row["n_categorical_baseline_patients"]
    chosen_longitudinal = row["n_numeric_patients_ge2_dates"] if numeric else row["n_categorical_patients_ge2_dates"]
    if not row["data_present"]:
        recommended, status = "exclude", "exclude_no_data"
        reasons.append("no_valid_result")
    elif genetic:
        status = "genetic_descriptive_only"
        reasons.append("genotype_not_dynamic_measurement")
    elif constant:
        recommended, status = "exclude", "exclude_no_variability"
        reasons.append("constant_numeric_result")
    elif numeric:
        if not row["numeric_support_met"]:
            reasons.append("insufficient_numeric_representation_support")
        elif row["n_nonfinite_numeric_values"]:
            recommended, status = "review_required", "requires_numeric_quality_review"
            reasons.append("nonfinite_values_not_safe_for_existing_consumers")
        elif row["unit_assessment_status"] in {"multiple_units_review", "incomplete_metadata_review"} or row["has_conflict"] is True:
            recommended, status = "numeric_requires_harmonization", "requires_metadata_review"
            reasons.append("multiple_units" if row["n_units"] > 1 else "incomplete_units_or_conflict")
        elif not approved or rule.get("numeric_approved") is not True:
            recommended, status = "review_required", "pending_clinical_approval"
            reasons.append("numeric_assay_approval_pending")
        elif row["unit_assessment_status"] == "not_assessed" and rule.get("allow_unassessed_units") is not True:
            recommended, status = "review_required", "requires_metadata_review"
            reasons.append("unit_comparability_not_assessed")
        else:
            recommended, status = "numeric_longitudinal", "model_ready"
            reasons.append("approved_numeric_representation_support")
            if row["unit_assessment_status"] == "not_assessed":
                reasons.append("provisional_units_explicitly_approved_not_harmonized")
    elif categorical:
        if not approved or rule.get("binary_approved") is not True:
            reasons.append("categorical_semantics_pending_approval")
        elif not row["categorical_support_met"]:
            reasons.append("insufficient_categorical_representation_support")
        elif row["categorical_n_unique"] < 2:
            recommended, status = "exclude", "exclude_no_variability"
            reasons.append("constant_categorical_result")
        elif row["has_conflict"] is True:
            recommended, status = "review_required", "requires_metadata_review"
            reasons.append("conflict_detected")
        elif not row["raw_categorical_consumer_compatible"]:
            recommended, status = "review_required", "requires_consumer_encoding_review"
            reasons.append("raw_text_not_safe_for_existing_consumers")
        else:
            recommended, status = "categorical_longitudinal", "model_ready"
            reasons.append("approved_binary_representation_support")
    else:
        reasons.append("no_validated_structured_text_encoding")
    graph_status = {"numeric_longitudinal": "include_numeric", "categorical_longitudinal": "include_categorical",
                    "numeric_requires_harmonization": "review_before_graph", "review_required": "review_before_graph",
                    "descriptive_only": "exclude", "exclude": "exclude"}[recommended]
    ready = status == "model_ready"
    return {"primary_result_source": primary, "source_column": source, "public_column": source,
            "result_source": "value" if primary in {"value_numeric", "mixed_review"} else "text" if source else "none",
            "inferred_type": "numeric" if numeric else "categorical" if categorical else "unknown",
            "recommended_use": recommended, "graph_candidate_status": graph_status,
            "graph_encoding_hint": "continuous" if graph_status == "include_numeric" else "binary" if graph_status == "include_categorical" else "review" if graph_status == "review_before_graph" else "none",
            "data_sufficiency": "adequate" if (row["numeric_support_met"] if numeric else row["categorical_support_met"]) else "limited" if row["parseable_result"] else "insufficient",
            "status": status, "model_ready": ready, "clinical_review_required": row["data_present"] and not ready,
            "clinical_interpretation_review": bool(row["n_text_nonmissing"] and not ready),
            "constant_result": bool(constant), "eligibility_reason": ";".join(reasons),
            "review_reason": ";".join(reasons), "exclusion_reason": ";".join(reasons) if recommended in {"exclude", "descriptive_only"} else "",
            "n_eligible_baseline_patients": chosen_baseline if ready else 0,
            "n_eligible_longitudinal_patients": chosen_longitudinal if ready else 0}


def profile_labs(frame: pd.DataFrame, context: pd.DataFrame | None = None, *, registry: dict | None = None) -> pd.DataFrame:
    _validate_profile_frame(frame)
    registry = registry if registry is not None else load_registry()
    reps, joined, info = extract_lab_representations(frame, context)
    rows = []
    for rep in reps:
        row = assess_lab_quality_and_coverage(rep, joined, frame, registry, context is not None)
        row.update(decide_downstream_eligibility(row, registry["assays"].get(rep["lab"], {})))
        rows.append(row)
    result = pd.DataFrame(rows)
    if result.empty:
        result = pd.DataFrame(columns=list(dict.fromkeys(["lab", *REPRESENTATIONS, *GRAPH_COLUMNS,
                                                        "result_source", "source_column", "status"])))
    result.attrs["context_audit"] = info
    return result
