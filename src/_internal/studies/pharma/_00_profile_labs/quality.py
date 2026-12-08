"""Laboratory quality, coverage and support."""

from __future__ import annotations

import numpy as np
import pandas as pd
from .representations import (
    _display,
    _norm,
    parse_result,
    PLACEHOLDERS,
    _safe_code,
    _valid_mask,
    _values,
)


CONTRACT_VERSION = "pharma_lab_profile_v2"


def _coverage(frame: pd.DataFrame, mask: pd.Series, baseline: pd.Series) -> dict:
    subset = frame.loc[mask]
    dates = pd.to_datetime(subset.clinical_anchor_date).dt.normalize()
    date_counts = dates.groupby(subset.patient_id).nunique()
    episode_counts = subset.groupby("patient_id").clinical_episode_id.nunique()
    return {"episodes": int(mask.sum()), "patients": int(subset.patient_id.nunique()),
            "baseline_patients": int(frame.loc[mask & baseline, "patient_id"].nunique()),
            "ge2_dates": int(date_counts.ge(2).sum()), "ge2_episodes": int(episode_counts.ge(2).sum())}


def _support(coverage: dict, thresholds: dict, representation: str) -> bool:
    return (coverage["episodes"] >= thresholds[f"min_{representation}_episodes"]
            and coverage["patients"] >= thresholds[f"min_{representation}_patients"]
            and coverage["ge2_dates"] >= thresholds[f"min_{representation}_repeated_dates_patients"])


def _metadata_status(frame: pd.DataFrame, master: pd.DataFrame, column: str, context_supplied: bool) -> tuple[str, str]:
    if column:
        return ("available" if _valid_mask(frame[column], frame.index).any() else "not_assessed", "available")
    return "not_assessed", "not_present_in_context" if context_supplied else "not_available_in_integrated"


def assess_lab_quality_and_coverage(rep: dict, frame: pd.DataFrame, master: pd.DataFrame, registry: dict, context_supplied: bool) -> dict:
    lab = rep["lab"]
    rule = registry["assays"].get(lab, {})
    baseline = frame.is_clinical_baseline.fillna(False).astype(bool)
    series = lambda key: frame[rep[key]] if rep[key] else pd.Series(pd.NA, index=frame.index)
    value, text, reference = series("value_column"), series("text_column"), series("reference_status_column")
    vm, tm, rm = (_valid_mask(x, frame.index) for x in (value, text, reference))
    numeric = pd.to_numeric(value, errors="coerce").astype(float)
    nm = vm & pd.Series(np.isfinite(numeric), index=frame.index)
    numeric = numeric.where(nm)
    parsed = text.map(lambda x: parse_result(x, rule))
    kinds = parsed.map(lambda x: x["kind"])
    cm = kinds.isin(["binary_code", "ordinal_approved"])
    categories = parsed.map(lambda x: x.get("category"))
    nc, cc = _coverage(frame, nm, baseline), _coverage(frame, cm, baseline)
    any_mask = vm | tm  # Reference status is metadata, never an observed result.
    any_counts = frame.loc[any_mask].groupby("patient_id").size()
    units = sorted(map(str, _values(series("unit_column"))))
    u_status, u_avail = _metadata_status(frame, master, rep["unit_column"], context_supplied)
    r_status, r_avail = _metadata_status(frame, master, rep["reference_status_column"], context_supplied)
    unit_complete = bool(nm.any() and rep["unit_column"] and _valid_mask(series("unit_column"), frame.index)[nm].all())
    if len(units) > 1:
        u_status = "multiple_units_review"
    elif rep["unit_column"] and not unit_complete:
        u_status = "incomplete_metadata_review" if units else "not_assessed"
    conflict = series("conflict_column")
    conflict_tokens = conflict.map(_norm)
    conflict_mask = _valid_mask(conflict, frame.index)
    explicit_true = conflict_mask & conflict_tokens.isin({"true", "1", "1.0", "yes"})
    explicit_false = conflict_mask & conflict_tokens.isin({"false", "0", "0.0", "no", "none"})
    qc_complete = bool(any_mask.any() and explicit_false.loc[any_mask].all())
    has_conflict = True if explicit_true.any() else False if qc_complete else pd.NA
    conflict_status = ("conflict_detected" if explicit_true.any() else "available" if qc_complete
                       else "incomplete_qc_review" if conflict_mask.any()
                       else "not_evaluable_without_upstream_qc")
    sources = sorted({"integrated" if c in master else "context" for k, c in rep.items()
                      if k.endswith("_column") and c and k not in {"value_column", "text_column"}})
    n, bd = len(frame), int(baseline.sum())
    frac = lambda count, denominator: count / denominator if denominator else 0.0
    numeric_unique = int(numeric.nunique())
    parse_pct = frac(nc["episodes"], int(vm.sum()))
    numeric_supported = _support(nc, registry["thresholds"], "numeric") and parse_pct >= registry["thresholds"]["min_numeric_parse_fraction"]
    categorical_supported = _support(cc, registry["thresholds"], "categorical")
    overlap = vm & tm
    categorical_approved = rule.get("approval_status") == "approved" and rule.get("binary_approved") is True
    # Existing consumers read RAW columns. Do not promote normalized categories
    # while their raw text could encode censored/unknown/comment results as levels.
    raw_tokens = set(text.loc[tm].map(_norm)) - PLACEHOLDERS
    raw_compatible = bool(raw_tokens) and (raw_tokens <= {"positive", "negative"} or raw_tokens <= {"pos", "neg"})
    numeric_frame = pd.DataFrame({"patient": frame.patient_id, "value": numeric}).dropna()
    patient_means = numeric_frame.groupby("patient").value.mean()
    vv = _values(value)
    row = {
        **rep, "profile_contract_version": CONTRACT_VERSION,
        "n_value_nonmissing": int(vm.sum()), "pct_value_nonmissing": frac(int(vm.sum()), n),
        "n_value_unique": len(vv), "numeric_parse_pct": parse_pct,
        "numeric_min": numeric.min(), "numeric_median": numeric.median() if nm.any() else np.nan, "numeric_max": numeric.max(),
        "n_text_nonmissing": int(tm.sum()), "pct_text_nonmissing": frac(int(tm.sum()), n),
        "n_text_unique": int(text.loc[tm].nunique()),
        "text_unique_sample": _display(sorted({_safe_code(x) for x in _values(text)})),
        "n_reference_status_nonmissing": int(rm.sum()), "pct_reference_status_nonmissing": frac(int(rm.sum()), n),
        "n_reference_status_unique": int(reference.loc[rm].nunique()),
        "reference_status_unique": _display(sorted({_safe_code(x) for x in _values(reference)})),
        "n_any_result": int(any_mask.sum()), "pct_any_result": frac(int(any_mask.sum()), n),
        "n_patients_any_result": int(frame.loc[any_mask, "patient_id"].nunique()),
        "n_baseline_denominator": bd, "n_patient_denominator": int(frame.patient_id.nunique()),
        "n_baseline_any_result": int((any_mask & baseline).sum()),
        "pct_baseline_any_result": frac(int((any_mask & baseline).sum()), bd),
        "n_baseline_patients": int(frame.loc[any_mask & baseline, "patient_id"].nunique()),
        "n_baseline_numeric": nc["baseline_patients"], "pct_baseline_numeric": frac(nc["baseline_patients"], bd),
        "n_baseline_categorical": cc["baseline_patients"], "pct_baseline_categorical": frac(cc["baseline_patients"], bd),
        "pct_baseline_interpretable_categorical": frac(cc["baseline_patients"], bd),
        "n_patients_with_ge1_result": int(any_counts.ge(1).sum()),
        "n_patients_with_ge2_results": int(any_counts.ge(2).sum()),
        "n_patients_with_ge3_results": int(any_counts.ge(3).sum()),
        "n_numeric_episodes": nc["episodes"], "n_numeric_patients": nc["patients"],
        "n_numeric_baseline_patients": nc["baseline_patients"], "n_numeric_patients_ge2_dates": nc["ge2_dates"],
        "n_episodes_value": int(vm.sum()), "n_patients_value": int(frame.loc[vm, "patient_id"].nunique()),
        "n_baseline_patients_value": int(frame.loc[vm & baseline, "patient_id"].nunique()),
        "n_patients_ge2_numeric_episodes": nc["ge2_episodes"], "n_patients_ge2_numeric_dates": nc["ge2_dates"],
        "n_raw_text_episodes": int(tm.sum()), "n_episodes_text_raw": int(tm.sum()),
        "n_categorical_interpretable_episodes": cc["episodes"], "n_episodes_text_interpretable": cc["episodes"],
        "n_categorical_interpretable_patients": cc["patients"],
        "n_categorical_baseline_patients": cc["baseline_patients"],
        "n_categorical_patients_ge2_dates": cc["ge2_dates"], "n_patients_ge2_categorical_dates": cc["ge2_dates"],
        "n_left_censored": int(kinds.eq("censored_left").sum()), "n_right_censored": int(kinds.eq("censored_right").sum()),
        "n_unstructured_text": int(kinds.eq("unstructured_review").sum()),
        "n_text_censored_left": int(kinds.eq("censored_left").sum()), "n_text_censored_right": int(kinds.eq("censored_right").sum()),
        "n_text_unstructured": int(kinds.eq("unstructured_review").sum()),
        "n_text_ordinal_pending": int(kinds.eq("ordinal_pending").sum()),
        "n_text_unknown": int((tm & kinds.eq("missing")).sum()),
        "n_episodes_interpretable": int((nm | cm).sum()),
        "n_value_text_overlap": int(overlap.sum()), "n_overlap_censored": int((overlap & kinds.str.startswith("censored")).sum()),
        "n_overlap_informative": int((overlap & cm).sum()),
        "n_overlap_comment": int((overlap & kinds.eq("unstructured_review")).sum()),
        "has_dual_representation": bool(overlap.any()), "dual_representation_assessment_status": "available",
        "discordant_value_vs_reference_status": pd.NA, "concordance_assessment_status": "not_assessed",
        "n_units": len(units), "units_unique": _display(units),
        "multiple_units": len(units) > 1 if u_avail == "available" else pd.NA,
        "requires_unit_review": u_status != "available", "unit_assessment_status": u_status,
        "unit_status": u_status, "unit_availability_status": u_avail,
        "reference_assessment_status": r_status, "reference_availability_status": r_avail,
        "conflict_assessment_status": conflict_status, "has_conflict": has_conflict,
        "metadata_source": "+".join(sources) if sources else "none",
        "numeric_support_met": numeric_supported, "categorical_support_met": categorical_supported,
        "n_nonfinite_numeric_values": int((vm & pd.to_numeric(value, errors="coerce").isin([np.inf, -np.inf])).sum()),
        "numeric_n_unique": numeric_unique, "categorical_n_unique": int(categories.loc[cm].nunique()),
        "raw_categorical_consumer_compatible": raw_compatible,
        "observed_value_type": "genetic" if lab.startswith("lab__hla_") else "mixed" if nm.any() and (~nm & vm).any() else "numeric_point" if nm.any() else "unstructured_text" if vm.any() else "absent",
        "observed_text_type": "genetic" if lab.startswith("lab__hla_") else "mixed" if kinds.loc[tm].nunique() > 1 else kinds.loc[tm].iloc[0] if tm.any() else "absent",
        "value_support_status": "adequate" if numeric_supported else "limited_for_longitudinal" if nm.any() else "absent",
        "text_parse_status": "approved" if categorical_approved and cm.any() else "pending_review" if cm.any() else "unstructured_review" if tm.any() else "absent",
        "data_present": bool(any_mask.any()), "parseable_result": bool((nm | cm).any()),
        "clinically_approved": rule.get("approval_status", "pending"),
        "approval_decision_id": rule.get("decision_id", ""),
        "within_patient_variation": numeric_frame.groupby("patient").value.var().mean(),
        "between_patient_variation": patient_means.var(),
        "mixed_numeric_text": bool(vm.any() and (~nm & vm).any()),
        "multiple_candidate_result_sources": bool(vm.any() and tm.any()),
        "very_low_availability": int(any_mask.sum()) < 2, "high_missingness": frac(int(any_mask.sum()), n) < .1,
        "n_nonmissing": int(vm.sum()), "pct_nonmissing": frac(int(vm.sum()), n),
        "n_patients": int(frame.loc[any_mask, "patient_id"].nunique()), "n_unique": len(vv),
        "sample_values": _display(numeric.dropna().drop_duplicates().tolist()),
    }
    row["text_sample"] = row["text_unique_sample"]
    return row
