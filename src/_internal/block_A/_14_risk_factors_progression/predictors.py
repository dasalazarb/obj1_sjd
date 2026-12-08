"""Progression predictor registry, resolution and availability."""

from __future__ import annotations

from dataclasses import asdict, replace
import numpy as np
import pandas as pd
from src._internal.block_A import _13_disease_activity_progression as step13
from .contracts import DOMAIN_LABELS, DOMAINS, DURATION_RULE_VERSION, MAIN_DOMAINS, PredictorSpec


def build_predictor_registry() -> list[PredictorSpec]:
    registry = [PredictorSpec("age", "Age at clinical baseline", "demographic", "continuous",
                    "demo__age_at_baseline", None, primary_role="adjustment"),
                PredictorSpec("sex", "Sex", "demographic", "categorical", "demo__sex",
                    None, primary_role="adjustment"),
                PredictorSpec("duration", "Disease duration (years)", "disease_history",
                    "continuous", "disease_duration", None, primary_role="adjustment",
                    source_definition="Step 11: (official clinical baseline date - diagnosis date).days / 365.25; missing diagnosis remains unknown",
                    notes="No follow-up or symptom-onset duration; unverified pharma aliases and clipped legacy duration are not resolved." )]
    for name, label, typ in (
        ("biopsy_focus_score", "Focus score", "continuous"),
        ("salivary_flow_unstimulated", "Unstimulated salivary flow", "continuous"),
        ("ocular_schirmer_min", "Schirmer test", "continuous"),
        ("ocular_staining_positive", "Ocular staining positivity", "binary"),
        ("sicca_any_symptom", "Any sicca symptom", "binary")):
        evaluability = {"biopsy_focus_score": "ext__biopsy_evaluable",
                        "ocular_schirmer_min": "ext__ocular_schirmer_evaluable"}.get(name)
        registry.append(PredictorSpec(name, label, "extended_clinical", typ,
            "ext__" + name, "ext__" + name, evaluability_column=evaluability,
            transform="zscore" if typ == "continuous" else "none"))
    for name, label, typ in (
        ("glandular_active", "Glandular phenotype activity", "binary"),
        ("n_glandular_manifestations_active", "Number of glandular manifestations", "continuous"),
        ("glandular_objective_eye_active", "Objective eye involvement", "binary"),
        ("glandular_objective_mouth_active", "Objective mouth involvement", "binary"),
        ("glandular_salivary_gland_swelling_active", "Salivary gland swelling", "binary")):
        registry.append(PredictorSpec(name, label, "glandular", typ, "ovl__" + name,
            "ovl__" + name, transform="zscore" if typ == "continuous" else "none"))
    for name, label in (
        ("anti_ro_ssa", "Anti-Ro/SSA positivity"), ("anti_la_ssb", "Anti-La/SSB positivity"),
        ("ana", "ANA positivity"), ("rf", "Rheumatoid factor positivity"),
        ("cryoglobulinemia", "Cryoglobulinemia"), ("low_c4", "Low C4"),
        ("leukopenia", "Leukopenia")):
        registry.append(PredictorSpec(name, label, "serology", "binary",
            "sero__baseline_" + name,
            "sero__" + name + "__ever_positive_through_episode" if name in
            {"anti_ro_ssa", "anti_la_ssb", "ana", "rf"} else None))
    for name, label in (("c3", "C3"), ("c4", "C4"), ("igg", "IgG"),
                        ("esr", "ESR"), ("crp", "CRP"), ("crp_high_sensitivity", "High-sensitivity CRP")):
        analyte = {"c3": "complement_c3", "c4": "complement_c4"}.get(name, name)
        registry.append(PredictorSpec("lab_" + name, label, "laboratory", "continuous",
            f"lab__{analyte}__value", f"lab__{analyte}__value", transform="zscore",
            primary_role="sensitivity", notes="Continuous laboratory sensitivity; no clinical cutoffs."))
    for domain in DOMAINS:
        registry.append(PredictorSpec("domain_" + domain,
            DOMAIN_LABELS[domain] + " ESSDAI domain", "essdai_domain", "ordinal",
            step13.DOMAIN_ALIASES[domain][0], step13.DOMAIN_ALIASES[domain][0],
            primary_role="primary" if domain in MAIN_DOMAINS else "secondary",
            notes="ESSDAI total includes the weighted ordinal contribution; lagged sensitivity adjusts for other domains."))
    out = []
    for spec in registry:
        alternative = spec.name == "glandular_salivary_gland_swelling_active"
        group = "domain_glandular" if alternative else spec.name
        role = "alternate_representation" if alternative else (
            "adjustment" if spec.primary_role == "adjustment" else
            "sensitivity" if spec.primary_role == "sensitivity" else "primary")
        out.append(replace(spec, hypothesis_group_id=group, primary_canonical=not alternative,
            alternative_to="domain_glandular" if alternative else "", analysis_role=role,
            fdr_eligibility=role == "primary",
            redundancy_evidence="Prespecified glandular construct; review snapshot Spearman ~0.999672, 148 complete pairs. Current support in redundancy QC; policy does not depend on rerun correlation."
                if alternative else ""))
    return out


def resolve_predictors(registry, baseline, integrated):
    """Resolve only explicit equivalent names; absent glandular fields stay absent."""
    def resolve(spec, frame, baseline_mode):
        column = spec.baseline_column if baseline_mode else spec.time_varying_column
        if column is None:
            return None
        aliases = [column]
        if spec.family == "serology" and baseline_mode:
            aliases += ["baseline_" + spec.name, "lab__baseline_" + spec.name]
        elif spec.family == "serology" and not baseline_mode:
            aliases += {"rf": ["sero__rheumatoid_factor__ever_positive_through_episode"],
                        "ana": ["sero__ana_status__ever_positive_through_episode"]}.get(spec.name, [])
        elif spec.family == "essdai_domain":
            aliases = list(step13.DOMAIN_ALIASES[spec.name.removeprefix("domain_")])
        elif spec.family == "laboratory":
            analyte = spec.name.removeprefix("lab_")
            aliases += [f"lab__{analyte}__value", f"lab__{analyte.upper()}__value",
                        f"lab__{analyte}__value".replace("igg", "IgG")]
            aliases += {"igg": ["lab__immunoglobulin_g__value"],
                        "esr": ["lab__sedimentation_rate__value"],
                        "crp": ["lab__c_reactive_protein__value"]}.get(analyte, [])
        elif baseline_mode and spec.name in {"age", "sex", "duration"}:
            aliases += {"age": ["age_at_baseline", "age_baseline"], "sex": ["sex"],
                        "duration": []}[spec.name]
        found = next((c for c in aliases if c in frame), None)
        if found and not baseline_mode and "patient_consensus" in found:
            raise ValueError("Retrospective consensus forbidden in time-varying registry")
        return found
    return [replace(s, baseline_column=resolve(s, baseline, True),
                    time_varying_column=resolve(s, integrated, False)) for s in registry]


def _evaluation_columns(frame, column, spec=None):
    candidates = [f"{column}_evaluable", f"{column}__evaluable", f"{column}_valid"]
    if spec and spec.evaluability_column:
        candidates.insert(0, spec.evaluability_column)
    if "ordinal_score" in column:
        candidates.insert(0, column.replace("ordinal_score", "evaluable"))
    if column.endswith("_active"):
        candidates.insert(0, column.removesuffix("_active") + "_evaluable")
    return [c for c in candidates if c in frame]


def predictor_values(frame, spec, baseline_mode):
    column = spec.baseline_column if baseline_mode else spec.time_varying_column
    if not column or column not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    if spec.variable_type == "categorical":
        values = frame[column].astype("string").str.strip().replace("", pd.NA)
    else:
        values = pd.to_numeric(frame[column], errors="coerce").astype(float)
        if spec.variable_type == "binary":
            # Canonical booleans or 0/1 only. Unknown is never negative.
            if (~values.dropna().isin([0, 1])).any():
                raise ValueError(f"Nonbinary canonical predictor: {column}")
    for flag in _evaluation_columns(frame, column, spec):
        values = values.where(frame[flag].eq(True).fillna(False))
    if spec.name == "duration":
        # Consume Step 11 duration only; never derive from later episode history.
        values = values.where(np.isfinite(values) & values.ge(0))
        age_col = next((c for c in ("demo__age_at_baseline", "age_at_baseline", "age_baseline") if c in frame), None)
        if age_col:
            age = pd.to_numeric(frame[age_col], errors="coerce")
            values = values.where(age.isna() | values.le(age))
        if "dx_date" in frame:
            diagnosis = pd.to_datetime(frame.dx_date, errors="coerce")
            anchor = pd.to_datetime(frame.clinical_baseline_date, errors="coerce")
            values = values.where(diagnosis.notna() & diagnosis.le(anchor))
    if spec.family == "laboratory":
        stem = column.removesuffix("__value")
        date_col = stem + "__measurement_date"
        days_col = stem + "__days_from_anchor"
        date = pd.to_datetime(frame[date_col], errors="coerce") if date_col in frame else None
        days = pd.to_numeric(frame[days_col], errors="coerce") if days_col in frame else None
        anchor = pd.to_datetime(frame.clinical_anchor_date, errors="coerce")
        known = date.notna() & date.le(anchor) if date is not None else (
            days.notna() & days.le(0) if days is not None else pd.Series(False, index=frame.index))
        if days is not None:
            known &= days.notna() & days.le(0)
        status_col = stem + "__selection_status"
        if status_col in frame:
            # The upstream selector takes the nearest exact value (median of
            # ties), preferring pre-anchor at equal absolute distance. Tied
            # nearest medians therefore share the selected date's temporal scope.
            known &= frame[status_col].isin(["selected_single", "selected_repeated_numeric_median"])
        conflict = stem + "__conflict"
        if conflict in frame:
            known &= frame[conflict].eq(False).fillna(False)
        values = values.where(known)
    return values


def domain_values(frame, domain):
    col = next((c for c in step13.DOMAIN_ALIASES[domain] if c in frame), None)
    spec = PredictorSpec(domain, domain, "essdai_domain", "ordinal", col, col)
    return predictor_values(frame, spec, False)


def duration_source_report(baseline, registry):
    spec = next(s for s in registry if s.name == "duration")
    available = predictor_values(baseline, spec, True).notna()
    diagnosis = pd.to_datetime(baseline.get("dx_date", pd.Series(pd.NaT, index=baseline.index)), errors="coerce")
    anchor = pd.to_datetime(baseline.clinical_baseline_date, errors="coerce")
    proposed = spec.baseline_column is None and (diagnosis.notna() & diagnosis.le(anchor)).any()
    status = "verified_source_used" if available.any() else (
        "upstream_change_proposed_pending_approval" if proposed else "not_available")
    return {"duration_source_status": status,
        "duration_definition": "Step 11 official baseline minus confirmed SjD diagnosis, days / 365.25; never follow-up",
        "duration_anchor": "clinical_baseline_date", "duration_n_available": int(available.sum()),
        "duration_exclusion_reason": "" if available.any() else "no_verified_canonical_diagnosis_date",
        "duration_rule_version": DURATION_RULE_VERSION}


def build_predictor_availability(baseline, integrated, registry, intervals=None, prepared=None):
    rows = []
    for spec in registry:
        for mode, frame in ((True, baseline), (False, integrated)):
            values = predictor_values(frame, spec, mode)
            col = spec.baseline_column if mode else spec.time_varying_column
            rows.append({**asdict(spec), "analysis_type": "baseline" if mode else "timevarying",
                "resolved_column": col, "available": col is not None,
                "availability_scope": "official_baseline" if mode else "integrated_raw",
                "origin_product": "Step 11" if mode else "Step 10",
                "n_eligible_intervals": 0, "n_available_intervals": 0,
                "n_total": len(frame), "n_available": int(values.notna().sum()),
                "n_available_patients": frame.loc[values.notna(), "patient_id"].nunique(),
                "n_raw_nonmissing": int(frame[col].notna().sum()) if col else 0,
                "n_temporal_or_evaluability_excluded": int(frame[col].notna().sum() - values.notna().sum()) if col else 0,
                "support_reason": "column_unavailable" if col is None else
                "dated as-of upstream selection only; future/undated/conflicting values excluded"
                if spec.family == "laboratory" else
                "Step 11 baseline diagnosis duration; negative, longer-than-age or future diagnosis excluded, never clipped"
                if spec.name == "duration" else "canonical evaluability respected"})
        if intervals is not None:
            static = spec.primary_role == "adjustment"
            column = spec.name if static else "pred__" + spec.name
            values = intervals.get(column, pd.Series(np.nan, index=intervals.index))
            rows.append({**asdict(spec), "analysis_type": "timevarying", "resolved_column": column,
                "available": bool(values.notna().any()), "availability_scope": "lagged_interval_effective",
                "origin_product": "Step 11 static baseline via patient_id" if static else "Step 10 FROM episode",
                "n_total": len(intervals), "n_available": int(values.notna().sum()),
                "n_raw_nonmissing": int(values.notna().sum()), "n_temporal_or_evaluability_excluded": 0,
                "n_eligible_intervals": len(intervals), "n_available_intervals": int(values.notna().sum()),
                "n_available_patients": intervals.loc[values.notna(), "patient_id"].nunique(),
                "support_reason": "static official baseline propagated; never FROM/TO demographic update" if static else
                    "adjacent intervals before outcome-specific restriction; model complete cases reported separately"})
    if prepared is not None:
        static_specs = [s for s in registry if s.primary_role == "adjustment"]
        for task, data, meta in prepared:
            if task.analysis_type == "baseline":
                continue
            for spec in static_specs:
                values = data[spec.name]
                rows.append({**asdict(spec), "analysis_type": task.analysis_type,
                    "availability_scope": "selected_model_complete_cases", "origin_product": "Step 11 static baseline via patient_id",
                    "resolved_column": spec.name, "available": bool(values.notna().any()),
                    "predictor": task.spec.name, "outcome": task.outcome, "sensitivity": task.sensitivity,
                    "included_in_formula": spec.name in meta["adjustment_covariates"].split(","),
                    "n_total": len(data), "n_available": int(values.notna().sum()),
                    "n_raw_nonmissing": int(values.notna().sum()), "n_temporal_or_evaluability_excluded": 0,
                    "n_eligible_intervals": len(data), "n_available_intervals": int(values.notna().sum()),
                    "n_available_patients": data.loc[values.notna(), "patient_id"].nunique(),
                    "selected_adjustment_level": meta["selected_adjustment_level"],
                    "support_reason": "exact selected/unsupported pre-fit cohort; availability does not imply a fitted estimator"})
    duration = duration_source_report(baseline, registry)
    for row in rows:
        if row["name"] == "duration":
            row.update(duration)
            if duration["duration_source_status"] != "verified_source_used":
                row["support_reason"] = duration["duration_exclusion_reason"]
    return pd.DataFrame(rows)
