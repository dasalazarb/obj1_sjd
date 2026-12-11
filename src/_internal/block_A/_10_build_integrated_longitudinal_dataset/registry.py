"""Curated column classification and variable registry."""

from dataclasses import asdict, dataclass
import pandas as pd
from .contracts import STRUCTURAL_COLUMNS


ROLES = {
    "STRUCTURAL", "ANALYTIC", "CONTEXT", "QC", "PROVENANCE",
    "REGISTRY_METADATA", "DEPRECATED_ALIAS", "LEGACY",
    "DOWNSTREAM_DERIVED", "INHERITED_COPY", "UNCLASSIFIED",
}
ROLE_DESTINATION = {
    "STRUCTURAL": "analytic", "ANALYTIC": "analytic", "CONTEXT": "context",
    "QC": "none", "PROVENANCE": "none", "REGISTRY_METADATA": "registry",
    "DEPRECATED_ALIAS": "none", "LEGACY": "none",
    "DOWNSTREAM_DERIVED": "downstream", "INHERITED_COPY": "none",
    "UNCLASSIFIED": "none",
}
PRODUCER_SCRIPTS = {
    "clinical_spine": "00_build_visit_spine.py", "pop": "01_pop_distribution.py",
    "labs": "01_serological_profile.py", "overlap": "06_overlap_glandular.py",
    "pros": "09_pros_longitudinal.py",
    "extended_clinical": "01_extended_clinical_phenotype.py",
}
KNOWN_ALIASES = {
    "esspri_dryness_observed": "esspri_dryness",
    "esspri_fatigue_observed": "esspri_fatigue",
    "esspri_pain_observed": "esspri_pain",
    "esspri_total_observed": "esspri_total",
    "visit_id": "clinical_episode_id", "visit_date": "clinical_anchor_date",
    "visit_date_clean": "clinical_anchor_date",
    "event_date": "clinical_anchor_date", "visit_number": "clinical_visit_number",
    "baseline_date": "clinical_baseline_date",
    "observed_baseline_date": "clinical_baseline_date",
    "time_since_observed_baseline_days": "time_since_clinical_baseline_days",
    "time_since_observed_baseline_years": "time_since_clinical_baseline_years",
    "time_since_baseline_days": "time_since_clinical_baseline_days",
    "time_since_baseline_years": "time_since_clinical_baseline_years",
    "time_years": "time_since_clinical_baseline_years",
    "row_date_original": "clinical_anchor_date", "row_date_min": "clinical_anchor_date",
    "row_date_max": "clinical_anchor_date",
    "constitutional": "eg_constitutional_active",
    "lymphadenopathy": "eg_lymphadenopathy_active",
    "articular": "eg_articular_active", "cutaneous": "eg_cutaneous_active",
    "pulmonary": "eg_pulmonary_active", "renal": "eg_renal_active",
    "muscular": "eg_muscular_active", "PNS": "eg_pns_active",
    "CNS": "eg_cns_active", "hematologic": "eg_hematologic_active",
    "biological": "eg_biological_active",
}
DOWNSTREAM_DERIVED = {
    "n_clinical_visits_patient", "is_last_clinical_visit",
    "previous_clinical_episode_id", "previous_clinical_anchor_date",
    "time_from_previous_clinical_episode_days",
    "time_from_previous_clinical_episode_years", "previous_pop_status",
    "previous_essdai_total", "previous_esspri_total", "previous_overlap_status",
    "previous_extraglandular_active", "previous_sf36_pcs", "previous_sf36_mcs",
    "previous_profad_total", "previous_mdafs_global",
    "delta_essdai_from_previous", "delta_esspri_from_previous",
    "delta_sf36_pcs_from_previous", "delta_sf36_mcs_from_previous",
    "delta_profad_from_previous", "delta_mdafs_from_previous",
    "pop_baseline_episode_id", "pop_baseline_date", "pop_baseline_status",
    "is_pop_baseline", "time_since_pop_baseline_days",
    "time_since_pop_baseline_years",
}
EXTENDED_CLINICAL_PRIMARY_FEATURES = [
    "biopsy_focus_score", "salivary_flow_unstimulated", "ocular_schirmer_min",
    "ocular_staining_positive", "sicca_any_symptom", "sgus_available",
]


@dataclass(frozen=True)
class ColumnClassification:
    variable: str
    source: str
    family: str
    role: str
    destination: str
    canonical_variable: str | None = None
    alias_of: str | None = None
    classification_rule: str = ""
    classification_reason: str = ""
    present_in_input: bool = True
    included_in_analytic: bool = False
    included_in_context: bool = False
    dtype: str = ""
    n_nonmissing: int = 0
    pct_nonmissing: float = 0.0
    n_unique: int = 0
    paired_variable: str | None = None
    notes: str = ""
    producer_script: str = ""
    original_variable: str = ""
    canonical_concept: str = ""
    clinical_domain: str = ""
    public_variable: str | None = None
    temporal_scope: str = ""


def _legacy(name: str) -> bool:
    lower = name.lower()
    return ("proxy" in lower or lower.startswith("esspri_total_s")
            or lower.startswith("pop_status_s")
            or lower.startswith("esspri_total_replace_"))


def _lab_text_is_redundant(frame: pd.DataFrame, column: str) -> tuple[bool, str | None]:
    paired = column.removesuffix("__text") + "__value"
    text = frame[column]
    if not text.notna().any():
        return True, paired if paired in frame else None
    if paired not in frame or not frame[paired].notna().any():
        return False, paired if paired in frame else None
    both = text.notna() & frame[paired].notna()
    if not both.any() or (text.notna() & frame[paired].isna()).any():
        return False, paired
    parsed = pd.to_numeric(text.loc[both].astype("string").str.strip(), errors="coerce")
    numeric = pd.to_numeric(frame.loc[both, paired], errors="coerce")
    redundant = parsed.notna().all() and (parsed.astype(float) - numeric.astype(float)).abs().le(1e-12).all()
    return bool(redundant), paired


def _decision(role: str, family: str, rule: str, reason: str, **extra: object) -> dict:
    return {"role": role, "family": family, "classification_rule": rule,
            "classification_reason": reason, **extra}


def classify_lab_column(name: str, frame: pd.DataFrame) -> dict | None:
    if name in {
        "baseline_anti_ro_ssa", "baseline_anti_la_ssb", "baseline_ana", "baseline_rf",
        "baseline_cryoglobulinemia", "baseline_low_c4", "baseline_leukopenia",
    }:
        return _decision("ANALYTIC", "baseline_serology", "labs.baseline_summary", "Curated baseline serology summary")
    if name.endswith("__ever_positive_through_episode"):
        return _decision("ANALYTIC", "serology_history", "labs.ever_positive", "Curated cumulative serology state")
    if name.endswith("__patient_consensus_value"):
        return _decision("ANALYTIC", "hla_consensus", "labs.consensus_value", "Stable patient consensus value")
    if name.endswith("__patient_consensus_conflict"):
        return _decision("QC", "hla_consensus", "labs.consensus_conflict", "Consensus conflict flag")
    if name.endswith("__known_through_episode"):
        return _decision("CONTEXT", "hla_consensus", "labs.known_history", "Availability of history at episode")
    if name.endswith("__asof_value"):
        return _decision("ANALYTIC", "hla_asof", "labs.asof_value", "Genetic result known at or before the episode anchor")
    suffix_roles = {
        "__unit": ("CONTEXT", "lab_context"),
        "__reference_status": ("CONTEXT", "lab_context"),
        "__measurement_date": ("CONTEXT", "lab_context"),
        "__days_from_anchor": ("CONTEXT", "lab_context"),
        "__matching_strategy": ("CONTEXT", "lab_context"),
        "__n_measurements": ("CONTEXT", "lab_context"),
        "__conflict": ("QC", "lab_qc"),
        "__selection_status": ("PROVENANCE", "lab_provenance"),
        "__episode_status": ("QC", "lab_qc"),
    }
    for suffix, (role, family) in suffix_roles.items():
        if name.endswith(suffix):
            return _decision(role, family, f"labs.suffix.{suffix}", f"Lab field classified by {suffix} convention")
    if name.endswith("__value"):
        role = "ANALYTIC" if frame[name].notna().any() else "PROVENANCE"
        return _decision(role, "lab_measurement", "labs.value", "Populated numeric measurement" if role == "ANALYTIC" else "Empty measurement field")
    if name.endswith("__text"):
        redundant, paired = _lab_text_is_redundant(frame, name)
        role = "PROVENANCE" if redundant else "ANALYTIC"
        return _decision(role, "lab_measurement", "labs.text_content",
                         "Empty or reconstructible numeric text" if redundant else "Non-reconstructible qualitative result",
                         paired_variable=paired)
    return None


def classify_spine_column(name: str) -> dict | None:
    if name in {
        "original_clinical_baseline_episode_id",
        "original_clinical_baseline_date",
        "clinical_baseline_selection_reason",
        "is_pre_clinical_baseline",
    }:
        return _decision(
            "CONTEXT", "baseline_selection_context", "spine.baseline_selection_context",
            "Upstream clinical baseline selection and pre-baseline history; not a clinical feature",
        )
    if name in {
        "n_raw_rows_in_episode",
        "n_collection_dates_in_episode",
        "intervals_involved",
        "episode_span_days",
        "n_source_dates",  # NEW
        "n_raw_rows",      # NEW
    }:
        return _decision("CONTEXT", "episode_context", "spine.episode_composition", "Episode construction context")
    if name in {"sjd_ever_1_2_4", "sjogrens_class_patient_values"}:
        return _decision("ANALYTIC", "classification", "spine.curated_clinical", "Curated patient classification")
    if name in {"ids__race", "ids__ethnicity", "ids__age_at_visit", "ids__interval_name"}:
        return _decision(
            "ANALYTIC", "demographics", "spine.demographic", "Clinically useful demographic variable"
        )
    if name in {"visit_datetime", "ids__time_24_hour"}:
        return _decision(
            "CONTEXT", "visit_context", "spine.visit_context", "Complementary source timing or visit context"
        )
    if name in {"ids__visit_date", "ids__patient_record_number", "ids__subject_number", "ids__dob", "ids__sex"}:
        return _decision(
            "PROVENANCE",
            "source_metadata",
            "spine.source_metadata",
            "Raw source metadata not promoted to the curated master",
        )
    if name == "source_protocol":
        return _decision(
            "CONTEXT", "protocol", "spine.source_protocol",
            "Protocol of origin for the authoritative clinical episode",
        )
    qc = {
        "manual_review_required",
        "episode_has_unresolved_conflict",
        "essdai_has_unresolved_conflict",
        "essdai_total_consistency",
        "essdai_total_derived_from_domains",
        "cross_interval_merge",         # NEW
        "cross_year_merge",             # NEW
        "long_interval_span_warning",   # NEW
        "possible_date_entry_error",    # NEW
    }
    provenance = {
        "assignment_rule",
        "manual_review_reason",
        "_essdai_resolution_method",
        "_essdai_version",
        "_essdai_total_version",
        "preferred_essdai_r_raw_row",
        "analytic_resolution_quality",
        "essdai_total_source",
        "optional_adjudication",  # NEW
        "optional_cluster_ids",   # NEW
        "source_dates",           # NEW
    }
    if name in qc:
        return _decision("QC", "spine_qc", "spine.qc", "Episode resolution quality control")
    if name in provenance:
        return _decision("PROVENANCE", "spine_provenance", "spine.provenance", "Episode construction provenance")
    if "__" in name:
        return _decision(
            "PROVENANCE",
            "raw_source_field",
            "spine.raw_source_default",
            "Raw source-form field retained upstream; not explicitly curated",
        )
    return None


def derive_public_name(source: str, family: str, original_variable: str, role: str) -> str:
    """Return the stable public name at the Step-10 boundary.

    Names describe clinical domains, not script order.  Laboratory suffixes are
    preserved, so new analytes need no additions to this function.
    """
    if role == "STRUCTURAL":
        return original_variable
    semantic = {
        ("clinical_spine", "ids__interval_name"): "spine__interval_name",
        ("clinical_spine", "ids__age_at_visit"): "demo__age_at_visit",
        ("clinical_spine", "ids__race"): "demo__race",
        ("clinical_spine", "ids__ethnicity"): "demo__ethnicity",
        ("pros", "age_baseline"): "demo__age_at_baseline",
        ("pros", "sex"): "demo__sex",
        ("pop", "pop_status"): "pop__status",
        ("pop", "essdai_total"): "essdai__total",
    }
    if (source, original_variable) in semantic:
        return semantic[(source, original_variable)]
    if original_variable.startswith("esspri_"):
        return "esspri__" + original_variable.removeprefix("esspri_")
    if source == "labs":
        prefix = "sero" if family in {"baseline_serology", "serology_history", "hla_consensus", "hla_asof"} else "lab"
        return f"{prefix}__{original_variable}"
    if source == "overlap":
        if original_variable.startswith("eg_"):
            return "essdai__" + original_variable.removeprefix("eg_")
        return f"ovl__{original_variable.removeprefix('overlap_')}"
    prefixes = {"pop": "pop", "pros": "pro", "extended_clinical": "ext", "clinical_spine": "spine"}
    return f"{prefixes[source]}__{original_variable}"


def _temporal_scope(family: str, name: str) -> str:
    if "baseline" in family or name == "age_baseline": return "clinical_baseline"
    if family == "serology_history": return "through_episode"
    if family == "hla_asof": return "as_of_episode"
    if family == "hla_consensus": return "patient_retrospective"
    if family in {"structure", "visit_context", "demographics", "lab_measurement", "overlap", "pro"}: return "episode"
    return ""


def classify_pop_column(name: str) -> dict | None:
    if name in {"essdai_total", "esspri_dryness", "esspri_fatigue", "esspri_pain", "esspri_total", "pop_status"}:
        return _decision("ANALYTIC", "pop", "pop.canonical", "Canonical observed ESSDAI/ESSPRI/Pop state")
    if name in {"pop_status_detailed", "pop_missingness_label", "protocol"}:
        return _decision("CONTEXT", "pop", "pop.context", "Interpretive or protocol context for Pop classification")
    if name in {
        "pop_status_display", "clinical_baseline_pop_status",
        "clinical_baseline_pop_status_detailed", "baseline_pop_status",
        "baseline_pop_status_display",
    }:
        return _decision(
            "DOWNSTREAM_DERIVED", "pop", "pop.derived_display_or_baseline",
            "Derivable from canonical Pop state and clinical baseline",
        )
    return None


def classify_overlap_column(name: str) -> dict | None:
    analytic = {
        "glandular_eye_dryness_active", "glandular_mouth_dryness_active",
        "glandular_objective_eye_active", "glandular_objective_mouth_active",
        "glandular_salivary_gland_swelling_active", "n_glandular_manifestations_active",
        "glandular_active", "extraglandular_active", "n_extraglandular_domains_active",
        "overlap_active", "overlap_intensity_count", "overlap_status",
        # The aggregate recorded sicca assessment can be positive even when
        # eye/mouth details are unknown, so it is not reconstructible from them.
        "sicca_active",
    }
    context = {"glandular_evaluable", "extraglandular_evaluable", "active_extraglandular_domains",
               "overlap_evaluable", "glandular_phenotype_complete"}
    if name in {"objective_glandular_dysfunction_active", "objective_or_swelling_glandular_active",
                "n_extraglandular_domains_active_no_bio_heme"}:
        return _decision("DOWNSTREAM_DERIVED", "overlap", "overlap.derived_composite",
                         "Reconstructible from curated glandular components or ESSDAI domains")
    if name in analytic or (name.startswith("eg_") and name.endswith(("_active", "_ordinal_score"))):
        return _decision("ANALYTIC", "overlap", "overlap.clinical", "Curated glandular or extraglandular phenotype")
    if name in context or (name.startswith("eg_") and name.endswith("_evaluable")):
        return _decision("CONTEXT", "overlap", "overlap.evaluability", "Phenotype evaluability context")
    return None


def classify_pro_column(name: str, frame: pd.DataFrame) -> dict | None:
    scores = {
        "sf36_physical_functioning", "sf36_role_physical", "sf36_bodily_pain",
        "sf36_general_health", "sf36_vitality", "sf36_social_functioning",
        "sf36_role_emotional", "sf36_mental_health", "sf36_pcs", "sf36_mcs",
        "profad_total", "mdafs_global",
    }
    if name in scores or name in {"esspri_dryness", "esspri_fatigue", "esspri_pain", "esspri_total"}:
        return _decision("ANALYTIC", "pro", "pros.score", "Canonical patient-reported score")
    if name in {"age_baseline", "sex"}:
        return _decision("ANALYTIC", "pro_covariate", "pros.baseline_covariate", "Curated baseline covariate")
    if name == "parent_protocol":
        return _decision("CONTEXT", "protocol", "pros.protocol", "Protocol membership/context")
    if name in {"baseline_pop", "overlap_baseline"}:
        return _decision(
            "DOWNSTREAM_DERIVED", "baseline_annotation", "pros.baseline_annotation",
            "Derivable from canonical longitudinal state at clinical baseline",
        )
    if name.endswith("_conflict"):
        return _decision("QC", "pro", "pros.conflict", "Scoring conflict flag")
    if name.endswith("_scoring_version") or name.endswith("_n_items_expected") or name == "sf36_norm_reference":
        role = "REGISTRY_METADATA" if frame[name].dropna().nunique() <= 1 else "CONTEXT"
        return _decision(role, "pro", "pros.scale_metadata", "Scale-level constant" if role == "REGISTRY_METADATA" else "Non-constant scoring context")
    answered_item_count = (
        name.startswith(("esspri_", "sf36_", "profad_", "mdafs_"))
        and "_n_" in name
        and name.endswith("_items_answered")
    )
    if (answered_item_count
            or name.endswith(("_n_items_answered", "_scoring_status", "_available", "_complete", "_scoring_valid",
                       "_any_item_present", "_n_items_available", "_n_domains_available"))
            or name in {"esspri_n_components_available", "esspri_partial_mean"}):
        return _decision("CONTEXT", "pro", "pros.completeness", "Availability, answered item count, or scoring completeness")
    if name == "esspri_n_components":
        role = "REGISTRY_METADATA" if frame[name].dropna().nunique() <= 1 else "CONTEXT"
        return _decision(role, "pro", "pros.component_count", "Instrument component count")
    return None


def classify_extended_column(name: str) -> dict | None:
    clinical_exact = {
        "biopsy_focus_score", "biopsy_focus_score_ge1",
        "salivary_flow_unstimulated", "salivary_flow_stimulated",
        "salivary_total_unstimulated_flow", "salivary_total_stimulated_flow",
        "low_unstimulated_salivary_flow", "ocular_schirmer_right", "ocular_schirmer_left",
        "ocular_tbut_right", "ocular_tbut_left", "ocular_van_bijsterveld_right",
        "ocular_van_bijsterveld_left", "ocular_oxford_right", "ocular_oxford_left",
        "ocular_schirmer_min", "ocular_tbut_min", "ocular_van_bijsterveld_max",
        "ocular_oxford_max", "ocular_schirmer_abnormal_any", "ocular_staining_positive",
        "lacrimal_dysfunction",
    }
    if name in clinical_exact or name.startswith("sicca_") or name.startswith("sjddi_"):
        return _decision("ANALYTIC", "extended_clinical", "extended.clinical_measure", "Canonical clinical phenotype")
    if name == "biopsy_focus_score_raw":
        return _decision("PROVENANCE", "biopsy", "extended.raw", "Raw source representation")
    if name.startswith("sgus_"):
        if name.endswith(("_available", "_scan_done")):
            return _decision("CONTEXT", "sgus", "extended.sgus_availability", "SGUS availability context")
        if name.endswith(("_text", "_free_text", "_notes")):
            return _decision("PROVENANCE", "sgus", "extended.sgus_text", "Free-text source detail")
        return _decision("ANALYTIC", "sgus", "extended.sgus_measure", "Upstream-defined SGUS component or phenotype")
    if name.startswith(("biopsy_", "salivary_", "ocular_")):
        # Specific generic suffix rules below still take precedence in classify_column.
        return _decision("ANALYTIC", "extended_clinical", "extended.named_family", "Upstream-defined clinical measure")
    return None


def classify_column(
    source: str,
    name: str,
    frame: pd.DataFrame,
    spine_columns: set[str] | None = None,
) -> ColumnClassification:
    """Classify one observed column using deterministic, fail-closed precedence."""
    if name in STRUCTURAL_COLUMNS:
        decision = _decision("STRUCTURAL", "structure", "contract.structural", "Authoritative grain or temporal structure")
    elif _legacy(name):
        decision = _decision("LEGACY", "legacy", "contract.legacy_proxy", "Forbidden proxy or sensitivity-era variable")
    elif name in KNOWN_ALIASES:
        decision = _decision("DEPRECATED_ALIAS", "alias", "contract.known_alias", "Exact compatibility alias",
                             canonical_variable=KNOWN_ALIASES[name], alias_of=KNOWN_ALIASES[name])
    elif name in DOWNSTREAM_DERIVED or name.startswith(("previous_", "delta_")):
        decision = _decision("DOWNSTREAM_DERIVED", "temporal", "contract.downstream_derived", "Study-specific derivable temporal state")
    else:
        decision = None
        if source == "labs":
            decision = classify_lab_column(name, frame)
        elif source == "clinical_spine":
            decision = classify_spine_column(name)
        elif source == "pop":
            decision = classify_pop_column(name)
        elif source == "overlap":
            decision = classify_overlap_column(name)
        elif source == "pros":
            decision = classify_pro_column(name, frame)
        elif source == "extended_clinical":
            # Generic technical suffixes must beat the broad named-family rule.
            if name.endswith("_conflict"):
                decision = _decision("QC", "extended_clinical", "generic.conflict", "Clinical conflict flag")
            elif name.endswith("_source"):
                decision = _decision("PROVENANCE", "extended_clinical", "generic.source", "Clinical source provenance")
            elif name.endswith(("_evaluable", "_available", "_scan_done")):
                decision = _decision("CONTEXT", "extended_clinical", "generic.availability", "Clinical availability/evaluability")
            else:
                decision = classify_extended_column(name)
        if (
            decision is None
            and source != "clinical_spine"
            and name in (spine_columns or set())
        ):
            decision = _decision(
                "INHERITED_COPY",
                "inherited_spine",
                "source.inherited_spine",
                "Inherited field already owned/classified by clinical_spine; "
                "do not reintegrate from secondary source",
            )
        if decision is None and name.endswith("_conflict"):
            decision = _decision("QC", "technical", "generic.conflict", "Conflict flag")
        if decision is None and name.endswith("_source"):
            decision = _decision("PROVENANCE", "technical", "generic.source", "Source provenance")
        if decision is None and name.endswith(("_evaluable", "_available")):
            decision = _decision("CONTEXT", "clinical_context", "generic.availability", "Availability/evaluability context")
        if decision is None and name in {"integration_version", "integration_run_date"}:
            decision = _decision("REGISTRY_METADATA", "integration", "contract.metadata", "Dataset-level metadata, not row data")
        if decision is None:
            decision = _decision("UNCLASSIFIED", "unknown", "contract.fail_closed", "No approved semantic rule")

    role = str(decision["role"])
    assert role in ROLES
    series = frame[name]
    n_nonmissing = int(series.notna().sum())
    n_unique = int(series.dropna().nunique())
    public = derive_public_name(source, str(decision["family"]), name, role)
    return ColumnClassification(
        variable=name, source=source, family=str(decision["family"]), role=role,
        destination=ROLE_DESTINATION[role],
        canonical_variable=decision.get("canonical_variable") or (public if role not in {"DEPRECATED_ALIAS", "LEGACY", "UNCLASSIFIED"} else None),
        alias_of=decision.get("alias_of"), classification_rule=str(decision["classification_rule"]),
        classification_reason=str(decision["classification_reason"]), dtype=str(series.dtype),
        n_nonmissing=n_nonmissing, pct_nonmissing=(100.0 * n_nonmissing / len(frame) if len(frame) else 0.0),
        n_unique=n_unique, paired_variable=decision.get("paired_variable"),
        included_in_analytic=role in {"STRUCTURAL", "ANALYTIC"}, included_in_context=role == "CONTEXT",
        producer_script=PRODUCER_SCRIPTS[source], original_variable=name,
        canonical_concept=public, clinical_domain=public.split("__", 1)[0] if "__" in public else "structure",
        public_variable=public, temporal_scope=_temporal_scope(str(decision["family"]), name),
    )


def build_variable_registry(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    spine_columns = set(sources["clinical_spine"].columns)
    rows = [
        asdict(
            classify_column(
                source,
                column,
                frame,
                spine_columns=spine_columns,
            )
        )
        for source, frame in sources.items()
        for column in frame.columns
    ]
    registry = pd.DataFrame(rows)
    if "ids__interval_name" not in sources["clinical_spine"]:
        placeholder = sources["clinical_spine"].copy()
        placeholder["ids__interval_name"] = pd.Series(pd.NA, index=placeholder.index, dtype="string")
        missing = asdict(classify_column("clinical_spine", "ids__interval_name", placeholder,
                                         spine_columns=set(placeholder.columns)))
        missing.update(present_in_input=False, included_in_analytic=False,
                       notes="Optional upstream field absent; no interval was inferred from dates.")
        registry = pd.concat([registry, pd.DataFrame([missing])], ignore_index=True)
    if registry.empty or registry.groupby(["source", "variable"]).size().gt(1).any():
        raise AssertionError("registry must contain exactly one classification per source column")
    return registry
