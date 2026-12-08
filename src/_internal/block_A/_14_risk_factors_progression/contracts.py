"""Analysis contracts and shared definitions."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import pandas as pd
from src._internal.block_A import _13_disease_activity_progression as step13


ESSDAI, TIME, DOMAINS = step13.ESSDAI, step13.TIME, step13.DOMAINS
STEM = "14_risk_factors_progression"
LOG = logging.getLogger(STEM)
KEYS = ["patient_id", "clinical_episode_id"]
MIN_PATIENTS_MODEL = 20
MIN_REPEATED_PATIENTS = 10
MIN_EVENTS_COX = 10
MIN_EXPOSED = MIN_UNEXPOSED = 5
MIN_EXPOSED_EVENTS = 3
MIN_DOMAIN_EVENTS = 10
MIN_CROSS_EXPOSED_EVENTS = 5
MIN_INTERVALS = 20
MIN_PREDICTOR_VARIATION = 2
EVENTS_PER_PARAMETER = 5
SINGULAR_TOL = step13.SINGULAR_TOL
RANDOM_SEED = 20261007
ADJUSTMENT_RULE_VERSION = "hierarchical-v1"
COMPOSITION_RULE_VERSION = "concordant-complete-panel-from-to-v2"
COMPOSITION_AUDIT_RULE_VERSION = COMPOSITION_RULE_VERSION
DURATION_RULE_VERSION = "verified-step11-baseline-duration-v1"
COMPOSITION_TOLERANCE = 1e-8
LEAVE_SOURCE_SENSITIVITY = "leave_source_domain_outcome"
HYPOTHESIS_RULE_VERSION = "canonical-construct-v1"
FDR_RULE_VERSION = "outcome-wide-v1"
ADJUSTMENT_LEVELS = ("full", "reduced_A", "reduced_B", "minimal")
ADJUSTMENT_SELECTION_RULE = "first supported estimable level: Full > Reduced A > Reduced B > Minimal, before fitting"
EVENT_NOTE = step13.EVENT_NOTE
TV_NOTE = ("Piecewise-exponential Poisson GEE with log(interval_years) offset, "
           "patient-clustered robust variance and prespecified time bands; "
           "selected because clustered start-stop Cox variance is unavailable.")
MAIN_DOMAINS = {"glandular", "articular", "pulmonary", "renal", "pns", "cns",
                "hematologic", "lymphadenopathy"}
DOMAIN_LABELS = {**step13.DOMAIN_LABELS,
    "pns": "Peripheral nervous system", "cns": "Central nervous system"}
TABLES = ("predictor_registry", "predictor_feasibility", "baseline_essdai_trajectory_models",
    "baseline_ge5_cox_models", "baseline_high_activity_models", "baseline_new_domain_models",
    "timevarying_essdai_models", "timevarying_ge5_models", "timevarying_new_domain_models",
    "cross_domain_support", "cross_domain_models", "sensitivity_models",
    "model_interpretation_summary")
QC_TABLES = ("structural_qc", "predictor_availability", "baseline_model_attrition",
    "interval_model_attrition", "temporal_leakage_qc", "domain_riskset_qc",
    "model_qc", "multiple_testing_qc", "predictor_redundancy_qc",
    "outcome_wide_fdr_qc", "domain_composition_qc", "adjustment_selection_qc",
    "domain_composition_audit_summary", "domain_composition_discrepancy_distribution",
    "cox_failure_diagnostics", "run_comparison_summary")


@dataclass(frozen=True)
class PredictorSpec:
    name: str
    label: str
    family: str
    variable_type: str
    baseline_column: str | None
    time_varying_column: str | None
    evaluability_column: str | None = None
    direction: str | None = None
    transform: str = "none"
    primary_role: str = "primary"
    notes: str = ""
    hypothesis_group_id: str = ""
    primary_canonical: bool = True
    alternative_to: str = ""
    analysis_role: str = "primary"
    redundancy_evidence: str = ""
    fdr_eligibility: bool = True
    source_definition: str = "canonical upstream predictor"


@dataclass
class ModelTask:
    spec: PredictorSpec
    data: pd.DataFrame
    analysis_type: str
    outcome: str
    kind: str
    sensitivity: str = "none"
    omit_baseline_essdai: bool = False
    support_exclusion: str = ""
    minimum_exposed_events: int = MIN_EXPOSED_EVENTS
    state_covariate: str = "from_essdai"
    fixed_adjustment_level: str = ""
    extra_covariates: tuple = ()
    comparison_role: str = ""
