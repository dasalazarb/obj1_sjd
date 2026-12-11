#!/usr/bin/env python3
"""Earlier clinical information associated with subsequent SjD progression.

Analysis consumer of Steps 10/11/13; no raw-data phenotyping or imputation.
Event times are first observed positive assessments, not biological onset times.
Time-updated event inference uses piecewise-exponential Poisson GEE: lifelines'
CoxTimeVaryingFitter does not implement reliable patient-clustered robust variance.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.metadata
import importlib.util
import json
import logging
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.regression.mixed_linear_model import MixedLM

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import common  # noqa: E402
from config import CHANGE_THRESHOLDS, ESSDAI_DOMAIN_WEIGHTS  # noqa: E402

# Import the canonical definitions and fit validators, never a private copy.
_spec = importlib.util.spec_from_file_location(
    "risk_progression_step13", Path(__file__).with_name("13_disease_activity_progression.py"))
step13 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step13)
from src._internal.block_A._14_risk_factors_progression.analysis_tasks import (
    add_treatment_sensitivities,
    apply_fdr_by_family,
    apply_outcome_wide_fdr,
    build_analysis_tasks,
    build_cross_domain_support,
    fit_cross_domain_models,
    treatment_adjustment_decision,
)
from src._internal.block_A._14_risk_factors_progression.composition import (
    build_leave_source_domain_qc,
    canonical_domain_weights,
    composition_discordance_summary,
    composition_episode_audit,
    composition_snapshot,
    derive_domain_composition_side,
    derive_other_domain_adjustments,
)
from src._internal.block_A._14_risk_factors_progression.contracts import (
    ADJUSTMENT_LEVELS,
    ADJUSTMENT_RULE_VERSION,
    ADJUSTMENT_SELECTION_RULE,
    COMPOSITION_AUDIT_RULE_VERSION,
    COMPOSITION_RULE_VERSION,
    COMPOSITION_TOLERANCE,
    DOMAIN_LABELS,
    DOMAINS,
    DURATION_RULE_VERSION,
    ESSDAI,
    EVENT_NOTE,
    EVENTS_PER_PARAMETER,
    FDR_RULE_VERSION,
    HYPOTHESIS_RULE_VERSION,
    KEYS,
    LEAVE_SOURCE_SENSITIVITY,
    LOG,
    MAIN_DOMAINS,
    MIN_CROSS_EXPOSED_EVENTS,
    MIN_DOMAIN_EVENTS,
    MIN_EVENTS_COX,
    MIN_EXPOSED,
    MIN_EXPOSED_EVENTS,
    MIN_INTERVALS,
    MIN_PATIENTS_MODEL,
    MIN_PREDICTOR_VARIATION,
    MIN_REPEATED_PATIENTS,
    MIN_UNEXPOSED,
    ModelTask,
    PredictorSpec,
    QC_TABLES,
    RANDOM_SEED,
    SINGULAR_TOL,
    STEM,
    TABLES,
    TIME,
    TV_NOTE,
)
from src._internal.block_A._14_risk_factors_progression.datasets import (
    attach_episode_context,
    build_baseline_analysis_dataset,
    build_domain_risk_sets,
    build_lagged_interval_dataset,
    build_worsening_sensitivity_risk_set,
    INTERVAL_COLUMNS,
    read_table,
    RISK_COLUMNS,
    validate_inputs,
)
from src._internal.block_A._14_risk_factors_progression.figures import (
    plot_baseline_forest,
    plot_cross_domain_heatmap,
    _plot_forest,
    plot_slope_forest,
    plot_timevarying_forest,
)
from src._internal.block_A._14_risk_factors_progression.model_design import (
    build_cox_design_diagnostics,
    _check_support,
    _design_formula,
    _family,
    _json_safe,
    prepare_model,
    _scaled_values,
    _support_counts,
)
from src._internal.block_A._14_risk_factors_progression.models import (
    _attempt_statistics,
    _extract_fit,
    fit_baseline_cox_model,
    fit_baseline_essdai_model,
    _fit_gee,
    fit_lagged_essdai_model,
    fit_task,
    fit_timevarying_event_model,
    result_template,
)
from src._internal.block_A._14_risk_factors_progression.predictors import (
    build_predictor_availability,
    build_predictor_registry,
    domain_values,
    duration_source_report,
    _evaluation_columns,
    predictor_values,
    resolve_predictors,
)
from src._internal.block_A._14_risk_factors_progression.provenance import (
    build_analysis_metadata,
    CODE_SUFFIXES,
    FINGERPRINT_EXCLUDED,
    runtime_code_fingerprint,
    scientific_code_path,
    sha256_file,
    write_closure_summary,
    _write_csv,
    write_output_manifest,
)
from src._internal.block_A._14_risk_factors_progression.qc import (
    build_adjustment_selection_qc,
    build_attrition_tables,
    build_domain_sensitivity_comparison,
    build_model_qc,
    predictor_redundancy_qc,
    run_temporal_leakage_qc,
)
from src._internal.block_A._14_risk_factors_progression.run_comparison import (
    build_run_comparison,
    load_run_reference,
    write_run_comparison,
)


def output_directories(root):
    root = Path(root)
    return {"tables": root/"outputs/tables/block_A"/STEM,
            "figures": root/"outputs/figures/block_A"/STEM,
            "qc": root/"outputs/qc/block_A"/STEM,
            "logs": root/"outputs/logs/block_A"/STEM,
            "analytic": root/"data/analytic/blockA"/STEM}


def parse_args(argv=None):
    # Running the entrypoint with no arguments selects the reviewed inclusive
    # ESSDAI-index extension. Explicit legacy/audit modes remain available.
    invoked_without_flags = len(sys.argv[1:] if argv is None else argv) == 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrated", type=common.resolve_effective_longitudinal_input,
                        default=str(common.EFFECTIVE_LONGITUDINAL_PARQUET))
    parser.add_argument("--baseline", type=Path, default=common.INTEGRATED_BASELINE_PARQUET)
    parser.add_argument("--context", type=Path, default=None,
                        help="Step 10 context companion (default: beside --integrated, if present)")
    parser.add_argument("--variable-registry", type=Path, default=None,
                        help="Step 10 10_variable_registry.csv (default: beside --integrated)")
    parser.add_argument("--input-origin", choices=("canonical", "synthetic_validation"), default="canonical",
                        help="Synthetic validation runs can never receive real-cohort closure PASS")
    parser.add_argument("--progression", type=Path, default=common.DISEASE_ACTIVITY_PROGRESSION_PARQUET,
                        help="Optional Step 13 episode product; definitions always imported from Step 13")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--minimum-events", type=int, default=MIN_EVENTS_COX)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--explainwhy-audit-only", action="store_true",
                        help="Write isolated explain-why availability/feasibility QC; never fit models")
    parser.add_argument("--explainwhy-inclusive-main", action="store_true",
                        help="Inclusive ESSDAI-index v2 family (also the no-arguments default)")
    parser.add_argument("--no-prior-result-comparison", action="store_true",
                        help="Inclusive V2 only: omit prior-result reads and snapshots")
    parser.add_argument("--historical-main", action="store_true",
                        help="Run the original Step 14 analysis instead of the no-arguments inclusive default")
    parser.add_argument("--patterns-v2", type=Path, help="Explicit v2 eligible patient Parquet")
    parser.add_argument("--selected-dates-v2", type=Path, help="Explicit v2 selected-date Parquet")
    parser.add_argument("--eligibility-v2", type=Path, help="Explicit complete v2 eligibility Parquet")
    parser.add_argument("--pattern-manifest-v2", type=Path, help="Explicit v2 producer manifest")
    parser.add_argument("--legacy-endpoints", type=Path, help="Step 13 original patient delta endpoints for bridge QC")
    parser.add_argument("--lab-max-age-days", type=int, nargs="*", default=[],
                        help="Prespecified nonnegative index-lab age windows for sensitivity only; primary is same-date")
    args = parser.parse_args(argv)
    if invoked_without_flags:
        args.explainwhy_inclusive_main = True
    if sum(bool(x) for x in (args.explainwhy_inclusive_main, args.explainwhy_audit_only,
                             args.historical_main)) > 1:
        parser.error("inclusive-main, audit-only, and historical-main are mutually exclusive")
    if args.no_prior_result_comparison and not args.explainwhy_inclusive_main:
        parser.error("--no-prior-result-comparison requires --explainwhy-inclusive-main")
    if args.explainwhy_inclusive_main:
        # Resolve the Step 10 sidecars and v2 producer artifacts. These
        # defaults only apply to the inclusive mode; historical CLI behavior
        # and explicitly supplied locations are not modified.
        step13_v2_dir = ROOT / "data/analytic/blockA/13_disease_activity_progression"
        step13_v2_qc = ROOT / "outputs/qc/block_A/13_disease_activity_progression"
        if args.context is None:
            args.context = common.step10_sidecar_base(args.integrated).with_name("10_integrated_longitudinal_context.parquet")
        if args.variable_registry is None:
            args.variable_registry = common.step10_sidecar_base(args.integrated).with_name("10_variable_registry.csv")
        for name, default in (
            ("patterns_v2", step13_v2_dir / "13_essdai_patient_observed_patterns_v2.parquet"),
            ("selected_dates_v2", step13_v2_dir / "13_essdai_pattern_selected_dates_v2.parquet"),
            ("eligibility_v2", step13_v2_dir / "13_essdai_pattern_patient_eligibility_v2.parquet"),
            ("pattern_manifest_v2", step13_v2_qc / "13_essdai_observed_pattern_manifest_v2.json"),
            ("legacy_endpoints", step13_v2_dir / "13_essdai_patient_delta_endpoints.parquet"),
        ):
            if getattr(args, name) is None:
                setattr(args, name, default)
    if any(days < 0 for days in args.lab_max_age_days) or len(set(args.lab_max_age_days)) != len(args.lab_max_age_days):
        parser.error("lab age windows must be distinct nonnegative days")
    if args.minimum_events < MIN_EVENTS_COX:
        parser.error(f"--minimum-events must be >= {MIN_EVENTS_COX}; safeguards cannot be lowered")
    return args


def main(args=None):
    args = args or parse_args()
    if getattr(args, "explainwhy_inclusive_main", False):
        from src._internal.block_A._14_risk_factors_progression.explainwhy_inclusive_run import run_inclusive
        return run_inclusive(args, sys.modules[__name__])
    if getattr(args, "explainwhy_audit_only", False):
        from src._internal.block_A._14_risk_factors_progression.explainwhy_feasibility import run_feasibility_audit
        decisions = run_feasibility_audit(args, sys.modules[__name__])
        print(decisions.to_string(index=False))
        if decisions.loc[decisions.gate.eq("G0"), "status"].eq("BLOCKED").any():
            raise SystemExit(2)
        return
    if args.minimum_events < MIN_EVENTS_COX:
        raise ValueError(f"minimum_events cannot be below {MIN_EVENTS_COX}")
    from src.studies.graph._pipeline import stage_outputs

    destinations = output_directories(args.output_root)
    if args.dry_run:
        destinations = {key: directory / "preflight" for key, directory in destinations.items()
                        if key in ("qc", "logs")}

    def owns_output(_, name):
        return name.startswith("14_")

    with stage_outputs(destinations, owns_output,
                       failure=("qc", "14_publication_failure.json"),
                       completion=destinations["qc"] / "14_output_manifest.csv") as dirs:
        if not args.overwrite and any(
                path.is_file() and owns_output(key, path.name)
                and path.name != "14_publication_failure.json"
                for key, directory in destinations.items() for path in directory.iterdir()):
            raise FileExistsError("Step 14 outputs exist; use --overwrite to replace them")
        reference = load_run_reference(destinations)
        if reference["status"] == "reference_unavailable":
            previous = output_directories(args.output_root)
            if args.dry_run:
                reference = load_run_reference(previous)
            if reference["status"] == "reference_unavailable":
                root = Path(args.output_root)
                reference = load_run_reference({
                    "qc": root / "outputs/qc/blockA" / STEM,
                    "tables": root / "outputs/tables/blockA" / STEM,
                })
        _run_analysis(args, dirs, destinations, reference)


def _run_analysis(args, dirs, destinations, reference):
    handler = logging.FileHandler(dirs["logs"]/"14_risk_factors_progression.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.setLevel(logging.INFO)
    LOG.addHandler(handler)
    try:
        sidecar_base = common.step10_sidecar_base(args.integrated)
        context_path = getattr(args, "context", None) or sidecar_base.with_name("10_integrated_longitudinal_context.parquet")
        explicit_registry = getattr(args, "variable_registry", None)
        variable_registry_path = explicit_registry or sidecar_base.with_name("10_variable_registry.csv")
        metadata_args = argparse.Namespace(**vars(args))
        metadata_args.variable_registry = variable_registry_path
        metadata = build_analysis_metadata(metadata_args, context_path,
            bool(args.progression and Path(args.progression).exists()), args.dry_run)
        (dirs["qc"]/"14_analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        LOG.info("Input paths integrated=%s baseline=%s progression=%s", args.integrated, args.baseline, args.progression)
        missing = [str(path) for path in (args.integrated, args.baseline) if not Path(path).is_file()]
        if missing:
            metadata = build_analysis_metadata(metadata_args, context_path, False, args.dry_run)
            metadata["missing_canonical_inputs"] = missing
            metadata["treatment_adjustment"] = {"status": "not_audited", "reason": "canonical inputs unavailable"}
            write_closure_summary(metadata, dirs, pending=["Required canonical inputs unavailable: " + "; ".join(missing)])
            (dirs["qc"]/"14_analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            _write_csv(pd.DataFrame([{"check": "canonical_inputs_available", "status": "fail", "detail": "; ".join(missing)}]), dirs["qc"]/"14_structural_qc.csv")
            write_output_manifest(dirs, args.output_root, destinations)
            raise FileNotFoundError("Required canonical inputs unavailable: " + "; ".join(missing))
        integrated, baseline = read_table(args.integrated), read_table(args.baseline)
        progression = read_table(args.progression) if args.progression and Path(args.progression).exists() else None
        if progression is None:
            LOG.info("Step 13 product absent; reuse imported canonical Step 13 definitions directly")
        try:
            if Path(context_path).exists():
                LOG.info("Step 10 context metadata: %s", context_path)
                integrated, baseline = attach_episode_context(integrated, baseline, read_table(context_path))
            elif getattr(args, "context", None):
                raise ValueError(f"Explicit Step 10 context path does not exist: {context_path}")
            else:
                LOG.info("No context companion; use embedded metadata, exclude labs with no as-of timing evidence")
            df, baseline = validate_inputs(integrated, baseline, progression)
        except (ValueError, KeyError) as exc:
            _write_csv(pd.DataFrame([{"check": "input_contract", "status": "fail", "detail": str(exc)}]), dirs["qc"]/"14_structural_qc.csv")
            raise
        # Full canonical keys were validated above, including the Step 13 product.
        # Risk sets and lagged intervals must begin at the official baseline.
        n_prebaseline = int(df[TIME].lt(0).sum())
        df = df.loc[~df[TIME].lt(0).fillna(False)].copy()
        metadata["n_prebaseline_episodes_excluded_from_risk_analysis"] = n_prebaseline
        if n_prebaseline:
            LOG.warning("Excluded %d pre-baseline episodes from risk analysis only", n_prebaseline)
        LOG.info("Input rows=%s patients=%s baseline rows=%s", len(df), df.patient_id.nunique(), len(baseline))
        registry = resolve_predictors(build_predictor_registry(), baseline, df)
        if explicit_registry and not variable_registry_path.exists():
            raise ValueError(f"Explicit variable registry does not exist: {variable_registry_path}")
        variable_registry = pd.read_csv(variable_registry_path) if variable_registry_path.exists() else None
        treatment_qc, treatment_metadata, treatment_exposures = treatment_adjustment_decision(
            {"integrated": df, "baseline": baseline}, variable_registry)
        _write_csv(treatment_qc, dirs["qc"]/"14_treatment_adjustment_decision.csv")
        availability = build_predictor_availability(baseline, df, registry)
        _write_csv(availability, dirs["qc"]/"14_predictor_availability.csv")
        LOG.info("Resolved predictors baseline=%s timevarying=%s", sum(s.baseline_column is not None for s in registry), sum(s.time_varying_column is not None for s in registry))
        LOG.info("Missing predictors: %s", availability.loc[~availability.available, ["name", "analysis_type"]].to_dict("records"))
        base = build_baseline_analysis_dataset(baseline, registry)
        intervals = build_lagged_interval_dataset(df, base, registry)
        _write_csv(pd.DataFrame(intervals.attrs["domain_composition_qc"]), dirs["qc"]/"14_domain_composition_qc.csv")
        episode_audit = composition_episode_audit(df, registry, variable_registry)
        _write_csv(episode_audit.loc[episode_audit.composition_category.eq("complete_panel_discordant")],
                   dirs["qc"]/"14_domain_composition_discordant_episodes.csv")
        _write_csv(composition_discordance_summary(episode_audit), dirs["qc"]/"14_domain_composition_discordance_summary.csv")
        discrepancy_distribution = episode_audit.loc[episode_audit.complete_domain_panel & episode_audit.essdai_total.notna()]
        _write_csv(discrepancy_distribution.groupby("total_minus_reconstructed", dropna=False).size().rename("n_episodes").reset_index(),
                   dirs["qc"]/"14_domain_composition_discrepancy_distribution.csv")
        _write_csv(episode_audit.groupby("composition_category", dropna=False).size().rename("n_episodes").reset_index(),
                   dirs["qc"]/"14_domain_composition_audit_summary.csv")
        _write_csv(build_leave_source_domain_qc(intervals), dirs["qc"]/"14_leave_source_domain_outcome_qc.csv")
        domains = build_domain_risk_sets(df, base)
        leakage = run_temporal_leakage_qc(df, base, intervals, domains, registry, hard_fail=False)
        _write_csv(leakage, dirs["qc"]/"14_temporal_leakage_qc.csv")
        if leakage.status.eq("violation").any():
            raise ValueError("Structural temporal leakage detected; inspect 14_temporal_leakage_qc.csv")
        _write_csv(pd.DataFrame([{"check": c, "status": "pass", "n_rows": len(df), "n_patients": len(base)} for c in (
            "unique_patient_episode_keys", "official_baseline_agreement", "monotonic_canonical_dates",
            "nonnegative_followup", "essdai_and_domain_ranges", "progression_key_agreement" if progression is not None else "step13_definitions_imported")]),
            dirs["qc"]/"14_structural_qc.csv")
        domain_qc = []
        for d in ["any_new_domain", *DOMAINS]:
            risk = domains.loc[domains.target_domain.eq(d)]
            domain_qc.append({"target_domain": d, "n_at_risk": len(risk), "n_events": int(risk.event.sum()),
                "n_baseline_inactive": int(base["eligible_any_new_domain" if d == "any_new_domain" else "eligible_new_"+d].sum()),
                "n_without_evaluable_followup": int(base["eligible_any_new_domain" if d == "any_new_domain" else "eligible_new_"+d].sum())-len(risk),
                "censoring_rule": "last evaluable target assessment; any_new requires all baseline-inactive domains evaluable for negative censoring",
                "status": "pass"})
        _write_csv(pd.DataFrame(domain_qc), dirs["qc"]/"14_domain_riskset_qc.csv")
        _write_csv(predictor_redundancy_qc(base, registry), dirs["qc"]/"14_predictor_redundancy_qc.csv")
        tasks = build_analysis_tasks(df, base, intervals, domains, registry)
        tasks = add_treatment_sensitivities(tasks, df, baseline, treatment_exposures)
        prepared = [(task, *prepare_model(task, len(base), args.minimum_events)) for task in tasks]
        availability = build_predictor_availability(baseline, df, registry, intervals, prepared)
        _write_csv(availability, dirs["qc"]/"14_predictor_availability.csv")
        feasibility = pd.DataFrame([{**result_template(task, meta), "n_total_patients": len(base),
            "n_predictor_available": meta["n_with_predictor_available"],
            "pct_predictor_available": 100*meta["n_with_predictor_available"]/len(base) if len(base) else np.nan,
            "n_predictor_positive": meta["n_exposed"], "n_predictor_negative": meta["n_unexposed"]}
            for task, _, meta in prepared])
        support = build_cross_domain_support(tasks, len(base), args.minimum_events)
        _write_csv(build_adjustment_selection_qc(feasibility), dirs["qc"]/"14_adjustment_selection_qc.csv")
        metadata = build_analysis_metadata(metadata_args, context_path, progression is not None, args.dry_run)
        metadata["structural_qc_status"] = "pass"
        metadata["temporal_leakage_status"] = "0 violations"
        metadata["treatment_adjustment"] = treatment_metadata
        duration_n = int(base.pred__duration.notna().sum())
        metadata["disease_duration_decision"] = {"duration_source_status": "available" if duration_n else "not_available",
            "duration_n_available": duration_n,
            "duration_exclusion_reason": "" if duration_n else "no_verified_canonical_diagnosis_date",
            "action": "do not derive from follow-up; preserve age/sex when supported"}
        from_keys = intervals[["patient_id", "from_clinical_episode_id"]].rename(columns={"from_clinical_episode_id": "clinical_episode_id"})
        from_audit = episode_audit.merge(from_keys, on=KEYS, how="inner", validate="one_to_one")
        metadata["composition_snapshot"] = composition_snapshot(from_audit)
        metadata["all_episode_composition_snapshot"] = composition_snapshot(episode_audit)
        metadata["composition_discordance_decision"] = {"status": "source_provenance_inconsistency",
            "upstream_fix_applied": False, "reason": "total directly recorded by Pop producer; domains independently recoded by overlap producer; no row-level evidence establishes an upstream bug",
            "action": "preserve inputs; restrict composition sensitivities to complete concordant panels"}
        metadata["selected_adjustment_level_counts"] = feasibility.selected_adjustment_level.value_counts().to_dict()
        metadata["n_baseline_patients"], metadata["n_episodes"] = len(base), len(df)
        metadata["n_unique_complete_panel_discordant"] = int(intervals.from_composition_complete_panel_discordant.sum())
        metadata["n_articular_negative_subtractions"] = int(intervals.from_essdai.lt(intervals.from_domain_weighted_contribution_raw_articular).sum())
        metadata["model_row_semantics"] = "one selected row per planned hypothesis; counts in unsupported/failed rows are pre-fit, not fitted N"
        metadata["attempt_row_semantics"] = "one row per attempted estimator; matched-comparison attempts labeled separately"
        if args.dry_run:
            write_closure_summary(metadata, dirs)
            (dirs["qc"]/"14_analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            _write_csv(feasibility, dirs["qc"]/"14_dry_run_feasibility.csv")
            print(feasibility[["analysis_type", "predictor", "outcome", "sensitivity", "supported_for_model", "support_reason"]].to_string(index=False))
            print(f"Dry run: {len(tasks)} planned associations; {int(feasibility.supported_for_model.sum())} supported. No models fitted.")
            LOG.info("Dry-run validated contracts and feasibility; no inferential outputs written")
            write_run_comparison(reference, metadata, feasibility, dirs["qc"])
            write_output_manifest(dirs, args.output_root, destinations)
            return
        attempts = []
        results = pd.DataFrame([fit_task(task, data, meta, attempts) for task, data, meta in prepared])
        results, fdr_qc = apply_fdr_by_family(results)
        results, outcome_fdr_qc = apply_outcome_wide_fdr(results)
        comparison = build_domain_sensitivity_comparison(results)
        _write_csv(comparison, dirs["tables"]/"14_domain_sensitivity_comparison.csv")
        _write_csv(results.loc[results.sensitivity.eq(LEAVE_SOURCE_SENSITIVITY)], dirs["tables"]/"14_leave_source_domain_outcome_models.csv")
        primary = results.loc[results.sensitivity.eq("none")]
        tables = {
            "predictor_registry": pd.DataFrame([{**asdict(s),
                **(duration_source_report(baseline, registry) if s.name == "duration" else {}),
                "requested_baseline_column": original.baseline_column,
                "requested_time_varying_column": original.time_varying_column}
                for s, original in zip(registry, build_predictor_registry())]),
            "predictor_feasibility": feasibility,
            "cross_domain_support": support,
            "sensitivity_models": results.loc[~results.sensitivity.eq("none")],
            "model_interpretation_summary": results}
        for name, analysis, kind in (
            ("baseline_essdai_trajectory_models", "baseline", "essdai_slope"),
            ("baseline_ge5_cox_models", "baseline", "essdai_ge5"),
            ("baseline_high_activity_models", "baseline", "high_activity"),
            ("timevarying_essdai_models", "timevarying", "subsequent_essdai"),
            ("timevarying_ge5_models", "timevarying", "essdai_ge5")):
            tables[name] = primary.loc[primary.analysis_type.eq(analysis) & primary.outcome.eq(kind)]
        for name, analysis in (("baseline_new_domain_models", "baseline"), ("timevarying_new_domain_models", "timevarying")):
            tables[name] = primary.loc[primary.analysis_type.eq(analysis) & primary.outcome.str.startswith("new_domain_")]
        tables["cross_domain_models"] = primary.loc[primary.analysis_type.eq("cross_domain")]
        for name in TABLES:
            _write_csv(tables[name], dirs["tables"]/f"14_{name}.csv")
        baseline_attrition, interval_attrition = build_attrition_tables(results)
        _write_csv(baseline_attrition, dirs["qc"]/"14_baseline_model_attrition.csv")
        _write_csv(interval_attrition, dirs["qc"]/"14_interval_model_attrition.csv")
        _write_csv(build_model_qc(results, attempts), dirs["qc"]/"14_model_qc.csv")
        cox_attempts = [{**row, "cox_hypothesis_id": ":".join(str(row[c]) for c in (
            "analysis_type", "predictor", "outcome", "sensitivity", "transform"))}
            for row in attempts if row["model_attempted"] == "Cox proportional hazards"]
        cox_columns = list(dict.fromkeys(["cox_hypothesis_id", "cox_failure_reason", "cox_exception_type", "cox_warning_types",
            "cox_warning_messages", "attempt_scope", "formula", "selected_adjustment_level", "n_patients", "n_events",
            "model_status", "selected", "valid_for_inference"] + [column for row in cox_attempts for column in row]))
        _write_csv(pd.DataFrame(cox_attempts, columns=cox_columns), dirs["qc"]/"14_cox_failure_diagnostics.csv")
        _write_csv(fdr_qc, dirs["qc"]/"14_multiple_testing_qc.csv")
        _write_csv(outcome_fdr_qc, dirs["qc"]/"14_outcome_wide_fdr_qc.csv")
        for frame, name in ((base, "baseline_predictor_dataset"), (intervals, "lagged_interval_dataset"),
                            (domains, "domain_incidence_risk_set")):
            frame.to_parquet(dirs["analytic"]/f"14_{name}.parquet", index=False)
        # Remove a stale optional heatmap when rerunning with less support.
        heatmap = dirs["figures"]/"14_cross_domain_heatmap.pdf"
        if heatmap.exists():
            heatmap.unlink()
        plot_baseline_forest(tables["baseline_ge5_cox_models"], dirs["figures"])
        plot_slope_forest(tables["baseline_essdai_trajectory_models"], dirs["figures"])
        plot_timevarying_forest(tables["timevarying_ge5_models"], dirs["figures"])
        plot_cross_domain_heatmap(tables["cross_domain_models"], dirs["figures"])
        trajectories = results.loc[results.analysis_type.eq("baseline") & results.outcome.eq("essdai_slope") & results.sensitivity.eq("none")]
        metadata["trajectory_estimators_used"] = trajectories.model_used.value_counts().to_dict()
        metadata["n_supported_primary_trajectories"] = int(trajectories.supported_for_model.sum())
        metadata["n_primary_trajectory_fallbacks"] = int(trajectories.fallback_used.sum())
        canonical_primary = results.loc[results.sensitivity.eq("none") & results.primary_canonical & results.fdr_eligibility]
        metadata["primary_snapshot"] = {"n_valid_primary": int(canonical_primary.valid_for_inference.sum()),
            "n_failed_primary_cox": int((canonical_primary.model_status.eq("failed") & canonical_primary.effect_measure.eq("HR")).sum()),
            "n_primary_family_q_below_005": int(canonical_primary.q_value_family.lt(.05).sum()),
            "n_primary_outcome_wide_q_below_005": int(canonical_primary.q_value_outcome_wide.lt(.05).sum())}
        metadata["leave_source_domain_outcome_snapshot"] = {"n_planned": int(results.sensitivity.eq(LEAVE_SOURCE_SENSITIVITY).sum()),
            "n_valid": int((results.sensitivity.eq(LEAVE_SOURCE_SENSITIVITY) & results.valid_for_inference).sum())}
        write_closure_summary(metadata, dirs, comparison)
        (dirs["qc"]/"14_analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        LOG.info("Completed: %s valid of %s associations, %s fallbacks", int(results.valid_for_inference.sum()), len(results), int(results.fallback_used.sum()))
        LOG.info("Output paths: %s", {k: str(v) for k, v in destinations.items()})
        write_run_comparison(reference, metadata, results, dirs["qc"])
        write_output_manifest(dirs, args.output_root, destinations)
        print("ORDER TO REVIEW PRIMARY OBJECTIVE 3 OUTPUTS\n"
              "1. Structural / temporal leakage QC\n2. Predictor registry and availability\n"
              "3. Predictor feasibility\n4. Baseline ESSDAI trajectory associations\n"
              "5. Baseline progression-to-ESSDAI>=5 associations\n6. Baseline new-domain associations\n"
              "7. Time-varying lagged ESSDAI associations\n8. Time-varying event associations\n"
              "9. Cross-domain support and models\n10. Sensitivity analyses\n"
              "11. Model QC / FDR / interpretation summary")
    finally:
        LOG.removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    main()
