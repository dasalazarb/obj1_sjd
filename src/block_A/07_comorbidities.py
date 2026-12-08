#!/usr/bin/env python3
"""Section 5: baseline comorbidity burden and longitudinal progression.

This is deliberately a single, auditable analysis entry point.  Canonical
patient/visit timing, Pop classification, and ESSDAI-domain flags are consumed
from upstream artifacts; only the prespecified baseline comorbidity flags are
derived here.  Associations produced by this script are not causal effects.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import common  # noqa: E402

from src._internal.block_A._07_comorbidities.conditions import (
    CONCOMITANT_SAID_CONDITIONS,
    Condition,
    condition_dictionary,
    CONDITION_NAMES,
    iter_analysis_conditions,
    _other_immune,
    OTHER_IMMUNE_MEDIATED_SYSTEMIC_CONDITIONS,
    PAST_MEDICAL_HISTORY_CONDITIONS,
    _pmh,
    PROGRESSION_CONDITION_NAMES,
    PROGRESSION_CONDITION_NAMES_ORDERED,
    PROGRESSION_CONDITIONS,
    PROGRESSION_FAMILIES,
    PROHIBITED_SOURCE_PREFIXES,
    _rheum,
    RHEUMATOLOGIC_ANALYSIS_CONDITIONS,
    RHEUMATOLOGIC_DESCRIPTIVE_CONDITIONS,
    RHEUMATOLOGIC_MANIFESTATIONS,
    RHEUMATOLOGIC_NON_SAID_CONDITIONS,
    _said,
    SUBTYPE_COLS,
)
from src._internal.block_A._07_comorbidities.figures import (
    create_dotplot,
    create_family_plot,
    create_grouped_barplot,
    create_progression_forestplot,
    create_sectioned_comorbidity_plot,
    create_standard_figures,
    FIGURES_DIR,
    _plot_save,
)
from src._internal.block_A._07_comorbidities.inputs import (
    AGE_COL,
    available_columns,
    load_domain_flags,
    load_pop_classification,
    load_selected_raw_columns,
    load_visit_spine,
    normalize_binary_flag,
    parse_age_first_value,
    PATIENT_ID_COL,
    _read_required,
    selected_raw_columns,
    SEX_COL,
    _UNRECOGNIZED,
)
from src._internal.block_A._07_comorbidities.models import (
    apply_fdr,
    finalize_model_metadata,
    fit_cox_model,
    fit_mixed_model,
    _model_qc_row,
    _prepare_formula_data,
)
from src._internal.block_A._07_comorbidities.phenotypes import (
    apply_exposure_definition,
    build_baseline_comorbidity_dataset,
    derive_comorbidity_indicators,
    derive_condition_status,
    nullable_or,
    _source_flag,
)
from src._internal.block_A._07_comorbidities.prevalence import (
    burden_summary,
    calculate_or_and_fisher,
    _monte_carlo_p,
    RANDOM_SEED,
    summarize_confirmed_family,
    summarize_family_by_pop,
    summarize_historical_family,
    summarize_overall_prevalence,
    summarize_prevalence_by_pop,
)
from src._internal.block_A._07_comorbidities.qc import (
    condition_prevalence_qc,
    missingness_table,
    _nonnegative_interval_errors,
    run_qc_checks,
    source_mapping,
    source_qc,
)
from src._internal.block_A._07_comorbidities.risk_sets import (
    ALL_DOMAINS,
    build_longitudinal_essdai_dataset,
    build_new_domain_survival_dataset,
    build_severe5_survival_dataset,
    DOMAIN_EVALUABLE,
    _empty_progression,
    ESSDAI_PRIMARY_COL,
    ORGAN_DOMAINS,
    progression_exposure_column,
    restrict_to_primary_exposure,
    SEVERE_THRESHOLD,
    SPARSE_EXPOSURE_THRESHOLD,
)
SCRIPT_VERSION = "2.1.0"

TABLES_DIR = common.OUTPUTS_DIR / "tables" / "block_A" / "07_comorbidities"
QC_DIR = common.OUTPUTS_DIR / "qc" / "block_A" / "07_comorbidities"
LOG_PATH = common.OUTPUTS_DIR / "logs" / "07_comorbidities" / "07_comorbidities.log"

BASELINE_PATH = common.INTERMEDIATE_DATA_DIR / "07_comorbidities" / "07_comorbidities_baseline_patient.parquet"
LONGITUDINAL_PATH = common.INTERMEDIATE_DATA_DIR / "07_comorbidities" / "07_comorbidities_analysis_longitudinal.parquet"
SEVERE_PATH = common.INTERMEDIATE_DATA_DIR / "07_comorbidities" / "07_comorbidity_severe5_survival.parquet"
NEW_DOMAIN_PATH = common.INTERMEDIATE_DATA_DIR / "07_comorbidities" / "07_comorbidity_new_domain_survival.parquet"
DOMAIN_AUDIT_PATH = common.INTERMEDIATE_DATA_DIR / "07_comorbidities" / "07_comorbidity_new_domain_patient_domain.parquet"

INTERMEDIATE_PATHS = [BASELINE_PATH, LONGITUDINAL_PATH, SEVERE_PATH, NEW_DOMAIN_PATH, DOMAIN_AUDIT_PATH]


ACTIVITY_THRESHOLD_SECTION5 = SEVERE_THRESHOLD
DOMAIN_COLS = ORGAN_DOMAINS
DOMAIN_EVALUABLE_COLS = DOMAIN_EVALUABLE
UNAVAILABLE: dict[str, str] = {}

UPSTREAM = {
    common.CLINICAL_VISIT_SPINE_PARQUET: "src/00_build_visit_spine.py",
    common.POP_LONGITUDINAL_PARQUET: "src/block_A/01_pop_distribution.py",
    common.OVERLAP_LONGITUDINAL_PARQUET: "src/block_A/06_overlap_glandular.py",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=common.SOURCE_EPISODE_SPINE)
    p.add_argument("--rebuild-upstream", action="store_true")
    p.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    p.add_argument("--run-sparse-monte-carlo", action="store_true",
                   help="Opt in to a 10,000-replicate sparse-table global test")
    p.add_argument("--monte-carlo-replicates", type=int, default=10_000)
    p.add_argument("--minimum-events", type=int, default=10)
    return p.parse_args(argv)


def ensure_directories() -> None:
    for path in (FIGURES_DIR, TABLES_DIR, QC_DIR, LOG_PATH.parent, common.INTERMEDIATE_DATA_DIR):
        path.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("07_comorbidities")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.FileHandler(LOG_PATH, mode="w"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def check_upstream_artifacts(input_path: Path, rebuild: bool, logger: logging.Logger) -> dict[str, str]:
    if not input_path.exists():
        raise FileNotFoundError(f"Raw input not found: {input_path}")
    stale_or_missing = [p for p in UPSTREAM if not p.exists() or p.stat().st_mtime < input_path.stat().st_mtime]
    if stale_or_missing and rebuild:
        for artifact in stale_or_missing:
            script = PROJECT_ROOT / UPSTREAM[artifact]
            logger.info("Rebuilding upstream artifact with %s", script)
            if artifact == common.OVERLAP_LONGITUDINAL_PARQUET:
                # The overlap generator predates the repository CLI convention.
                # Execute its main function after replacing its input global so a
                # custom Section 5 input can never be mixed with the default cohort.
                runner = (
                    "import runpy,sys; from pathlib import Path; "
                    "ns=runpy.run_path(sys.argv[1]); "
                    "ns['INPUT_PARQUET']=Path(sys.argv[2]); ns['main']()"
                )
                command = [sys.executable, "-c", runner, str(script), str(input_path)]
            else:
                command = [sys.executable, str(script), "--input", str(input_path)]
            subprocess.run(command, check=True, cwd=PROJECT_ROOT)
    failures = [p for p in UPSTREAM if not p.exists()]
    if failures:
        detail = "; ".join(f"{p} (generated by {UPSTREAM[p]})" for p in failures)
        raise FileNotFoundError(f"Required upstream artifact(s) missing: {detail}. Use --rebuild-upstream to generate them.")
    stale = [p for p in UPSTREAM if p.stat().st_mtime < input_path.stat().st_mtime]
    if stale:
        detail = "; ".join(f"{p} (generated by {UPSTREAM[p]})" for p in stale)
        raise RuntimeError(f"Required upstream artifact(s) are older than raw input: {detail}. Use --rebuild-upstream.")
    return {str(p): datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat() for p in UPSTREAM}


def write_intermediate_dataset(data: pd.DataFrame, parquet_path: Path) -> tuple[Path, Path]:
    """Write an intermediate dataset in both Parquet and review-friendly CSV."""
    csv_path = parquet_path.with_suffix(".csv")
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(parquet_path, index=False)
    data.to_csv(csv_path, index=False)
    return parquet_path, csv_path


def main(argv: Sequence[str] | None = None) -> int:
    args=parse_args(argv); ensure_directories(); logger=setup_logging(); np.random.seed(args.random_seed)
    _UNRECOGNIZED.clear()
    logger.info("[1/7] Loading canonical sources")
    timestamps=check_upstream_artifacts(args.input,args.rebuild_upstream,logger)
    spine=load_visit_spine(); pop=load_pop_classification(); domains=load_domain_flags(); raw=load_selected_raw_columns(args.input)
    logger.info("[2/7] Deriving three separate baseline condition families")
    base,duplicates,n_pipe=build_baseline_comorbidity_dataset(raw,spine,pop); write_intermediate_dataset(base,BASELINE_PATH)
    families=[("past_medical_history",PAST_MEDICAL_HISTORY_CONDITIONS,True),
      ("rheumatologic_comorbidities",RHEUMATOLOGIC_NON_SAID_CONDITIONS,False),
      ("concomitant_said",CONCOMITANT_SAID_CONDITIONS,False),
      ("other_immune_mediated_systemic",OTHER_IMMUNE_MEDIATED_SYSTEMIC_CONDITIONS,False),
      ("sjd_associated_manifestations",RHEUMATOLOGIC_MANIFESTATIONS,False)]
    logger.info("[3/7] Writing separate descriptive outputs")
    produced=[]
    for stem,conditions,historical in families:
        overall=(summarize_historical_family(base,conditions) if historical else summarize_confirmed_family(base,conditions))
        by_pop=summarize_family_by_pop(base,conditions,run_sparse_monte_carlo=args.run_sparse_monte_carlo,
                                       replicates=args.monte_carlo_replicates,seed=args.random_seed)
        op=TABLES_DIR/f"07_{stem}_overall.csv"; bp=TABLES_DIR/f"07_{stem}_by_pop.csv"
        overall.to_csv(op,index=False); by_pop.to_csv(bp,index=False); produced.extend([op,bp])
    all_conditions=list(iter_analysis_conditions())
    overall=pd.concat([summarize_historical_family(base,PAST_MEDICAL_HISTORY_CONDITIONS),
      summarize_confirmed_family(base,[c for c in all_conditions if c.condition_family!="general_medical"])],ignore_index=True)
    overall["n_positive"]=overall.get("n_documented_history").fillna(overall.get("n_positive_any_yes"))
    overall["N"]=overall.get("n_total_patients").fillna(overall.get("N_evaluable"))
    overall["pct"]=100*overall["n_positive"]/overall["N"]
    overall.to_csv(TABLES_DIR/"07_comorbidities_overall.csv",index=False)
    by_pop=summarize_family_by_pop(base,all_conditions,run_sparse_monte_carlo=args.run_sparse_monte_carlo,replicates=args.monte_carlo_replicates,seed=args.random_seed)
    by_pop["fdr_family"]="prevalence_by_pop"; by_pop.to_csv(TABLES_DIR/"07_comorbidities_by_pop.csv",index=False)
    burden_summary(base).to_csv(TABLES_DIR/"07_comorbidity_burden_summary.csv",index=False)
    condition_dictionary().to_csv(TABLES_DIR/"07_comorbidity_condition_dictionary.csv",index=False)
    create_standard_figures(overall,by_pop,burden_summary(base))
    produced.extend([TABLES_DIR/"07_comorbidities_overall.csv",TABLES_DIR/"07_comorbidities_by_pop.csv",TABLES_DIR/"07_comorbidity_burden_summary.csv",TABLES_DIR/"07_comorbidity_condition_dictionary.csv"])
    pmh_section_order = [
        ("Cardiovascular / metabolic", "Cardiovascular/metabolic"),
        ("Respiratory", "Respiratory"), ("Endocrine", "Endocrine"),
        ("Gastrointestinal / hepatobiliary", "Gastrointestinal"),
        ("Neurologic / psychiatric", "Neuropsychiatric"),
        ("Renal / genitourinary", "Genitourinary"),
        ("Dermatologic", "Dermatologic"), ("Malignancy", "Malignancy"),
        ("Chronic infection", "Chronic infection"),
    ]
    pmh_sections = [(label, [c for c in PAST_MEDICAL_HISTORY_CONDITIONS
                             if c.clinical_category == category])
                    for label, category in pmh_section_order]
    pmh_plot = FIGURES_DIR / "07_past_medical_history.pdf"
    create_sectioned_comorbidity_plot(base, pmh_sections, pmh_plot,
                                      "Patients with documented history (%)")
    rheum_sections = [
        ("Rheumatologic Non-SAiD", RHEUMATOLOGIC_NON_SAID_CONDITIONS),
        ("Concomitant SAIDs", CONCOMITANT_SAID_CONDITIONS),
        ("Other immune-mediated/systemic conditions", OTHER_IMMUNE_MEDIATED_SYSTEMIC_CONDITIONS),
        ("Rheumatologic manifestations / associated features", RHEUMATOLOGIC_MANIFESTATIONS),
    ]
    rheum_plot = FIGURES_DIR / "07_rheumatological_comorbidities_all.pdf"
    create_sectioned_comorbidity_plot(base, rheum_sections, rheum_plot,
                                      "Patients exposed at baseline (%)")
    produced.extend([pmh_plot, rheum_plot])
    logger.info("[4/7] Preserving canonical longitudinal outcome datasets")
    long=build_longitudinal_essdai_dataset(raw,spine,pop,domains,base); write_intermediate_dataset(long,LONGITUDINAL_PATH)
    severe=build_severe5_survival_dataset(long,base); write_intermediate_dataset(severe,SEVERE_PATH)
    new_domain,domain_audit=build_new_domain_survival_dataset(long,base); write_intermediate_dataset(new_domain,NEW_DOMAIN_PATH); write_intermediate_dataset(domain_audit,DOMAIN_AUDIT_PATH)
    logger.info("[5/7] Fitting existing progression models by comorbidity family")
    progression_rows: list[dict[str, Any]]=[]; diagnostics: list[dict[str, Any]]=[]
    for condition in PROGRESSION_CONDITIONS:
        rows,diagnostic=fit_mixed_model(long,condition); progression_rows.extend(rows); diagnostics.append(diagnostic)
        row,diagnostic=fit_cox_model(severe,condition,"severe5_event","Progression to ESSDAI >=5",args.minimum_events); progression_rows.append(row); diagnostics.append(diagnostic)
        row,diagnostic=fit_cox_model(new_domain,condition,"new_domain_event","New ESSDAI-domain involvement",args.minimum_events); progression_rows.append(row); diagnostics.append(diagnostic)
    progression=finalize_model_metadata(pd.DataFrame(progression_rows))
    progression["fdr_family"]=progression["outcome"]
    progression["q_value"]=progression.groupby(["outcome","estimand"])["p_value"].transform(apply_fdr)
    progression["fdr_bh_q_value"]=progression["q_value"]
    model_outputs={"Longitudinal ESSDAI trajectory":"07_comorbidity_essdai_longitudinal_models.csv",
      "Progression to ESSDAI >=5":"07_comorbidity_severe5_models.csv",
      "New ESSDAI-domain involvement":"07_comorbidity_new_domain_models.csv"}
    for outcome,name in model_outputs.items():
        progression.loc[progression.outcome.eq(outcome)].to_csv(TABLES_DIR/name,index=False); produced.append(TABLES_DIR/name)
    interpretation = progression.assign(
        fallback_used=progression["model_used"].eq("GEE_fallback"),
        ph_warning=progression["ph_assumption_status"].eq("warning")
    )[["condition", "condition_family", "outcome", "estimand", "n_exposed", "n_events",
       "model_used", "model_status", "estimate", "CI95_low", "CI95_high", "p_value", "q_value",
       "sparse_exposure", "fallback_used", "ph_warning", "primary_interpretation_flag"]]
    interpretation_path = TABLES_DIR / "07_comorbidity_model_interpretation_summary.csv"
    interpretation.to_csv(interpretation_path, index=False); produced.append(interpretation_path)

    for stem, conditions in PROGRESSION_FAMILIES:
        names = {c.name for c in conditions}
        family_results = progression.loc[progression["comorbidity"].isin(names)].copy()
        progression_path=TABLES_DIR/f"07_{stem}_progression.csv"
        family_results.to_csv(progression_path,index=False); produced.append(progression_path)
    pmh_progression_plot = FIGURES_DIR / "07_past_medical_history_progression_forestplot.pdf"
    create_progression_forestplot(
        progression.loc[progression["comorbidity"].isin(
            {c.name for c in PAST_MEDICAL_HISTORY_CONDITIONS})],
        pmh_sections, pmh_progression_plot)
    rheum_progression_plot = FIGURES_DIR / "07_rheumatological_comorbidities_progression_forestplot.pdf"
    create_progression_forestplot(
        progression.loc[progression["comorbidity"].isin(
            {c.name for c in RHEUMATOLOGIC_DESCRIPTIVE_CONDITIONS})],
        rheum_sections, rheum_progression_plot)
    produced.extend([pmh_progression_plot, rheum_progression_plot])
    pd.DataFrame(diagnostics).to_csv(QC_DIR/"07_comorbidities_model_diagnostics.csv",index=False)
    hard_qc=run_qc_checks(base,long,severe,new_domain,domain_audit)
    logger.info("[6/7] Writing auditable source map and QC")
    mapping=source_mapping(raw.columns); mapping.to_csv(QC_DIR/"07_comorbidities_source_mapping.csv",index=False)
    duplicates.to_csv(QC_DIR/"07_comorbidities_patient_duplicates.csv",index=False)
    missingness_table(base).to_csv(QC_DIR/"07_comorbidities_missingness.csv",index=False)
    # Re-scan the complete source exactly once.  Baseline derivation may have
    # populated the collector for only a subset of rows.
    _UNRECOGNIZED.clear()
    source_qc(raw).to_csv(QC_DIR/"07_comorbidity_source_qc.csv",index=False)
    pd.DataFrame(_UNRECOGNIZED,columns=["source_column","original_value","row_index"]).drop_duplicates().to_csv(QC_DIR/"07_comorbidities_unrecognized_values.csv",index=False)
    unrecognized=pd.DataFrame(_UNRECOGNIZED,columns=["source_column","original_value","row_index"])
    if len(unrecognized): unrecognized=unrecognized.groupby(["source_column","original_value"],as_index=False).size().rename(columns={"size":"n_occurrences"})
    else: unrecognized=pd.DataFrame(columns=["source_column","original_value","n_occurrences"])
    unrecognized.to_csv(QC_DIR/"07_comorbidity_unrecognized_values.csv",index=False)
    audit_cols=["patient_id","clinical_baseline_episode_id","clinical_baseline_date","baseline_pop","baseline_essdai","age_baseline","sex",*CONDITION_NAMES]
    base[[c for c in audit_cols if c in base]].to_csv(QC_DIR/"07_comorbidity_baseline_patient_audit.csv",index=False)
    prevalence_qc=condition_prevalence_qc(base)
    model_qc = progression.drop_duplicates(["condition", "outcome"])[[
        "condition", "outcome", "model_attempted", "model_used", "converged",
        "singular_fit", "fallback_used", "n_exposed", "n_events", "sparse_exposure", "model_status"
    ]]
    model_qc.to_csv(QC_DIR/"07_comorbidity_model_qc.csv",index=False)
    pd.DataFrame({"metric":["n_longitudinal_rows","n_unmatched_pop","n_unmatched_domains"],"value":[len(long),int(long.pop_status.isna().sum()),int(long[ALL_DOMAINS].isna().all(axis=1).sum())]}).to_csv(QC_DIR/"07_comorbidity_merge_qc.csv",index=False)
    prohibited_used=sorted(x for c in iter_analysis_conditions() for x in (*c.primary,*c.detail_columns) if x.startswith(PROHIBITED_SOURCE_PREFIXES))
    qc={"input_path":str(args.input),"script_version":SCRIPT_VERSION,"run_timestamp":datetime.now(timezone.utc).isoformat(),
      "n_baseline_patients":len(base),"essdai_threshold":SEVERE_THRESHOLD,
      "condition_family_counts":{f:sum(c.condition_family==f for c in iter_analysis_conditions()) for f in ("general_medical","rheumatologic_non_said","concomitant_said","other_immune_mediated_systemic")},
      "prohibited_sources_used":prohibited_used,"prohibited_source_check_passed":not prohibited_used,
      "monte_carlo_enabled":args.run_sparse_monte_carlo,"upstream_file_timestamps":timestamps,
      "separate_burden_columns":["n_general_medical_history","n_rheumatologic_non_said","n_concomitant_said","n_other_immune_mediated_systemic"]}
    dictionary=condition_dictionary().set_index("condition")["condition_family"]
    family_mismatches=int(sum(
        table.set_index("condition")["condition_family"].ne(dictionary).sum()
        for table in (overall,by_pop,prevalence_qc)
    ))
    unrecognized_on=sum(
        str(value).strip().lower()=="on" for value in unrecognized.get("original_value", pd.Series(dtype=str))
    )
    qc_summary={"n_patients_clinical_spine":spine.patient_id.nunique(),"n_clinical_episodes":len(spine),
      "n_baseline_patients":len(base),"n_duplicate_patient_episode":int(spine.duplicated(["patient_id","clinical_episode_id"]).sum()),
      "n_patients_multiple_baseline":int(spine.loc[spine.is_clinical_baseline.eq(True)].patient_id.duplicated().sum()),
      "n_patients_without_baseline":int(spine.patient_id.nunique()-len(base)),"n_pop_baseline_available":int(base.baseline_pop.notna().sum()),
      "n_essdai_baseline_available":int(base.baseline_essdai.notna().sum()),"n_conditions_total":len(CONDITION_NAMES),
      "n_general_medical_conditions":len(PAST_MEDICAL_HISTORY_CONDITIONS),"n_rheumatologic_non_said_conditions":len(RHEUMATOLOGIC_NON_SAID_CONDITIONS),
      "n_concomitant_said_conditions":len(CONCOMITANT_SAID_CONDITIONS),"n_other_immune_conditions":len(OTHER_IMMUNE_MEDIATED_SYSTEMIC_CONDITIONS),
      "n_sjd_associated_manifestations":len(RHEUMATOLOGIC_MANIFESTATIONS),
      "n_conditions_with_family_mismatch":family_mismatches,
      "n_conditions_with_overall_vs_pop_definition_mismatch":int((~prevalence_qc.overall_pop_consistency_flag).sum()),
      "n_unrecognized_tokens":int(unrecognized.n_occurrences.sum()) if len(unrecognized) else 0,
      "n_unrecognized_on_tokens":int(unrecognized_on)}
    longitudinal_qc = model_qc[model_qc.outcome.eq("Longitudinal ESSDAI trajectory")]
    qc_summary.update({
      "n_longitudinal_models_total": len(longitudinal_qc),
      "n_longitudinal_lme_success": int(longitudinal_qc.model_used.eq("LME").sum()),
      "n_longitudinal_gee_fallback": int(longitudinal_qc.model_used.eq("GEE_fallback").sum()),
      "n_longitudinal_not_estimable": int(longitudinal_qc.model_used.eq("not_fitted").sum()),
      "n_sparse_exposure_models": int(model_qc.sparse_exposure.sum()),
      "n_sparse_and_gee_models": int((model_qc.sparse_exposure & model_qc.model_used.eq("GEE_fallback")).sum())})
    longitudinal_rows = progression[progression.outcome.eq("Longitudinal ESSDAI trajectory")]
    if not (longitudinal_rows.n_exposed + longitudinal_rows.n_unexposed).eq(longitudinal_rows.n_patients).all():
        raise AssertionError("Longitudinal exposure counts do not sum to modeled patients")
    fallback_inconsistent = (
        (longitudinal_rows.model_used.eq("GEE_fallback") & ~longitudinal_rows.fallback_used)
        | (longitudinal_rows.model_used.eq("LME") & longitudinal_rows.fallback_used)
    )
    if fallback_inconsistent.any():
        raise AssertionError("Longitudinal fallback metadata is inconsistent")
    for outcome in ("Progression to ESSDAI >=5", "New ESSDAI-domain involvement"):
        check = progression[progression.outcome.eq(outcome)]
        if (check.n_events > check.n_at_risk).any():
            raise AssertionError(f"Events exceed risk set for {outcome}")
    if len(severe) and not severe.baseline_essdai.lt(SEVERE_THRESHOLD).all():
        raise AssertionError("Severe5 risk set contains baseline ESSDAI >= threshold")
    if family_mismatches or not prevalence_qc.overall_pop_consistency_flag.all() or unrecognized_on:
        raise AssertionError("Comorbidity family/exposure/token QC hard check failed")
    pd.DataFrame([qc_summary]).to_csv(QC_DIR/"07_comorbidities_qc_summary.csv",index=False)
    (QC_DIR/"07_comorbidities_qc.json").write_text(json.dumps(qc,indent=2,default=str)+"\n")
    logger.info("[7/7] Complete: progression results written separately by comorbidity family")
    print("Generated files:"); [print(x.resolve()) for x in produced+[QC_DIR/"07_comorbidities_qc.json",QC_DIR/"07_comorbidities_source_mapping.csv"]]
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
