#!/usr/bin/env python3
"""Canonical Block A analysis of observed disease-activity progression.

Progression is characterized by continuous trajectories and transitions among
ESSDAI Low, Moderate, and High states. Kaplan--Meier analyses use the date on
which worsening is first observed: the biological transition is interval
censored between the last negative and first positive assessment.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.genmod.generalized_estimating_equations import GEE, OrdinalGEE
from statsmodels.regression.mixed_linear_model import MixedLM

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import common  # noqa: E402
from config import (
    CHANGE_THRESHOLDS,
    ESSDAI_FOLLOWUP_DURATION_BANDS_YEARS,
    ESSDAI_MAX_VALID,
    ESSDAI_MODERATE_OR_HIGH_CUTOFF,
)

LOG = logging.getLogger("disease_activity_progression")
from src._internal.block_A._13_disease_activity_progression.continuous_models import (
    assess_mixedlm_fit,
    continuous_model_data,
    fit_continuous_model,
    _fixed_effect_inference_valid,
    marginal_predictions,
    MIN_REPEATED_PATIENTS,
    _model_attempt,
    SINGULAR_TOL,
    _warning_text,
)
from src._internal.block_A._13_disease_activity_progression.contracts import (
    DOMAIN_ALIASES,
    DOMAIN_LABELS,
    DOMAINS,
    ESSDAI,
    ESSPRI,
    KEYS,
    REQUIRED,
    STATE_ORDER,
    STATE_RANK,
    STEM,
    TIME,
)
from src._internal.block_A._13_disease_activity_progression.domains import (
    bh_fdr,
    domain_analyses,
    domain_contract_qc,
    MIN_STATE_CHANGES,
    resolve_domains,
    _valid_gee,
)
from src._internal.block_A._13_disease_activity_progression.endpoints import (
    absolute_change_state_crosstab,
    absolute_change_strata,
    baseline_to_last_status,
    build_patient_absolute_change_endpoints,
    build_state_transitions,
    DELTA_BASE_COLUMNS,
    _delta_proportion,
    DELTA_STATUSES,
    EVER_WORSENING_CATEGORIES,
    ever_worsening_categories,
    patient_progression,
    reconcile_absolute_change_endpoints,
    summarize_absolute_change_endpoints,
    summarize_worsening_by_baseline_state,
)
from src._internal.block_A._13_disease_activity_progression.figures import (
    DELTA_COLORS,
    EVER_WORSENING_COLORS,
    EVER_WORSENING_STYLES,
    plot_absolute_change_summary,
    plot_continuous_trajectory,
    plot_domain_forest,
    plot_ever_vs_last_worsening,
    plot_ever_worsening_trajectories,
    plot_individual_absolute_change_trajectories,
    plot_km,
    save_heatmap,
    _trajectory_axis,
)
from src._internal.block_A._13_disease_activity_progression.inputs import (
    classify_essdai_activity,
    classify_essdai_series,
    read_table,
    validate_inputs,
)
from src._internal.block_A._13_disease_activity_progression.outputs import (
    write_absolute_change_outputs,
)
from src._internal.block_A._13_disease_activity_progression.qc import (
    absolute_change_eligibility_qc,
    absolute_change_invariants_qc,
    absolute_change_refinement_qc,
    availability,
    domain_activity_by_time,
    missingness_by_time,
    progression_attrition,
    same_date_episode_qc,
    select_one_episode_per_patient_per_window,
    TIME_WINDOWS,
    WINDOW_SELECTION,
)
from src._internal.block_A._13_disease_activity_progression.sensitivity import (
    continuous_sensitivities,
    observation_opportunity_bands,
    summarize_baseline_change_opportunity,
    summarize_observation_opportunity_sensitivity,
)
from src._internal.block_A._13_disease_activity_progression.survival import (
    build_tte_risk_set,
    EVENT_NOTE,
    km_estimate,
    LANDMARKS,
    MIN_KM_EVENTS,
    MIN_KM_MEDIAN_RISK,
    tte_summary,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--integrated", type=common.resolve_effective_longitudinal_input,
                        default=str(common.EFFECTIVE_LONGITUDINAL_PARQUET))
    p.add_argument("--baseline", type=Path, default=common.INTEGRATED_BASELINE_PARQUET)
    p.add_argument("--output-root", type=Path, default=common.PROJECT_ROOT)
    p.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=True,
                   help="Regenerate existing Step 13 outputs (default); --no-overwrite protects them")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--observed-patterns-v2", action="store_true",
                   help="Run only observed patterns v2; standard execution generates legacy and v2 products")
    p.add_argument("--legacy-only", action="store_true",
                   help="Explicit historical reproduction: do not generate v2 products")
    p.add_argument("--input-origin", choices=("canonical", "synthetic_validation"), default="canonical",
                   help="Label new observed-pattern manifests; synthetic validation is never clinical closure")
    return p.parse_args(argv)


def main(args=None):
    args = parse_args() if args is None else args
    if getattr(args, "observed_patterns_v2", False) and getattr(args, "legacy_only", False):
        raise ValueError("--observed-patterns-v2 and --legacy-only cannot be combined")
    if getattr(args, "observed_patterns_v2", False):
        from src._internal.block_A._13_disease_activity_progression.observed_patterns_v2 import run_observed_patterns_v2
        return run_observed_patterns_v2(args, sys.modules[__name__])
    tables = args.output_root/"outputs/tables/block_A"/STEM
    figures = args.output_root/"outputs/figures/block_A"/STEM
    qc = args.output_root/"outputs/qc/block_A"/STEM
    logs = args.output_root/"outputs/logs/block_A"/STEM
    analytic = args.output_root/"data/analytic/blockA"/STEM
    if not args.dry_run and not args.overwrite:
        existing = [p for folder in (tables, figures, qc, analytic) if folder.exists()
                    for p in folder.iterdir() if p.is_file()]
        if existing:
            raise FileExistsError("Step 13 outputs exist; pass --overwrite to regenerate")
    for folder in (tables, figures, qc, logs, analytic):
        folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(logs/f"{STEM}.log"), logging.StreamHandler()], force=True)
    LOG.info("Inputs integrated=%s baseline=%s", args.integrated, args.baseline)
    baseline = read_table(args.baseline)
    df = validate_inputs(read_table(args.integrated), baseline).reset_index(drop=True)
    resolved = resolve_domains(df)
    domain_qc = domain_contract_qc(df, resolved)
    domain_qc.to_csv(qc/"13_progression_domain_contract_qc.csv", index=False)
    if len(resolved) != len(DOMAINS):
        missing = [d for d in DOMAINS if d not in resolved]
        raise ValueError(f"ESSDAI domain contract: {len(resolved)}/12 domains resolved; missing {missing}. "
                         "Regenerate Step 06 then Step 10; never derive domains inside Step 13.")
    LOG.info("12/12 ESSDAI domains resolved")
    for col in resolved.values():
        values = pd.to_numeric(df[col], errors="coerce")
        if (~values.dropna().isin([0, 1, 2, 3])).any():
            raise ValueError(f"{col} outside ordinal range 0-3")
        df[col] = values
    df["essdai_activity_state"] = classify_essdai_series(df[ESSDAI])
    df["essdai_activity_rank"] = df.essdai_activity_state.map({**STATE_RANK, "Missing": np.nan}).astype("Float64")
    # Preserve the complete canonical episode product for downstream key checks.
    # Progression inference starts at the official baseline, not earlier episodes.
    episode_df = df
    prebaseline = episode_df[TIME].lt(0).fillna(False)
    n_prebaseline = int(prebaseline.sum())
    df = episode_df.loc[~prebaseline].copy()
    if n_prebaseline:
        LOG.warning("Excluded %d pre-baseline episodes from progression analyses; retained in episode product", n_prebaseline)
    df["previous_essdai"] = df.groupby("patient_id")[ESSDAI].shift()
    df["delta_essdai_from_previous"] = df[ESSDAI] - df.previous_essdai
    df["previous_essdai_state"] = df.groupby("patient_id").essdai_activity_state.shift()
    df["state_change_from_previous"] = df.essdai_activity_rank - df.groupby("patient_id").essdai_activity_rank.shift()
    continuous_measures = {"ESSDAI total": ESSDAI, **{f"ESSPRI {k}": v for k, v in ESSPRI.items()}}
    measures = {**continuous_measures, **{f"ESSDAI domain {k}": v for k, v in resolved.items()}}
    avail = availability(df, measures)
    base_rows = df.loc[df.is_clinical_baseline.eq(True)]
    counts = df.loc[df[ESSDAI].notna()].groupby("patient_id").size()
    flow = [{"cohort": "Overall integrated baseline cohort", "n_patients": baseline.patient_id.nunique()}]
    for row in avail.itertuples():
        flow.extend([{"cohort": f"{row.measure}: >=1 observation", "n_patients": row.n_patients_any},
                     {"cohort": f"{row.measure}: >=2 distinct dates", "n_patients": row.n_patients_distinct_dates_ge2}])
    for state in STATE_ORDER:
        flow.append({"cohort": f"Baseline ESSDAI {state}",
                     "n_patients": int(base_rows[ESSDAI].map(classify_essdai_activity).eq(state).sum())})
    cohort = pd.DataFrame(flow)
    attrition = progression_attrition(df, continuous_measures, baseline.patient_id.astype("string"))
    if args.dry_run:
        print(cohort.to_string(index=False))
        print("\n", avail.to_string(index=False))
        LOG.info("Dry run complete: 12/12 domains; contract QC only, no final analyses")
        return
    cohort.to_csv(tables/"13_progression_cohort_flow.csv", index=False)
    avail.to_csv(tables/"13_progression_measure_availability.csv", index=False)
    attrition.to_csv(tables/"13_progression_attrition.csv", index=False)
    same_date_episode_qc(df).to_csv(qc/"13_same_date_episode_qc.csv", index=False)
    selected_episodes = select_one_episode_per_patient_per_window(df)
    missingness_by_time(selected_episodes, measures).to_csv(qc/"13_progression_missingness_by_time.csv", index=False)
    activity = domain_activity_by_time(selected_episodes, resolved)
    activity.to_csv(tables/"13_essdai_domain_activity_by_time.csv", index=False)

    attempts = []
    primary, fit = fit_continuous_model(df, ESSDAI, "ESSDAI total", attempts)
    pd.DataFrame([primary]).to_csv(tables/"13_essdai_longitudinal_model.csv", index=False)
    sensitivity = pd.concat([pd.DataFrame(attempts), continuous_sensitivities(df, ESSDAI, "ESSDAI total")], ignore_index=True)
    sensitivity.to_csv(tables/"13_essdai_model_sensitivity.csv", index=False)
    plot_continuous_trajectory(df, ESSDAI, fit, primary["selected_model"],
                              figures/"13_essdai_trajectory.pdf", "ESSDAI total")

    prog = patient_progression(df)
    write_absolute_change_outputs(df, prog, tables, figures, qc, analytic)
    from src._internal.block_A._13_disease_activity_progression.observed_patterns import write_observed_pattern_outputs
    write_observed_pattern_outputs(df, baseline, build_patient_absolute_change_endpoints(df),
        tables, figures, qc, analytic, getattr(args, "input_origin", "canonical"))
    prog.to_csv(tables/"13_essdai_baseline_to_last_status.csv", index=False)
    summary = []
    for status in ("worsened", "stable", "improved"):
        summary.append({"definition": f"baseline_to_last_{status}", "n": int(prog.status.eq(status).sum()), "denominator": len(prog)})
    for label, mask in (("ever_worsened", prog.ever_worsened), ("never_worsened", ~prog.ever_worsened),
        ("ever_reached_moderate_or_high", prog.maximum_state_reached.isin(["Moderate", "High"])),
        ("ever_reached_high", prog.maximum_state_reached.eq("High"))):
        summary.append({"definition": label, "n": int(mask.sum()), "denominator": len(prog)})
    summary = pd.DataFrame(summary)
    summary["pct"] = 100*summary.n/summary.denominator.replace(0, np.nan)
    summary.to_csv(tables/"13_essdai_progression_status_summary.csv", index=False)
    transitions, raw_intervals = build_state_transitions(df)
    transitions.to_csv(tables/"13_essdai_state_transition_matrix.csv", index=False)
    matrix = transitions.pivot(index="from_state", columns="to_state", values="row_pct").reindex(index=STATE_ORDER, columns=STATE_ORDER)
    save_heatmap(matrix, figures/"13_essdai_state_transition_heatmap.pdf", "ESSDAI state transitions (%)")
    event_qc = []
    for name, origin, title in (("low_to_ge5", "low", "Low to ESSDAI >=5"),
                               ("moderate_to_high", "moderate", "Moderate to High ESSDAI")):
        tte = build_tte_risk_set(df, origin)
        stats = tte_summary(tte, name)
        pd.DataFrame([stats]).to_csv(tables/f"13_tte_{name}.csv", index=False)
        tte.to_csv(tables/f"13_tte_{name}_patient_level.csv", index=False)
        plot_km(tte, figures/f"13_km_{name}.pdf", title)
        event_qc.append(stats)
    pd.DataFrame(event_qc).to_csv(qc/"13_progression_event_qc.csv", index=False)

    dmodels, dchange, dsupport = domain_analyses(df, resolved)
    dmodels.to_csv(tables/"13_essdai_domain_models.csv", index=False)
    dchange.to_csv(tables/"13_essdai_domain_change_summary.csv", index=False)
    dsupport.to_csv(qc/"13_progression_domain_support.csv", index=False)
    domain_matrix = activity.pivot(index="domain", columns="time_window", values="pct_active").reindex(index=DOMAINS, columns=TIME_WINDOWS)
    domain_n = activity.pivot(index="domain", columns="time_window", values="n_evaluable").reindex(index=DOMAINS, columns=TIME_WINDOWS)
    save_heatmap(domain_matrix, figures/"13_essdai_domain_activity_heatmap.pdf",
                 "ESSDAI domain activity: % of evaluable patients", denominators=domain_n)
    plot_domain_forest(dmodels, figures/"13_essdai_domain_effects_forest.pdf")

    pro_rows, pro_changes, pro_fits, spacing_rows = [], [], {}, []
    for name, col in ESSPRI.items():
        if col not in df:
            continue
        row, pro_fit = fit_continuous_model(df, col, f"ESSPRI {name}", attempts)
        row.update(measure=name, primary_cohort="all_repeated", protocol_spacing_role="sensitivity")
        pro_rows.append(row)
        pro_fits[name] = (pro_fit, row["selected_model"])
        d = continuous_model_data(df, col)
        spans = d.groupby("patient_id").time.agg(lambda s: s.max() - s.min())
        spaced_ids = spans.index[spans.ge(.5)]
        for cohort_name, ids in (("all_repeated", spans.index), ("protocol_spacing_ge_6_months", spaced_ids)):
            use = df.loc[df.patient_id.isin(ids)]
            pairs = []
            for _, g in use.groupby("patient_id"):
                b = g.loc[g.is_clinical_baseline.eq(True), col]
                a = g.loc[g.clinical_anchor_date.gt(g.clinical_baseline_date) & g[col].notna()]
                if len(b) == 1 and pd.notna(b.iloc[0]) and len(a):
                    pairs.append(a.iloc[-1][col] - b.iloc[0])
            pro_changes.append({"measure": name, "cohort": cohort_name, "n": len(pairs),
                "median_change": np.median(pairs) if pairs else np.nan,
                "n_patients_repeated": len(spans), "n_patients_spacing_ge6mo": len(spaced_ids),
                "pct_of_repeated": 100*len(spaced_ids)/len(spans) if len(spans) else np.nan,
                "median_span_years": spans.reindex(ids).median(), "primary_cohort": "all_repeated",
                "spacing_definition": ">=0.5 years between first and last evaluable outcome; sensitivity"})
        spaced_row, _ = fit_continuous_model(df.loc[df.patient_id.isin(spaced_ids)], col, f"ESSPRI {name}")
        spaced_row.update(measure=name, cohort="protocol_spacing_ge_6_months", interpretation_role="sensitivity")
        spacing_rows.append(spaced_row)
    pro_models = pd.DataFrame(pro_rows)
    if len(pro_models):
        pro_models["q_value"] = np.nan
        ix = pro_models.measure.isin(["dryness", "fatigue", "pain"]) & pro_models.primary_model_valid
        pro_models.loc[ix, "q_value"] = bh_fdr(pro_models.loc[ix, "p_value"])
    pro_models.to_csv(tables/"13_esspri_models.csv", index=False)
    pd.DataFrame(pro_changes).to_csv(tables/"13_esspri_change_summary.csv", index=False)
    pd.DataFrame(spacing_rows).to_csv(tables/"13_esspri_protocol_spacing_sensitivity.csv", index=False)
    pro_fit, model = pro_fits.get("total", (None, "none"))
    plot_continuous_trajectory(df, ESSPRI["total"], pro_fit, model,
                              figures/"13_esspri_trajectory_total.pdf", "ESSPRI total")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, name in zip(axes, ("dryness", "fatigue", "pain")):
        pro_fit, model = pro_fits.get(name, (None, "none"))
        _trajectory_axis(ax, df, ESSPRI[name], pro_fit, model, f"ESSPRI {name}")
        ax.set_ylim(0, 10)
    fig.tight_layout()
    fig.savefig(figures/"13_esspri_trajectory_components.pdf")
    plt.close(fig)

    clinical_change = []
    for r in prog.itertuples():
        clinical_change.extend([
            {"patient_id": r.patient_id, "outcome": "essdai_improved_ge3", "evaluable": True,
             "met": r.delta_essdai <= CHANGE_THRESHOLDS["essdai_improvement"]},
            {"patient_id": r.patient_id, "outcome": "essdai_legacy_worsening_ge5_sensitivity", "evaluable": True,
             "met": r.delta_essdai >= CHANGE_THRESHOLDS["essdai_legacy_worsening"]}])
    for name, col in ESSPRI.items():
        if col not in df:
            continue
        for pid, g in df.groupby("patient_id"):
            b = g.loc[g.is_clinical_baseline.eq(True), col]
            a = g.loc[g.clinical_anchor_date.gt(g.clinical_baseline_date) & g[col].notna()]
            if len(b) == 1 and pd.notna(b.iloc[0]) and len(a):
                delta = a.iloc[-1][col] - b.iloc[0]
                clinical_change.extend([
                    {"patient_id": pid, "outcome": f"esspri_{name}_absolute_improvement", "evaluable": True,
                     "met": delta <= CHANGE_THRESHOLDS["esspri_absolute_improvement"]},
                    {"patient_id": pid, "outcome": f"esspri_{name}_relative_improvement", "evaluable": b.iloc[0] != 0,
                     "met": delta/b.iloc[0] <= CHANGE_THRESHOLDS["esspri_relative_improvement"] if b.iloc[0] != 0 else pd.NA}])
    pd.DataFrame(clinical_change, columns=["patient_id", "outcome", "evaluable", "met"]).to_csv(tables/"13_clinical_change_sensitivity.csv", index=False)
    keep = REQUIRED + [ESSDAI, *ESSPRI.values(), *resolved.values(), "essdai_activity_state",
        "essdai_activity_rank", "previous_essdai", "delta_essdai_from_previous", "previous_essdai_state", "state_change_from_previous"]
    for col in ("previous_essdai", "delta_essdai_from_previous", "previous_essdai_state", "state_change_from_previous"):
        episode_df[col] = df[col].reindex(episode_df.index)
    episode_df[[c for c in dict.fromkeys(keep) if c in episode_df]].rename(columns={ESSDAI: "essdai_total",
        **{v: f"esspri_{k}" for k, v in ESSPRI.items()}}).to_parquet(analytic/"13_progression_episode_level.parquet", index=False)
    model_qc = pd.DataFrame(attempts)
    model_qc["warning_category"] = np.select(
        [model_qc.singular.eq(True),
         model_qc.get("boundary", pd.Series(False, index=model_qc.index)).eq(True),
         model_qc.get("hessian_warning", pd.Series(False, index=model_qc.index)).eq(True),
         ~model_qc.converged.eq(True), model_qc.warning_text.fillna("").ne("")],
        ["singular", "boundary", "hessian_not_positive_definite", "not_converged", "other"], default="none")
    model_qc.to_csv(qc/"13_progression_model_qc.csv", index=False)
    pop_checks = {}
    if "pop__status" in df:
        known = df[ESSDAI].notna()
        pop_checks = {"pop1_essdai_below5": int((known & df["pop__status"].eq("Pop1") & df[ESSDAI].lt(5)).sum()),
            "pop2_pop3_essdai_ge5": int((known & df["pop__status"].isin(["Pop2", "Pop3"]) & df[ESSDAI].ge(5)).sum())}
    pd.DataFrame([{"check": "structural_validation", "status": "pass", "n_patients": df.patient_id.nunique(),
        "n_domains_expected": 12, "n_domains_resolved": len(resolved), "missing_domains": "",
        "n_duplicate_episode_keys": int(df.duplicated(KEYS).sum()),
        "n_negative_times": n_prebaseline, "n_prebaseline_episodes_excluded_from_analysis": n_prebaseline,
        "n_canonical_episode_rows": len(episode_df), "n_analysis_episode_rows": len(df),
        "n_invalid_times": int(episode_df[TIME].isna().sum()),
        "n_official_baselines": len(base_rows), "baseline_essdai_available": int(base_rows[ESSDAI].notna().sum()),
        "baseline_essdai_missing": int(base_rows[ESSDAI].isna().sum()), **pop_checks}]).to_csv(qc/"13_progression_qc.csv", index=False)
    if not getattr(args, "legacy_only", False):
        from src._internal.block_A._13_disease_activity_progression.observed_patterns_v2 import write_observed_pattern_outputs_v2
        # V2 audits all canonical episodes and selects its own post-baseline sequence.
        write_observed_pattern_outputs_v2(
            episode_df, baseline, build_patient_absolute_change_endpoints(df), args.output_root,
            input_origin=getattr(args, "input_origin", "canonical"),
            input_paths={"step10": args.integrated, "step11": args.baseline},
            overwrite=args.overwrite, dry_run=False)
    LOG.info("Completed: %d rows, %d patients, 12/12 domains", len(df), df.patient_id.nunique())
    print("ORDER TO REVIEW DISEASE ACTIVITY PROGRESSION OUTPUTS\n"
          "1. Domain contract / structural QC\n2. Cohort flow / sequential attrition\n"
          "3. Selected continuous models / model QC / sensitivities\n4. Model-derived trajectories\n"
          "5. State transitions / sparse-event KM\n6. Patient-clustered domain models / FDR\n"
          "7. Patient-window activity / missingness\n8. ESSPRI models / spacing sensitivity")


if __name__ == "__main__":
    main()
