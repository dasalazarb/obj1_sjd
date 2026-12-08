#!/usr/bin/env python3
"""Prepare leak-free visit states and preserve canonical episode adjacency."""
from __future__ import annotations
import argparse, logging, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import yaml
import common
from src._internal.studies.longitudinal_graph import validation as qc
from src.studies._shared import (
    create_study_dirs,
    load_parquet,
    sha256_file,
    STUDY_CONTRACT_VERSION,
    validate_integrated_dataset,
    validate_transition_intervals,
    write_json,
)

from src._internal.studies.longitudinal_graph.feature_contract import (
    BASELINE_MARKERS,
    build_consecutive_intervals,
    EXTERNAL_CONCEPTS,
    EXTERNAL_PREFIXES,
    feature_manifest,
    forbidden_reason,
    HISTORY_MARKERS,
    preimputation_coverage,
    STATIC_TOKENS,
    STRUCTURAL,
    temporal_scope,
    TIME_NAMES,
    visit_type_coverage,
)

def load_config(path):
    value = yaml.safe_load(Path(path).read_text())
    if not isinstance(value, dict): raise ValueError("Longitudinal Graph config must be a mapping")
    return value


def parse_args(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--integrated",type=common.resolve_effective_longitudinal_input,default=str(common.EFFECTIVE_LONGITUDINAL_PARQUET))
    p.add_argument("--intervals",type=Path,default=common.POP_TRANSITION_INTERVALS_PARQUET)
    p.add_argument("--config",type=Path,default=Path(__file__).with_name("config.yaml")); p.add_argument("--dry-run",action="store_true")
    p.add_argument("--output-root",type=Path,help="Isolated preparation outputs")
    return p.parse_args(argv)

def prepare_serology(master, cfg, registry, args, dirs=None):
    from src._internal.studies.longitudinal_graph.serology_ohe import load_mapping, build_serology_ohe, SerologyBlocked
    if not cfg.get("serology_ohe", {}).get("enabled"): return {"status": "disabled"}
    try:
        mapping, path = load_mapping(cfg, ROOT)
        state, manifest, audit, report = build_serology_ohe(master, cfg, registry, mapping)
    except SerologyBlocked as error:
        if dirs:
            # A failed rerun must not leave a previous successful S4 consumable.
            for name in ("01_longitudinal_serology_ohe_raw.parquet", "01_longitudinal_serology_ohe_state.parquet", "01_serology_ohe_provenance.json"):
                (dirs["analytic"] / name).unlink(missing_ok=True)
            write_json(dirs["qc"] / "01_serology_ohe_blocked.json", error.report)
        return error.report
    result = {"status": "completed", "n_visits": len(state), "n_patients": state.patient_id.nunique(),
              "mapping_version": mapping["version"], "input_sha256": sha256_file(args.integrated),
              "mapping_sha256": sha256_file(path), "config_sha256": sha256_file(args.config),
              "temporal_review": mapping.get("temporal_review"), "confirmation": "requires_researcher_review"}
    if dirs:
        import datetime, subprocess
        result["created_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        result["code_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        result["git_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        result["artifact_sha256"] = {}
        for kind in ("raw", "state"):
            target = dirs["analytic"] / f"01_longitudinal_serology_ohe_{kind}.parquet"
            state.to_parquet(target, index=False); result["artifact_sha256"][target.name] = sha256_file(target)
        for kind, table in (("feature_manifest", manifest), ("mapping", audit), ("qc", report)):
            table.to_csv(dirs["tables"] / f"01_serology_ohe_{kind}.csv", index=False)
        strata = []
        for column in ("protocol", "demo__protocol", "era", "visit_type", "spine__interval_name", "clinical_anchor_date"):
            if column not in master:
                strata.append({"variable": column, "status": "not_tested_missing_variable"}); continue
            groups = pd.to_datetime(master[column], errors="coerce").dt.year if column == "clinical_anchor_date" else master[column]
            for marker in ("ssa", "ssb", "ana"):
                frame = pd.DataFrame({"stratum": groups.to_numpy(), "missing": state[f"sero_ohe__{marker}__missing"]})
                for group, data in frame.groupby("stratum", dropna=False):
                    strata.append({"variable": column, "stratum": group, "biomarker": marker, "n_visits": len(data), "missing_fraction": data.missing.mean(), "status": "completed"})
        pd.DataFrame(strata).to_csv(dirs["tables"] / "01_serology_ohe_missingness_strata.csv", index=False)
        write_json(dirs["analytic"] / "01_serology_ohe_provenance.json", result)
    return result

def run(args):
    sidecar_base = common.step10_sidecar_base(args.integrated)
    registry_path = sidecar_base.with_name("10_variable_registry.csv")
    if args.dry_run:
        cfg=load_config(args.config)
        if not args.integrated.exists():
            result={"status":"not_run_missing_data","dry_run":True,"missing_inputs":[str(args.integrated)],"outputs_written":False}
        else:
            master=load_parquet(args.integrated); contract=validate_integrated_dataset(master)
            intervals=build_consecutive_intervals(master)
            if args.intervals.exists(): validate_transition_intervals(load_parquet(args.intervals),master)
            registry=pd.read_csv(registry_path) if registry_path.exists() else None
            manifest,_=feature_manifest(master,intervals,cfg,registry)
            if not manifest.included.any(): raise ValueError("No eligible longitudinal state features")
            serology = prepare_serology(master, cfg, registry, args)
            result={"serology_ohe": serology, "status":"validated","dry_run":True,"n_visits":len(master),"n_features":int(manifest.included.sum()),"outputs_written":False,"contract":contract}
        import json
        print(json.dumps(result,default=str));return result
    root=getattr(args,"output_root",None)
    dirs={k:Path(root)/k for k in qc.study_paths(common)} if root else create_study_dirs("longitudinal_graph")
    for p in dirs.values():p.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=dirs["logs"]/"01_prepare.log",level=logging.INFO,force=True)
    cfg=load_config(args.config); master=load_parquet(args.integrated); contract=validate_integrated_dataset(master)
    canonical=load_parquet(args.intervals) if args.intervals.exists() else None
    intervals=build_consecutive_intervals(master)
    if canonical is not None:
        validate_transition_intervals(canonical,master)
        base_cols=["patient_id","from_clinical_episode_id","to_clinical_episode_id","interval_days","interval_years"]
        intervals=canonical[base_cols].merge(intervals.drop(columns=["interval_days","interval_years"]),on=base_cols[:3],validate="one_to_one")
    registry=pd.read_csv(registry_path) if registry_path.exists() else None
    manifest,state=feature_manifest(master,intervals,cfg,registry)
    included=manifest.loc[manifest.included,"feature"].tolist()
    if not included: raise ValueError("No eligible longitudinal state features")
    state=state[included]; original_state=state.copy(); coverage_qc=preimputation_coverage(state)
    observed_counts=coverage_qc.state_features_observed; coverage=coverage_qc.state_coverage_fraction
    imputed=int(state.isna().sum().sum()); total_values=len(state)*len(included); state=state.fillna(state.median())
    keys=master[["patient_id","clinical_episode_id"]].reset_index(drop=True); state=pd.concat([keys,state.reset_index(drop=True)],axis=1)
    metadata=master.drop(columns=included).copy(); metadata["state_features_observed"]=observed_counts
    metadata["state_features_total"]=len(included); metadata["state_coverage_fraction"]=coverage
    cover_lookup=dict(zip(map(tuple,keys.to_numpy()),coverage))
    intervals["from_state_coverage"]=[cover_lookup.get((r.patient_id,r.from_clinical_episode_id),np.nan) for r in intervals.itertuples()]
    intervals["to_state_coverage"]=[cover_lookup.get((r.patient_id,r.to_clinical_episode_id),np.nan) for r in intervals.itertuples()]
    intervals["min_endpoint_coverage"]=intervals[["from_state_coverage","to_state_coverage"]].min(axis=1)
    intervals["mean_endpoint_coverage"]=intervals[["from_state_coverage","to_state_coverage"]].mean(axis=1)
    counts=master.groupby("patient_id").size(); positive=intervals.interval_days.gt(0)
    endpoint=set(map(tuple,state[["patient_id","clinical_episode_id"]].to_numpy()))
    both=np.array([(r.patient_id,r.from_clinical_episode_id) in endpoint and (r.patient_id,r.to_clinical_episode_id) in endpoint for r in intervals.itertuples()])
    summary={"n_patients_master":master.patient_id.nunique(),"n_clinical_visits_master":len(master),"n_patients_1_visit":int(counts.eq(1).sum()),
      "n_patients_ge2_visits":int(counts.ge(2).sum()),"n_patients_ge3_visits":int(counts.ge(3).sum()),"n_eligible_visits":len(state),
      "n_eligible_patients":state.patient_id.nunique(),"n_adjacent_intervals_total":len(intervals),"n_positive_time_intervals":int(positive.sum()),
      "n_intervals_with_state_features_both_ends":int((positive&both).sum()),"median_visits_per_patient":counts.median(),"q1_visits_per_patient":counts.quantile(.25),
      "q3_visits_per_patient":counts.quantile(.75),"median_interval_days":intervals.interval_days.median(),"q1_interval_days":intervals.interval_days.quantile(.25),
      "q3_interval_days":intervals.interval_days.quantile(.75),"min_interval_days":intervals.interval_days.min(),"max_interval_days":intervals.interval_days.max(),
      "n_features_candidate":len(manifest),"n_features_included":len(included),"fraction_imputed_values":imputed/total_values,
      "pct_imputed_values":100*imputed/total_values,"median_visit_state_coverage":coverage.median(),
      "q1_visit_state_coverage":coverage.quantile(.25),"q3_visit_state_coverage":coverage.quantile(.75),
      "median_interval_min_endpoint_coverage":intervals.min_endpoint_coverage.median(),
      "q1_interval_min_endpoint_coverage":intervals.min_endpoint_coverage.quantile(.25),
      "q3_interval_min_endpoint_coverage":intervals.min_endpoint_coverage.quantile(.75),
      "feasibility_status":"viable_descriptive" if counts.ge(2).sum()>=8 and (positive&both).sum()>=8 else "sparse_exploratory"}
    pd.concat([keys,original_state.reset_index(drop=True)],axis=1).to_parquet(dirs["analytic"]/"01_longitudinal_visit_raw.parquet",index=False)
    pd.concat([keys,original_state.notna().reset_index(drop=True)],axis=1).to_parquet(dirs["analytic"]/"01_longitudinal_visit_observability.parquet",index=False)
    state.to_parquet(dirs["analytic"]/"01_longitudinal_visit_state.parquet",index=False); metadata.to_parquet(dirs["analytic"]/"01_longitudinal_visit_metadata.parquet",index=False)
    intervals.to_parquet(dirs["analytic"]/"01_longitudinal_intervals.parquet",index=False); manifest.to_csv(dirs["tables"]/"01_longitudinal_feature_manifest.csv",index=False)
    pd.DataFrame([summary]).to_csv(dirs["tables"]/"01_longitudinal_feasibility_summary.csv",index=False)
    visit_type=next((x for x in ("spine__interval_name","interval_name","visit_type") if x in master),None)
    visit_detail,visit_summary=visit_type_coverage(master,manifest.feature.tolist(),visit_type,included)
    visit_detail.to_csv(dirs["tables"]/"01_longitudinal_visit_type_coverage.csv",index=False)
    visit_summary.to_csv(dirs["tables"]/"01_longitudinal_visit_type_summary.csv",index=False)
    intervals.interval_days.describe().rename_axis("statistic").reset_index(name="interval_days").to_csv(dirs["tables"]/"01_longitudinal_interval_distribution.csv",index=False)
    write_json(dirs["qc"]/"01_longitudinal_data_qc.json",{"status":"completed","contract_version":STUDY_CONTRACT_VERSION,"input_files":[args.integrated,args.intervals],"input_sha256":sha256_file(args.integrated),"config_file":args.config,"config_sha256":sha256_file(args.config),"random_seed":cfg["random_seed"],"contract":contract,**summary})
    prepare_serology(master, cfg, registry, args, dirs)
    print("ORDER TO REVIEW LONGITUDINAL GRAPH OUTPUTS\n1. Feasibility summary\n2. Feature manifest\n3. Data QC")
    return summary
if __name__ == "__main__": run(parse_args())
