"""Publication of analysis products."""

from __future__ import annotations

import pandas as pd
from src.studies._shared import write_json
from src.studies.graph import _feature_catalog as CATALOG


def write_selection_outputs(dirs, prefix, master, manifest, values, contract, args):
    manifest.to_csv(dirs["tables"] / f"{prefix}_all_source_columns_audit.csv", index=False)
    CATALOG.redundancy_audit(manifest, values).to_csv(dirs["tables"] / f"{prefix}_redundancy_audit.csv", index=False)
    CATALOG.domain_flow(manifest, set(values)).to_csv(dirs["tables"] / f"{prefix}_domain_flow.csv", index=False)
    flow = CATALOG.family_flow(manifest)
    flow.to_csv(dirs["tables"] / f"{prefix}_family_flow.csv", index=False)
    input_paths = {"integrated": args.integrated, "config": args.config}
    candidate_path = getattr(args, 'graph_lab_candidates', None)
    if candidate_path is not None:
        input_paths.update(pharma_candidates=candidate_path,
                           pharma_summary=candidate_path.with_name('00_pharma_profile_summary.json'))
    for attr in ("canonical_config", "lab_group_map"):
        value = getattr(args, attr, None)
        if value is not None and value.is_file():
            input_paths[attr] = value
    provenance = {role: {"path": str(path.resolve()), "sha256": CATALOG.file_hash(path)}
        for role, path in input_paths.items() if path.is_file()}
    summary = {**contract, "input_hashes": provenance, "analysis_mode": args.analysis_mode,
        "clinical_validation": "not_established", "feature_policy": args.feature_policy,
        "status": "READY_FOR_EXPLORATORY_RUN" if args.analysis_mode == "exploratory" else "PREFLIGHT_PENDING_RELEASE_CHECK",
        "blockers": [], "config_hash": CATALOG.file_hash(args.config),
        "run_kind": "quick_exploratory" if args.quick_exploratory else "full_settings",
        "feature_manifest_hash": CATALOG.frame_hash(manifest),
        "matrix_fingerprint": CATALOG.frame_hash(pd.DataFrame(values)),
        "n_episodes": len(master), "n_patients": int(master.patient_id.nunique()),
        "n_baseline": int(master.is_clinical_baseline.sum()),
        "n_source_columns": len(master.columns), "namespace_counts": CATALOG.namespace_audit(master).to_dict("records"),
        "family_counts": flow.to_dict("records"),
        "empty_families": flow.loc[flow.selected.eq(0), "family"].tolist(),
        "exclusion_counts": manifest.loc[~manifest.included, "exclusion_reason"].value_counts().to_dict(),
        "outcome_interpretation": "PRO follow-up trajectories are conditional on discovery inputs.",
        "circularity_risk": args.feature_policy == "clinical_inclusive"}
    raw = pd.DataFrame(values)
    summary["missing_n_before_imputation"] = int(raw.isna().sum().sum())
    summary["missing_fraction_before_imputation"] = float(raw.isna().sum().sum() / raw.size) if raw.size else None
    summary["ocular_selected_features"] = manifest.loc[manifest.included & manifest.clinical_domain.eq("ocular"), "feature"].tolist()
    summary["schirmer_selection"] = manifest.loc[manifest.source_column.isin({
        "ext__ocular_schirmer_min", "ext__ocular_schirmer_right", "ext__ocular_schirmer_left"}),
        ["source_column", "included", "exclusion_reason"]].to_dict("records")
    write_json(dirs["tables"] / f"{prefix}_selection_summary.json", summary)
    write_json(dirs["tables"] / f"{prefix}_preflight.json", summary)
    write_json(dirs["tables"] / f"{prefix}_input_provenance.json", summary)
    return summary
