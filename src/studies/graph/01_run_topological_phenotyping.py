#!/usr/bin/env python3
"""Discover baseline patient structure with PCA and Mapper on the real master.

Pop, ESSDAI and ESSPRI are deliberately annotations/outcomes rather than inputs
to discovery. Mapper settings are initial descriptive settings, not optimized
parameters for this cohort.
"""
from __future__ import annotations

import argparse
import logging
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    import networkx as nx
except ImportError as exc:
    raise RuntimeError(
        "networkx is required for weighted Mapper community detection"
    ) from exc

import common
from src.studies._shared import create_study_dirs, write_json

from src.studies.graph import _lab_contract as LAB
from src.studies.graph import _feature_catalog as CATALOG
from src.studies.graph._pipeline import stage_outputs

from src._internal.studies.graph._01_run_topological_phenotyping.characterization import (
    AGES,
    _baseline_covariate,
    branch_characterization,
    community_characterization,
    community_pop_crosswalk,
    fit_longitudinal_models,
    OUTCOMES,
    pca_interpretation_tables,
    POPS,
    SEXES,
)
from src._internal.studies.graph._01_run_topological_phenotyping.features import (
    BINARY_PAIRS,
    BINARY_POSITIVE,
    build_feature_manifest,
    _build_legacy_feature_manifest,
    _candidate_source_column,
    canonical_lab_name,
    _category_slug,
    EXPECTED_LAB_AUDIT,
    GRAPH_COLUMNS,
    _graph_source_column,
    LEAKAGE_PATTERNS,
    normalize_clinical_category,
    OVERLAP_FEATURES,
    PRO_FEATURES,
    UNKNOWN_CATEGORIES,
)
from src._internal.studies.graph._01_run_topological_phenotyping.figures import (
    COLORS,
    make_figures,
    _save,
)
from src._internal.studies.graph._01_run_topological_phenotyping.geometry import (
    build_baseline_matrix,
    eps_kdist,
    fit_patient_embedding,
    persistent_homology_optional,
    run_mapper,
)
from src._internal.studies.graph._01_run_topological_phenotyping.inputs import (
    load_age_at_diagnosis,
    load_config,
    load_real_inputs,
    select_baseline,
)
from src._internal.studies.graph._01_run_topological_phenotyping.membership import (
    branches_from_nerve,
    mapper_communities,
    soft_membership,
)
from src._internal.studies.graph._01_run_topological_phenotyping.outputs import (
    write_selection_outputs,
)
from src._internal.studies.graph._01_run_topological_phenotyping.stability import (
    ADMIN,
    administrative_sensitivity,
    ari_permutation,
    bootstrap_stability,
)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": .25, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def add_catalog_arguments(parser):
    parser.add_argument("--analysis-mode", choices=("exploratory", "clinical_release"), default="exploratory")
    parser.add_argument("--feature-policy", choices=(*CATALOG.POLICIES, "without_overlap"), default=None)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--allow-without-lab", action="store_true")
    parser.add_argument("--quick-exploratory", action="store_true", help="Label quick run; 2 bootstraps, 19 permutations, no persistent homology")
    parser.add_argument("--output-dir", type=Path, help="Override the current study directory")
    parser.add_argument("--clinical-release", "--graph-release", dest="clinical_release", type=Path, default=Path(__file__).with_name("graph_lab_release.yaml"))


def run_dirs(args, study):
    if args.output_dir:
        return {name: args.output_dir.resolve() / name for name in ("analytic", "tables", "figures", "qc", "logs")}
    return create_study_dirs(study)


def quick_config(config, args):
    if config.get("contract_version") != LAB.STUDY_CONTRACT_VERSION:
        raise LAB.LabContractError("CONTRACT_MISMATCH", "Expected clinical_episode_curated_v2 dataset contract")
    args.feature_policy = args.feature_policy or config.get("feature_policy", "phenotype_independent")
    if args.feature_policy == "without_overlap":
        args.feature_policy = "phenotype_independent"
    if args.quick_exploratory:
        config["bootstrap"]["replicates"] = 2
        config["permutation"]["ari_replicates"] = 19
        config["persistent_homology"]["enabled"] = False
    return config


def _configure_logging(path: Path) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(path, mode="w"), logging.StreamHandler()])


def _run(args: argparse.Namespace, dirs) -> None:
    config = quick_config(load_config(args.config), args)
    logging.info("Integrated input: %s", args.integrated)
    from src.studies.graph._baseline_preparation import read_preparation
    from src._internal.studies.graph.stage02.s02_feature_registry import clinical_registry, construct_weights
    from src._internal.studies.graph.stage02.s02_reconstruction_data import typed_panel, complete_i0

    prep = read_preparation(args.integrated, ROOT/'src/studies/graph/configs/graph_s4_lab_group_map.csv',
                            config.get('feature_metadata'))
    master, baseline, manifest, numeric_values = prep.master, prep.baseline, prep.manifest, prep.values
    n_master, n_baseline = master.patient_id.nunique(), baseline.patient_id.nunique()
    lab_audit = manifest.loc[manifest.family.eq('lab')]
    lab_names = {canonical_lab_name(r.lab):r.feature for r in lab_audit.loc[lab_audit.included].itertuples()}
    contract = {'input_hash': CATALOG.file_hash(args.integrated), 'baseline_selection':prep.summary()}
    if args.analysis_mode!='exploratory':
        raise ValueError('EFFECTIVE_CLINICAL_RELEASE_APPROVAL_NOT_ESTABLISHED')
    selection_summary = write_selection_outputs(dirs, '01_graph', master, manifest, numeric_values, contract, args)
    manifest.to_csv(dirs['tables']/'01_graph_feature_manifest.csv', index=False)
    lab_audit.to_csv(dirs['tables']/'01_graph_lab_ingestion_audit.csv', index=False)
    prep.selection.to_csv(dirs['tables']/'01_graph_baseline_selection.csv', index=False)
    prep.typed.assign(patient_id=baseline.patient_id, clinical_episode_id=baseline.clinical_episode_id,
                      clinical_anchor_date=baseline.clinical_anchor_date).to_csv(
        dirs['tables']/'01_graph_baseline_raw.csv', index=False)
    if args.preflight_only:
        print('Preflight PASS')
        return
    registry = clinical_registry(manifest, {}, list(numeric_values))
    config['construct_weights'] = construct_weights(registry,numeric_values)
    raw_matrix = pd.DataFrame(numeric_values)
    bundle = typed_panel(raw_matrix, registry, baseline, list(raw_matrix))

    def impute(sample=None):
        refit = bundle if sample is None else bundle.slice(bundle.values.index[sample])
        return complete_i0(refit, list(raw_matrix))[1]

    n_imputed = int(bundle.values.isna().sum().sum())
    pct_imputed = n_imputed/bundle.values.size
    matrix = impute()
    included_manifest = manifest.loc[manifest.included].copy()
    family_counts = included_manifest.groupby("family").size().to_dict()
    family_counts = included_manifest.groupby('family').size().to_dict()
    embedding_features = included_manifest[["feature", "family", "source", "lab", "representation_type",
                                             "n_nonmissing_baseline",
                                             "pct_nonmissing_baseline",
                                             "n_unique_baseline"]].copy()
    embedding_features = embedding_features.rename(columns={"lab": "source_lab"})
    missing_by_feature = raw_matrix.isna().sum()
    embedding_features["n_imputed"] = embedding_features.feature.map(missing_by_feature).astype(int)
    embedding_features["pct_imputed"] = embedding_features["n_imputed"] / len(raw_matrix)
    embedding_features.to_csv(dirs["tables"] / "01_graph_embedding_feature_set.csv", index=False)
    logging.info("Missing values before imputation=%d; after imputation=%d",
                 n_imputed, int(matrix.isna().sum().sum()))
    logging.info("Imputed values=%d (%.2f%%)", n_imputed, 100*pct_imputed)
    embedding, pca, _ = fit_patient_embedding(matrix, config)
    cumulative = float(pca.explained_variance_ratio_.sum())
    logging.info("PCA retained=%d cumulative variance=%.4f", embedding.shape[1], cumulative)
    feature_families = included_manifest.set_index("feature")["family"].to_dict()
    pca_loadings, pca_top_loadings, pca_variance = pca_interpretation_tables(
        pca, matrix.columns.tolist(), feature_families)
    pca_loadings.to_csv(dirs["tables"] / "01_graph_pca_loadings.csv", index=False)
    pca_top_loadings.to_csv(dirs["tables"] / "01_graph_pca_top_loadings.csv", index=False)
    pca_variance.to_csv(dirs["tables"] / "01_graph_pca_variance.csv", index=False)
    mapper_cfg = config["mapper"]
    community_cfg = config["community_detection"]
    eps = eps_kdist(embedding, int(mapper_cfg["eps_k_neighbors"]), float(mapper_cfg["eps_percentile"]))
    graph = run_mapper(embedding[:, :2], embedding, config, eps)
    component_counts, components, nodes, pruning = branches_from_nerve(
        graph, len(baseline), int(mapper_cfg["minimum_node_support"]), 0)
    nerve, communities, counts, modularity = mapper_communities(graph, nodes, len(baseline))
    probabilities, covered, hard = soft_membership(counts, float(mapper_cfg["soft_membership_tau"]))
    ties = covered & np.isnan(hard)
    community_sets = [set().union(*(nodes[node] for node in community)) for community in communities]
    minimum_patients = int(community_cfg["minimum_patients"])
    supported = np.array([len(patients) >= minimum_patients for patients in community_sets], dtype=bool)
    node_to_component = {node: component for component, group in enumerate(components) for node in group}
    node_to_community = {node: community for community, group in enumerate(communities) for node in group}
    node_rows = []
    for node, patients in nodes.items():
        center = embedding[list(patients), :2].mean(axis=0)
        node_rows.append({"mapper_node": node, "connected_component": node_to_component[node],
                          "community": node_to_community[node], "n_patients_node": len(patients),
                          "pc1_centroid": center[0], "pc2_centroid": center[1],
                          "degree": nerve.degree(node), "weighted_degree": nerve.degree(node, weight="weight")})
    node_table = pd.DataFrame(node_rows)

    baseline_episode = baseline["clinical_episode_id"]
    patient_embedding = pd.DataFrame({"patient_id": baseline.patient_id,
                                      "baseline_clinical_episode_id": baseline_episode})
    for index in range(embedding.shape[1]): patient_embedding[f"PC{index+1}"] = embedding[:, index]
    patient_embedding["mapper_covered"] = covered
    patient_embedding["community_membership_tie"] = ties
    patient_embedding["hard_community"] = pd.array(hard, dtype="Int64")
    patient_embedding["max_community_membership"] = (pd.DataFrame(probabilities).max(axis=1).to_numpy() if probabilities.shape[1] else np.nan)
    for community in range(probabilities.shape[1]): patient_embedding[f"pi_community_{community}"] = probabilities[:, community]
    membership_columns = ["patient_id", "baseline_clinical_episode_id", "mapper_covered",
                          "community_membership_tie", "hard_community", "max_community_membership"]
    membership = patient_embedding[membership_columns].copy()
    for community in range(probabilities.shape[1]): membership[f"pi_community_{community}"] = probabilities[:, community]
    membership["community_supported"] = membership.hard_community.map(
        {index: bool(value) for index, value in enumerate(supported)}).fillna(False).astype(bool)

    # Preserve connected-component membership as a secondary topological output.
    branch_probabilities, branch_covered, branch_hard = soft_membership(component_counts, float(mapper_cfg["soft_membership_tau"]))
    branch_membership = patient_embedding[["patient_id", "baseline_clinical_episode_id"]].copy()
    branch_membership["mapper_covered"] = branch_covered
    branch_membership["hard_branch"] = pd.array(branch_hard, dtype="Int64")
    branch_membership["max_membership"] = pd.DataFrame(branch_probabilities).max(axis=1).to_numpy() if branch_probabilities.shape[1] else np.nan
    for component in range(branch_probabilities.shape[1]): branch_membership[f"pi_branch_{component}"] = branch_probabilities[:, component]

    reference_sets = community_sets
    stability = bootstrap_stability(raw_matrix, reference_sets, config, impute=impute)
    threshold = float(config["bootstrap"].get("stable_community_threshold", config["bootstrap"].get("stable_branch_threshold", .8)))
    stable = [int(i) for i, value in enumerate(stability) if value >= threshold]
    stability_status = {i: "stable" if value >= threshold else "provisional"
                        for i, value in enumerate(stability)}

    distance = np.linalg.norm(embedding - embedding.mean(axis=0), axis=1)
    outlier_qc = membership[["patient_id", "mapper_covered", "hard_community"]].copy()
    outlier_qc.insert(1, "distance_from_embedding_center", distance)
    outlier_qc.insert(2, "distance_percentile",
                      pd.Series(distance).rank(method="average", pct=True).to_numpy())
    outlier_qc.insert(3, "is_top_5pct_distance",
                      outlier_qc.distance_percentile >= .95)

    size_rows = []
    for community, patients in enumerate(community_sets):
        has_membership = counts[:, community] > 0
        hard_assigned = covered & ~ties & np.isfinite(hard) & (hard == community)
        size_rows.append({"community": community, "n_nodes": len(communities[community]),
                          "node_union_n_patients": len(patients),
                          "hard_assigned_n_patients": int(hard_assigned.sum()),
                          "n_patients_with_any_membership": int(has_membership.sum()),
                          "n_ambiguous_or_tied": int((has_membership & ties).sum()),
                          "community_supported": bool(supported[community]),
                          "bootstrap_stability": float(stability[community]),
                          "community_stability_status": stability_status[community]})
    community_sizes = pd.DataFrame(size_rows)
    administrative = administrative_sensitivity(baseline, membership)
    included = manifest.loc[manifest.included, "feature"].tolist()
    characterization_baseline = baseline.copy()
    for feature, series in numeric_values.items():
        characterization_baseline[feature] = series.to_numpy()
    characterization = community_characterization(
        characterization_baseline, membership, included, lab_names, stability_status)
    models, longitudinal, plotted = fit_longitudinal_models(master, baseline, membership)
    t4 = persistent_homology_optional(embedding, config)

    node_table.to_csv(dirs["tables"] / "01_graph_mapper_node_communities.csv", index=False)
    patient_embedding.to_csv(dirs["tables"] / "01_graph_patient_embedding.csv", index=False)
    membership.to_csv(dirs["tables"] / "01_graph_community_membership.csv", index=False)
    outlier_qc.to_csv(dirs["tables"] / "01_graph_embedding_outlier_qc.csv", index=False)
    community_sizes.to_csv(dirs["tables"] / "01_graph_community_size_summary.csv", index=False)
    branch_membership.to_csv(dirs["tables"] / "01_graph_branch_membership.csv", index=False)
    characterization.to_csv(dirs["tables"] / "01_graph_community_characterization.csv", index=False)
    models.to_csv(dirs["tables"] / "01_graph_longitudinal_models.csv", index=False)
    node_union_sizes = {str(i): len(patients) for i, patients in enumerate(community_sets)}
    hard_assignment_sizes = {
        str(i): int((covered & ~ties & np.isfinite(hard) & (hard == i)).sum())
        for i in range(len(communities))}
    node_counts = {str(i): len(group) for i, group in enumerate(communities)}
    n_covered = int(covered.sum()); n_uncovered = int((~covered).sum())
    n_ambiguous = int(ties.sum())
    n_unambiguous = int((covered & ~ties & np.isfinite(hard)).sum())
    summary = {**selection_summary, "input": str(args.integrated), "contract_validation": contract,
               "n_patients_master": int(n_master), "n_baseline_patients": int(n_baseline),
               "n_patients_excluded_no_baseline": int(n_master-n_baseline), "n_embedding_features": len(included),
               "embedding_feature_families": {family: int(family_counts.get(family, 0)) for family in ("lab", "sero", "pro", "ext", "clinical")},
               "embedding_feature_names": included, "embedding_feature_manifest_file": "01_graph_embedding_feature_set.csv",
               "lab_ingestion": {"n_lab_features_after_encoding": int(family_counts.get("lab", 0))},
               "n_imputed_values": n_imputed, "pct_imputed_values": pct_imputed,
               "pca_retained_components": embedding.shape[1], "pca_cumulative_variance": cumulative,
               "mapper_parameters": mapper_cfg, "dbscan_eps": eps,
               "mapper_coverage": float(covered.mean()),
               "mapper_coverage_source": n_covered / n_master,
               "n_mapper_covered": n_covered, "pct_mapper_covered": n_covered / n_baseline,
               "n_uncovered": n_uncovered, "pct_uncovered": n_uncovered / n_baseline,
               "n_ambiguous_community_assignment": n_ambiguous,
               "pct_ambiguous_community_assignment": n_ambiguous / n_baseline,
               "n_unambiguous_hard_assignment": n_unambiguous,
               "pct_unambiguous_hard_assignment": n_unambiguous / n_baseline,
               "mapper_pruning": pruning,
               "mapper_topology": {"n_nodes": len(nodes), "n_connected_components": len(components)},
               "community_detection": {"method": community_cfg["method"], "edge_weight": community_cfg["edge_weight"],
                   "n_communities_detected": len(communities), "n_supported_communities": int(supported.sum()),
                   "modularity": modularity,
                   "community_node_union_sizes": node_union_sizes,
                   "community_hard_assignment_sizes": hard_assignment_sizes,
                   "community_node_counts": node_counts,
                   "community_supported": {str(i): bool(value) for i, value in enumerate(supported)},
                   "stable_communities": stable,
                   "community_bootstrap_stability": {str(i): float(value) for i, value in enumerate(stability)},
                   "community_stability_status": {str(i): value for i, value in stability_status.items()}},
               "administrative_sensitivity": administrative,
               "longitudinal_outcomes_modeled": models.loc[models.model_status.eq("estimated"), "outcome"].tolist() if len(models) else [],
               "persistent_homology": {key: value for key, value in t4.items() if key not in {"diagram", "null"}}}
    write_json(dirs["tables"] / "01_graph_results_summary.json", summary)
    if not args.dry_run:
        make_figures(embedding, membership, nerve, nodes, node_to_community, stability, threshold,
                     longitudinal, models, plotted, t4, dirs["figures"])
    names = ["01_graph_lab_ingestion_audit.csv", "01_graph_embedding_feature_set.csv",
             "01_graph_feature_manifest.csv", "01_graph_pca_variance.csv", "01_graph_pca_top_loadings.csv",
             "01_graph_mapper_node_communities.csv", "01_graph_community_size_summary.csv",
             "01_graph_results_summary.json",
             "01_graph_community_membership.csv", "01_graph_patient_embedding.csv",
             "01_graph_community_characterization.csv",
             "01_graph_longitudinal_models.csv",
             "01_graph_embedding_mapper.png", "02_graph_community_stability.png",
             "03_graph_soft_membership.png",
             "05_graph_community_trajectories.png"]
    if config["persistent_homology"].get("enabled"): names.append("06_graph_persistent_homology.png   [if available]")
    print("\nORDER TO REVIEW GRAPH OUTPUTS")
    for index, name in enumerate(names, 1): print(f"{index}. {name}")
    print(f"\nMapper nodes: {len(nodes)}\nMapper connected components: {len(components)}")
    print(f"\nCommunities detected: {len(communities)}\nSupported communities: {int(supported.sum())}")
    print(f"Community modularity: {modularity:.4g}\nCommunity node-union sizes: {node_union_sizes}"
          f"\nCommunity hard-assignment sizes: {hard_assignment_sizes}"
          f"\nCommunity stability: {stability.tolist()}")
    print(f"\nMapper coverage: {covered.mean():.1%}\nAmbiguous community assignments: {int(ties.sum())}")
    print(f"Longitudinal outcomes modeled: {summary['longitudinal_outcomes_modeled']}")


def run(args):
    study = 'graph/01_run_topological_phenotyping'
    args = argparse.Namespace(**vars(args))
    destinations = run_dirs(args, study)
    def owned(key, name):
        if key == "figures":
            return name in {
                "01_graph_embedding_mapper.png", "02_graph_community_stability.png",
                "03_graph_soft_membership.png", "04_graph_communities_vs_pop.png",
                "05_graph_community_trajectories.png", "06_graph_persistent_homology.png",
            }
        return name.startswith("01_graph_") or name == "01_run_topological_phenotyping.log"

    completion = destinations["tables"] / "01_graph_results_summary.json"
    with stage_outputs(destinations, owned, failure=("logs", "01_graph_failure.json"),
                       completion=completion, diagnostic=args.preflight_only) as dirs:
        logger = logging.getLogger()
        level = logger.level
        handler = logging.FileHandler(dirs["logs"] / "01_run_topological_phenotyping.log")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            _run(args, dirs)
        finally:
            logger.removeHandler(handler)
            handler.close()
            logger.setLevel(level)
        if args.preflight_only and completion.is_file():
            # A diagnostic may report readiness without replacing completed tables.
            for path in dirs["tables"].iterdir():
                if path.name != "01_graph_preflight.json":
                    path.unlink()


def write_run_failure(args, prefix, exc):
    dirs = getattr(args, "_active_dirs", None)
    if dirs is None:
        return
    path = dirs["tables"] / f"{prefix}_selection_summary.json"
    payload = json.loads(path.read_text()) if path.exists() else {
        "analysis_mode": args.analysis_mode, "clinical_validation": "not_established",
        "feature_policy": args.feature_policy}
    payload.update(status="BLOCKED", blockers=[{"code": getattr(exc, "code", str(exc).split(":",1)[0]), "reason": str(exc)}])
    write_json(path, payload)
    write_json(dirs["tables"] / f"{prefix}_preflight.json", payload)
    write_json(dirs["tables"] / f"{prefix}_input_provenance.json", payload)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrated", type=Path, default=common.EFFECTIVE_LONGITUDINAL_PARQUET)
    parser.add_argument("--config", type=Path, default=folder / "config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Generate tables/JSON but omit figures")
    add_catalog_arguments(parser)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
