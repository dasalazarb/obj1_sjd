"""Baseline embedding, Mapper construction and optional homology."""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
from src.studies.graph import _lab_contract as LAB


def build_baseline_matrix(values: dict[str, pd.Series]) -> tuple[pd.DataFrame, int, float]:
    matrix = pd.DataFrame(values)
    if matrix.shape[1] < 2:
        raise ValueError(f"Only {matrix.shape[1]} features met the configured coverage and leakage rules; at least 2 are required for PCA. Review 01_graph_feature_manifest.csv and change config.yaml manually if scientifically justified.")
    n_missing = int(matrix.isna().sum().sum())
    medians = matrix.median(axis=0)
    if medians.isna().any():
        raise ValueError("At least one included feature has no finite baseline median")
    filled = matrix.fillna(medians)
    if not np.isfinite(filled.to_numpy(dtype=float)).all():
        raise LAB.LabContractError("CONTRACT_MISMATCH", "Graph matrix contains non-finite values")
    pct = n_missing / matrix.size if matrix.size else 0.0
    return filled, n_missing, pct


def fit_patient_embedding(matrix: pd.DataFrame, config: dict) -> tuple[np.ndarray, PCA, RobustScaler]:
    scaled_by = RobustScaler().fit(matrix)
    scaled = scaled_by.transform(matrix)
    if weights := config.get('construct_weights'):
        scaled *= [weights[name] for name in matrix]
    limit = min(int(config["pca"]["max_components"]), scaled.shape[0], scaled.shape[1])
    if limit < 2:
        raise ValueError("At least two PCA dimensions are required for the Mapper lens")
    probe = PCA(n_components=limit, random_state=int(config["random_seed"])).fit(scaled)
    cumulative = np.cumsum(probe.explained_variance_ratio_)
    hits = np.flatnonzero(cumulative >= float(config["pca"]["variance_target"]))
    dimensions = int(hits[0] + 1) if len(hits) else limit
    dimensions = max(2, dimensions)
    pca = PCA(n_components=dimensions, random_state=int(config["random_seed"])
              ).fit(scaled)
    return pca.transform(scaled), pca, scaled_by


def eps_kdist(data: np.ndarray, k: int = 4, percentile: float = 65) -> float:
    if len(data) < 2:
        raise ValueError("At least two patients are required to estimate DBSCAN epsilon")
    neighbors = min(int(k) + 1, len(data))
    distances, _ = NearestNeighbors(n_neighbors=neighbors).fit(data).kneighbors(data)
    eps = float(np.percentile(distances[:, -1], percentile))
    if not np.isfinite(eps) or eps <= 0:
        positive = distances[:, -1][distances[:, -1] > 0]
        if not len(positive):
            raise ValueError("DBSCAN epsilon is zero; patient embeddings are indistinguishable")
        eps = float(np.median(positive))
    return eps


def run_mapper(lens: np.ndarray, cluster_space: np.ndarray, config: dict, eps: float) -> dict:
    try:
        import kmapper as km
    except ImportError as exc:
        raise RuntimeError("kmapper is required for the core Graph analysis") from exc
    settings = config["mapper"]
    return km.KeplerMapper(verbose=0).map(
        lens, cluster_space,
        cover=km.Cover(n_cubes=int(settings["n_cubes"]),
                       perc_overlap=float(settings["perc_overlap"])),
        clusterer=DBSCAN(eps=eps, min_samples=int(settings["min_samples"]),
                         metric="euclidean"))


def persistent_homology_optional(embedding: np.ndarray, config: dict) -> dict:
    settings = config["persistent_homology"]
    if not settings.get("enabled", False):
        return {"status": "disabled"}
    try:
        from ripser import ripser
    except ImportError as exc:
        logging.error("Persistent homology enabled but ripser is unavailable: %s", exc)
        return {"status": "dependency_error", "error": "ripser is required when persistent_homology.enabled is true"}
    diagram = ripser(embedding, maxdim=1)["dgms"][1]
    finite = diagram[np.isfinite(diagram).all(axis=1)] if len(diagram) else diagram
    observed = float(np.sum(finite[:, 1] - finite[:, 0])) if len(finite) else 0.0
    replicates = int(settings["permutation_replicates"]); rng = np.random.default_rng(int(config["random_seed"]))
    null = np.empty(replicates)
    for index in range(replicates):
        permuted = np.column_stack([rng.permutation(embedding[:, j]) for j in range(embedding.shape[1])])
        other = ripser(permuted, maxdim=1)["dgms"][1]
        other = other[np.isfinite(other).all(axis=1)] if len(other) else other
        null[index] = float(np.sum(other[:, 1] - other[:, 0])) if len(other) else 0.0
    return {"status": "completed", "analysis_label": "topological sensitivity analysis",
            "total_h1_persistence": observed,
            "permutation_p_value": float((1 + np.sum(null >= observed)) / (replicates + 1)),
            "diagram": diagram, "null": null}
