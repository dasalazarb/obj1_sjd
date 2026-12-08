"""Stability and sensitivity of baseline Graph findings."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import RobustScaler
from .geometry import eps_kdist, run_mapper
from .membership import branches_from_nerve, mapper_communities


ADMIN = ("demo__protocol", "protocol", "ids__protocol", "ids__protocol_number", "parent_protocol")


def bootstrap_stability(raw_matrix: pd.DataFrame, reference_sets: list[set[int]],
                        config: dict, *, impute=None) -> np.ndarray:
    """Repeat the complete representation/Mapper/community pipeline."""
    boot, mapper = config["bootstrap"], config["mapper"]
    replicates = int(boot["replicates"]); scores = np.zeros(len(reference_sets))
    if not reference_sets or not replicates:
        return scores
    rng = np.random.default_rng(int(config["random_seed"])); n = len(raw_matrix)
    sample_n = max(2, min(n, int(math.floor(float(boot["patient_fraction"]) * n))))
    for _ in range(replicates):
        indices = np.sort(rng.choice(n, size=sample_n, replace=False))
        sample = raw_matrix.iloc[indices].copy()
        try:
            sample = impute(indices) if impute else sample.fillna(sample.median(axis=0))
        except ValueError:
            continue
        scaled = RobustScaler().fit_transform(sample)
        if weights := config.get('construct_weights'):
            scaled *= [weights[name] for name in sample]
        limit = min(int(config["pca"]["max_components"]), *scaled.shape)
        if limit < 2:
            continue
        probe = PCA(n_components=limit, random_state=int(config["random_seed"])).fit(scaled)
        hits = np.flatnonzero(np.cumsum(probe.explained_variance_ratio_) >= float(config["pca"]["variance_target"]))
        dimensions = max(2, int(hits[0] + 1) if len(hits) else limit)
        embedded = PCA(n_components=dimensions, random_state=int(config["random_seed"])).fit_transform(scaled)
        try:
            eps = eps_kdist(embedded, int(mapper["eps_k_neighbors"]), float(mapper["eps_percentile"]))
            graph = run_mapper(embedded[:, :2], embedded, config, eps)
            _, _, nodes, _ = branches_from_nerve(
                graph, sample_n, int(mapper["minimum_node_support"]), 0)
            _, boot_communities, _, _ = mapper_communities(graph, nodes, sample_n)
        except (ValueError, RuntimeError, ZeroDivisionError):
            continue
        sampled_sets = [set(indices[list(set().union(*(nodes[node] for node in community)))])
                        for community in boot_communities]
        sampled_indices = set(indices)
        for community, reference in enumerate(reference_sets):
            reference = reference & sampled_indices
            best = max((len(reference & candidate) / len(reference | candidate)
                        if reference | candidate else 0.0 for candidate in sampled_sets), default=0.0)
            scores[community] += best >= float(boot["branch_match_jaccard"])
    return scores / replicates


def ari_permutation(community: np.ndarray, pop: np.ndarray, replicates: int,
                    seed: int) -> tuple[float, float]:
    if len(community) < 2 or len(np.unique(community)) < 2 or len(np.unique(pop)) < 1:
        return np.nan, np.nan
    observed = float(adjusted_rand_score(pop, community))
    rng = np.random.default_rng(seed)
    null = np.array([adjusted_rand_score(rng.permutation(pop), community)
                     for _ in range(replicates)])
    return observed, float((1 + np.sum(null >= observed)) / (replicates + 1))


def administrative_sensitivity(baseline: pd.DataFrame, membership: pd.DataFrame) -> dict:
    eligible = membership.loc[
        membership.community_supported & ~membership.community_membership_tie
    ].dropna(subset=["hard_community"])
    if eligible.hard_community.nunique() < 2:
        return {"status": "not_estimable_single_community"}
    column = next((candidate for candidate in ADMIN if candidate in baseline), None)
    if not column:
        return {"status": "omitted", "reason": "no protocol column available"}
    frame = eligible[["patient_id", "hard_community"]].merge(
        baseline[["patient_id", column]], on="patient_id", validate="one_to_one"
    ).dropna(subset=[column])
    contingency = pd.crosstab(frame.hard_community, frame[column])
    if contingency.empty or min(contingency.shape) < 2:
        value = np.nan
    else:
        statistic, _, _, _ = chi2_contingency(contingency)
        denominator = contingency.to_numpy().sum() * (min(contingency.shape) - 1)
        value = math.sqrt(statistic / denominator)
    return {"status": "completed", "protocol_column": column, "cramers_v": value}
