"""Mapper branches, communities and patient membership."""

from __future__ import annotations

import numpy as np
import networkx as nx


def branches_from_nerve(graph: dict, n_patients: int, minimum_node_support: int,
                        minimum_branch_patients: int) -> tuple[np.ndarray, list[list[str]], dict, dict]:
    nodes = {node: set(map(int, members)) for node, members in graph.get("nodes", {}).items()
             if len(members) >= minimum_node_support}
    adjacency = {node: set() for node in nodes}
    for node, linked in graph.get("links", {}).items():
        if node not in nodes:
            continue
        for other in linked:
            if other in nodes:
                adjacency[node].add(other); adjacency[other].add(node)
    seen, all_components = set(), []
    for node in nodes:
        if node in seen:
            continue
        stack, component = [node], []
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current); component.append(current)
            stack.extend(adjacency[current] - seen)
        all_components.append(component)
    all_components.sort(key=lambda component: (
        -len(set().union(*(nodes[node] for node in component))),
        -len(component), min(map(str, component))))
    retained, discarded_patients, discarded_nodes = [], set(), 0
    for component in all_components:
        patients = set().union(*(nodes[x] for x in component))
        if len(patients) >= minimum_branch_patients:
            retained.append(component)
        else:
            discarded_patients.update(patients); discarded_nodes += len(component)
    counts = np.zeros((n_patients, len(retained)), dtype=float)
    for branch, component in enumerate(retained):
        for node in component:
            counts[list(nodes[node]), branch] += 1
    details = {"nodes_before_support_pruning": len(graph.get("nodes", {})),
               "nodes_after_support_pruning": len(nodes),
               "discarded_small_component_nodes": discarded_nodes,
               "discarded_small_component_patients": len(discarded_patients)}
    return counts, retained, nodes, details


def soft_membership(counts: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, branches = counts.shape
    covered = counts.sum(axis=1) > 0
    probabilities = np.full((n, branches), np.nan)
    hard = np.full(n, np.nan)
    if branches:
        logits = counts[covered] / float(tau)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities[covered] = exp / exp.sum(axis=1, keepdims=True)
        covered_probabilities = probabilities[covered]
        maxima = covered_probabilities.max(axis=1, keepdims=True)
        unique_maximum = np.isclose(covered_probabilities, maxima, rtol=0, atol=0).sum(axis=1) == 1
        covered_hard = np.full(len(covered_probabilities), np.nan)
        covered_hard[unique_maximum] = covered_probabilities[unique_maximum].argmax(axis=1)
        hard[covered] = covered_hard
    return probabilities, covered, hard


def mapper_communities(graph: dict, nodes: dict[str, set[int]], n_patients: int
                       ) -> tuple[nx.Graph, list[list[str]], np.ndarray, float]:
    """Build the retained weighted nerve and detect deterministic communities."""
    nerve = nx.Graph()
    nerve.add_nodes_from(nodes)
    for node, linked in graph.get("links", {}).items():
        if node not in nodes:
            continue
        for other in linked:
            if other not in nodes or nerve.has_edge(node, other):
                continue
            shared = len(nodes[node] & nodes[other])
            union = len(nodes[node] | nodes[other])
            jaccard = shared / union if union else 0.0
            nerve.add_edge(node, other, weight=jaccard,
                           n_shared_patients=shared, jaccard=jaccard)
    if not nerve:
        return nerve, [], np.zeros((n_patients, 0)), np.nan
    if nerve.number_of_edges() == 0:
        detected = [{node} for node in nerve.nodes]
    else:
        detected = list(nx.community.greedy_modularity_communities(nerve, weight="weight"))
    detected.sort(key=lambda community: (
        -len(set().union(*(nodes[node] for node in community))),
        -len(community), min(map(str, community))))
    communities = [sorted(community, key=str) for community in detected]
    counts = np.zeros((n_patients, len(communities)), dtype=float)
    for community, node_names in enumerate(communities):
        for node in node_names:
            counts[list(nodes[node]), community] += 1
    modularity = (float(nx.community.modularity(nerve, detected, weight="weight"))
                  if nerve.number_of_edges() else 0.0)
    return nerve, communities, counts, modularity
