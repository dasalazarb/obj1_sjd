"""Patient-level graph diagnostics and simultaneous permutation inference."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

from ...stage02.s02_reconstruction_data import fingerprint


def quantiles(values, probabilities=(.10, .50, .90)):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return {f'p{p * 100:g}': v for p, v in zip(probabilities, np.quantile(finite, probabilities))} if len(finite) else {}


def rho(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    n = int(valid.sum())
    a, b = x[valid], y[valid]
    return (float(spearmanr(a, b).statistic) if n >= 3 and np.ptp(a) and np.ptp(b) else np.nan, n)


def pair_rho(a, b):
    tri = np.triu_indices_from(a, 1)
    return rho(a[tri], b[tri])


@dataclass
class Neighbors:
    edges: np.ndarray
    counts: np.ndarray
    kth: np.ndarray
    ties: int


def tie_ranks(rows, columns, seed):
    return np.array([[int(fingerprint(seed, 'tie', str(a), str(b))[:16], 16) for b in columns] for a in rows],
                    dtype=np.uint64).reshape(len(rows), len(columns))


def candidates(distance, rows, columns):
    return np.isfinite(distance) & (np.asarray(rows)[:, None] != np.asarray(columns)[None, :])


def neighbors(distance, valid, tie, k):
    edges = np.zeros(distance.shape, bool)
    kth = np.full(len(distance), np.nan)
    ties = 0
    counts = valid.sum(axis=1)
    for i, allowed in enumerate(valid):
        pool = np.flatnonzero(allowed)
        ranked = pool[np.lexsort((tie[i, pool], distance[i, pool]))]
        edges[i, ranked[:k]] = True
        if len(ranked) >= k:
            kth[i] = distance[i, ranked[k - 1]]
            ties += int(len(ranked) > k and distance[i, ranked[k]] == kth[i])
    return Neighbors(edges, counts, kth, ties)


def overlap(a, b, rows, columns, tie, k):
    av, bv = (candidates(x, rows, columns) for x in (a, b))
    common = av & bv
    base = dict(k=k, n_nodes=len(a), n_common_pairs=int(common.sum()), n_left_pairs=int(av.sum()),
                n_right_pairs=int(bv.sum()), n_left_full=int((av.sum(axis=1) >= k).sum()),
                n_right_full=int((bv.sum(axis=1) >= k).sum()))
    results = []
    for policy, left, right, eligible in (
        ('COMMON', common, common, common.sum(axis=1) >= k),
        ('UNCONDITIONED', av, bv, (av | bv).any(axis=1)),
    ):
        x, y = neighbors(a, left, tie, k), neighbors(b, right, tie, k)
        scores = (x.edges & y.edges).sum(axis=1)[eligible] / k
        results.append(dict(**base, candidate_policy=policy, n_eligible=int(eligible.sum()),
                            status='COMPLETE' if len(scores) else 'NOT_ESTIMABLE',
                            **quantiles(scores)))
    return results


METRICS = ('in_degree_gini', 'reciprocity', 'clustering', 'kth_distance_median',
           'max_indegree', 'largest_component_fraction')


def graph_statistics(graph, mutual=False):
    edges = graph.edges
    n = len(edges)
    indegree = edges.sum(axis=0)
    degree_order = np.sort(indegree)
    n_edges = int(indegree.sum())
    union = edges & edges.T if mutual else edges | edges.T
    undirected = union.astype(np.int64)
    degree = undirected.sum(axis=1)
    numerator = ((undirected @ undirected) * undirected).sum(axis=1)
    local = np.divide(numerator, degree * (degree - 1), out=np.zeros(n), where=degree >= 2)
    n_components, assignment = connected_components(csr_matrix(union), directed=False)
    kth = graph.kth[np.isfinite(graph.kth)]
    return dict(
        in_degree_gini=float(np.dot(2 * np.arange(1, n + 1) - n - 1, degree_order) / (n * n_edges)) if n_edges else np.nan,
        reciprocity=float((edges & edges.T).sum() / n_edges) if n_edges else np.nan,
        clustering=float(local.mean()), kth_distance_median=float(np.median(kth)) if len(kth) else np.nan,
        max_indegree=int(indegree.max()), largest_component_fraction=float(np.bincount(assignment).max() / n),
        n_nodes=n, n_full_k=len(kth), n_partial=int(((graph.counts > 0) & ~np.isfinite(graph.kth)).sum()),
        coverage=len(kth) / n, n_isolated=int((degree == 0).sum()), n_edges=n_edges,
        n_components=n_components, ties=graph.ties,
        top_decile_indegree_share=float(degree_order[-int(np.ceil(n / 10)):].sum() / n_edges) if n_edges else np.nan,
    )


def graph_variants(distances, ids, tie, config, alternate_tie=None):
    cfg = config['gower']
    for rep, distance in distances.items():
        if rep.startswith('R2'):
            continue
        valid = candidates(distance, ids, ids)
        for k in (cfg['k_primary'], *cfg['k_sensitivity']):
            if '/' in rep and not rep.endswith('/primary') and k != cfg['k_primary']:
                continue
            graph = neighbors(distance, valid, tie, k)
            yield rep, k, graph_statistics(graph)
            if alternate_tie is not None:
                yield rep + '/alternate_tie', k, graph_statistics(neighbors(distance, valid, alternate_tie, k))
                yield rep + '/mutual', k, graph_statistics(graph, mutual=True)


def max_test(observed, draws, expected, *, bilateral=False, alpha=.05):
    """Symmetric standardization and leave-observed-out Monte Carlo tails."""
    observed = np.asarray(observed, float)
    matrix = np.asarray(draws, float).reshape(len(draws), len(observed))
    full = np.vstack((observed, matrix))
    complete = len(draws) == expected and np.isfinite(full).all()
    rows = []
    for j, value in enumerate(observed):
        null = matrix[np.isfinite(matrix[:, j]), j]
        summary = quantiles(null, (.025, .50, .95, .975))
        rows.append(dict(observed=value, n_valid=len(null), n_expected=expected,
                         status='COMPLETE' if complete else 'INCONCLUSIVE_NULL_INCOMPLETE',
                         effect=value - summary.get('p50', np.nan), **summary))
    if not complete:
        return rows
    center, scale = np.median(full, axis=0), full.std(axis=0)
    eligible = np.ptp(full, axis=0) > 1e-12 * np.maximum(np.abs(full).max(axis=0), np.finfo(float).tiny)
    z = np.divide(full - center, scale, out=np.zeros_like(full), where=eligible)
    statistic = np.abs(z) if bilateral else z
    maxima = statistic[1:, eligible].max(axis=1) if eligible.any() else np.zeros(expected)
    critical = np.sort(maxima)[min(expected - 1, max(0, int(np.ceil((1 - alpha) * (expected + 1)) - 1)))]
    for j, row in enumerate(rows):
        adjusted = (1 + np.count_nonzero(maxima >= statistic[0, j])) / (expected + 1)
        raw = (1 + np.count_nonzero(statistic[1:, j] >= statistic[0, j])) / (expected + 1)
        row.update(p_adj=adjusted if eligible[j] else None, p_raw=raw if eligible[j] else None,
                   envelope=center[j] + scale[j] * critical if eligible[j] else None,
                   envelope_low=center[j] - scale[j] * critical if bilateral and eligible[j] else None,
                   status='COMPLETE' if eligible[j] else 'NOT_INFORMATIVE_CONSTANT')
    return rows


def contiguous_prefix(rows, alpha):
    for index, row in enumerate(rows):
        if row.get('p_adj') is None or row['p_adj'] > alpha:
            return index
    return len(rows)


def permuted_bundle(bundle, seed, strata=None):
    import pandas as pd
    from dataclasses import replace

    if strata is not None and (not strata.index.equals(bundle.values.index) or strata.isna().any()):
        raise ValueError('INVALID_PROTOCOL_STRATA')
    groups = [np.arange(len(bundle.values))] if strata is None else list(strata.groupby(strata).indices.values())
    result = bundle.values.copy()
    rng = np.random.default_rng(seed)
    observed = bundle.observed.to_numpy()
    possible = 0
    for j in range(result.shape[1]):
        for group in groups:
            pos = np.asarray(group)[observed[group, j]]
            values = result.iloc[pos, j].to_numpy(copy=True)
            if len(pos) > 1 and len(pd.unique(values)) > 1:
                possible += len(pos)
                result.iloc[pos, j] = rng.permutation(values)
    fraction = possible / observed.sum() if observed.any() else 0.
    return replace(bundle, values=result), fraction
