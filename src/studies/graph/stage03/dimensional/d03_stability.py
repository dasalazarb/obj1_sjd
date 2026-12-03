"""Crossed sampling/reconstruction experiments with aligned patient subspaces."""
from itertools import combinations, product
from time import monotonic

import numpy as np
from scipy.linalg import subspace_angles
from sklearn.metrics import pairwise_distances

from ...stage02.s02_focused_geometry import gower_observed
from ...stage02.s02_reconstruction_data import child_seed
from ...stage02.s02_resampling import draw_indices
from .d03_geometry import MFA, ObservedGower, encode, thresholds
from .d03_missingness import FIT_ERRORS, reason
from .d03_statistics import candidates, graph_statistics, neighbors, overlap, pair_rho, quantiles, rho


def principal_angles(reference, refit, q):
    if q <= 0:
        raise ValueError('NO_NULL_SUPPORTED_RANK')
    if len(reference) != len(refit) or len(reference) <= q:
        raise ValueError('INSUFFICIENT_SHARED_PATIENTS')
    bases = [a[:, :q] - a[:, :q].mean(axis=0) for a in (reference, refit)]
    if any(np.linalg.matrix_rank(base) != q for base in bases):
        raise ValueError('INSUFFICIENT_COMMON_RANK')
    angles = subspace_angles(*bases)
    similarity = np.clip(np.mean(np.cos(angles) ** 2), 0., 1.)
    degrees = np.rad2deg(angles)
    return dict(similarity=similarity, projector_distance=np.sqrt(2 * q * (1 - similarity)),
                theta_max=degrees.max(), theta_median=np.median(degrees), theta_p90=np.quantile(degrees, .90)), degrees


def stability_plan(config, profile, n):
    settings = config['stability']
    methods = config['imputation']['screen_draws']
    positions = [draw_indices(n, settings['patient_fraction'], child_seed(config['seed'], '03a', 'subset', j),
                              'repeated_subsampling') for j in range(settings[f'{profile}_subsamples'])]
    yield 'E1', -1, np.arange(n), 'I0', 1
    for j, pos in enumerate(positions):
        yield 'E2', j, pos, 'I0', 1
    for method in ('I1', 'I6', 'I3', 'I4'):
        yield 'E3', -1, np.arange(n), method, 2 if profile == 'smoke' else methods[method]
    for (j, pos), method in product(enumerate(positions), ('I1', 'I6')):
        yield 'E4', j, pos, method, settings[f'{profile}_combined_draws_per_subset']


def fit_geometries(model, imputer, draw):
    raw = encode(model, imputer, model.panel.bundle, draw)
    fits, failures = {}, {}
    for rep, fit in (('R2_MFA', lambda: MFA.fit(model, raw)),
                     ('R3_IMPUTED', lambda: gower_observed(model, raw)[0])):
        try:
            fits[rep] = fit()
        except FIT_ERRORS as exc:
            failures[rep] = reason(exc)
    return fits, failures


def geometry_distance(value, q):
    if isinstance(value, MFA):
        return pairwise_distances(value.scores[:, :q] if q else value.weighted)
    return value


def compare_subspace(out, tag, a, b, q):
    label = dict(**tag, q=q, metric_space='PATIENT_SCORES', n_common=len(a))
    try:
        result, angles = principal_angles(a, b, q)
        out['subspace_stability'].append(dict(**label, **result, status='COMPLETE'))
        out['subspace_angles'].extend(dict(**label, angle_index=j, angle_deg=angle)
                                      for j, angle in enumerate(angles, 1))
    except FIT_ERRORS as exc:
        out['subspace_stability'].append(dict(**label, status='NOT_ESTIMABLE', reason=reason(exc)))


def compare_neighbors(out, tag, a, b, ids, tie, ks, support):
    correlation, pairs = pair_rho(a, b)
    for k in ks:
        aa, bb = (neighbors(x, candidates(x, ids, ids), tie, k) for x in (a, b))
        indegree_rho, _ = rho(aa.edges.sum(axis=0), bb.edges.sum(axis=0))
        ga, gb = (graph_statistics(g) for g in (aa, bb))
        common = candidates(a, ids, ids) & candidates(b, ids, ids)
        ca, cb = (neighbors(x, common, tie, k) for x in (a, b))
        node_overlap = (ca.edges & cb.edges).sum(axis=1) / k
        strata = {}
        for name, select in [('high', support >= np.quantile(support, .75)), ('low', support <= np.quantile(support, .25))]:
            values = node_overlap[select & (common.sum(axis=1) >= k)]
            strata[f'n_{name}_support'] = len(values)
            strata.update({f'{name}_support_{key}': val for key, val in quantiles(values).items()})
        for row in overlap(a, b, ids, ids, tie, k):
            out.append(dict(**tag, rho=correlation, n_rho_pairs=pairs, indegree_rho=indegree_rho,
                            clustering_change=gb['clustering'] - ga['clustering'], **row,
                            **(strata if row['candidate_policy'] == 'COMMON' else {})))


def compare_full_anchor(out, tag, full, refit, ids, tie, positions, ks):
    """Measure lost neighbors against the full anchor before restricting the candidate pool."""
    local = ids[positions]
    for k in ks:
        a = neighbors(full, candidates(full, ids, ids), tie, k)
        b = neighbors(refit, candidates(refit, local, local), tie[np.ix_(positions, positions)], k)
        available = (a.counts[positions] > 0) | (b.counts > 0)
        common = (a.edges[np.ix_(positions, positions)] & b.edges).sum(axis=1)[available]
        out.append(dict(**tag, k=k, candidate_policy='FULL_ANCHOR_UNCONDITIONED',
                        n_nodes=len(local), n_eligible=len(common), n_left_full=int((a.counts[positions] >= k).sum()),
                        n_right_full=int((b.counts >= k).sum()), status='COMPLETE' if len(common) else 'NOT_ESTIMABLE',
                        **quantiles(common / k)))


def stability_stage(model, anchor, distances, tie, config, profile, q, cache):
    bundle = model.panel.bundle
    n = len(bundle.values)
    _, relative, total, domains = next(thresholds(config))
    ks = (config['gower']['k_primary'], *config['gower']['k_sensitivity'])
    seed = config['seed']
    from .d03_reference import supplement
    anchor_seed = supplement.fit_seed(model, 'I0', 0)
    out = {name: [] for name in ('fit_manifest', 'subspace_stability', 'subspace_angles',
                                 'neighborhood_stability', 'imputation_sensitivity')}
    raw_support = bundle.observed.mean(axis=1).to_numpy()
    global_distance = {'R3_IMPUTED': distances['R3_IMPUTED'], 'R3_OBS': distances['R3_OBS/primary'],
                       'R2_MFA': geometry_distance(anchor, q)}
    for experiment, subset, pos, method, draws in stability_plan(config, profile, n):
        # All draws for one method and patient sample share the fitted imputer.
        def task():
            results = {name: [] for name in out}
            started = monotonic()
            ids = bundle.values.index[pos]
            local_tie = tie[np.ix_(pos, pos)]
            fit_seed = anchor_seed if experiment == 'E1' else child_seed(seed, 'stability', config['panel'], experiment, subset, method)
            label = dict(experiment=experiment, subset=subset, method=method, seed=fit_seed, n_train=len(pos))
            try:
                sample = model if experiment == 'E3' else model.training_subset(ids)
            except FIT_ERRORS as exc:
                reps = ('R2_MFA', 'R3_IMPUTED', 'R3_OBS') if experiment == 'E2' else ('R2_MFA', 'R3_IMPUTED')
                results['fit_manifest'].extend(dict(**label, draw=draw, representation=rep, status='NOT_ESTIMABLE',
                                                    reason=reason(exc)) for rep in reps for draw in range(draws))
                return results
            subset_bundle = sample.panel.bundle
            anchor_dist = {rep: distance[np.ix_(pos, pos)] for rep, distance in global_distance.items()}
            if experiment == 'E2':
                try:
                    gower = ObservedGower.fit(subset_bundle, sample.scaler, sample.settings)
                    fitted = gower.distance(subset_bundle).threshold(relative, total, domains)
                    compare_neighbors(results['neighborhood_stability'],
                                      dict(**label, draw=0, representation='R3_OBS', comparator='ANCHOR_RESTRICTED'),
                                      anchor_dist['R3_OBS'], fitted, ids, local_tie, ks, raw_support[pos])
                    compare_full_anchor(results['neighborhood_stability'],
                                        dict(**label, draw=0, representation='R3_OBS', comparator='ANCHOR_FULL'),
                                        global_distance['R3_OBS'], fitted, bundle.values.index, tie, pos, ks)
                    results['fit_manifest'].append(dict(**label, draw=0, representation='R3_OBS', status='COMPLETE'))
                except FIT_ERRORS as exc:
                    results['fit_manifest'].append(dict(**label, draw=0, representation='R3_OBS',
                                                        status='NOT_ESTIMABLE', reason=reason(exc)))
            try:
                imputer = sample.fit_imputer(method, fit_seed)
                fit_error = None
            except FIT_ERRORS as exc:
                fit_error = reason(exc)
            draws_by_rep = {rep: {} for rep in ('R2_MFA', 'R3_IMPUTED')}
            subset_i0 = {}
            if experiment == 'E4':
                try:
                    i0_seed = child_seed(seed, 'stability', config['panel'], 'E2', subset, 'I0')
                    subset_i0, _ = fit_geometries(sample, sample.fit_imputer('I0', i0_seed), 0)
                except FIT_ERRORS:
                    pass
            for draw in range(draws):
                try:
                    fits, failures = ({}, {rep: fit_error for rep in draws_by_rep}) if fit_error else fit_geometries(sample, imputer, draw)
                except FIT_ERRORS as exc:
                    fits, failures = {}, {rep: reason(exc) for rep in draws_by_rep}
                for rep, failure in failures.items():
                    results['fit_manifest'].append(dict(**label, draw=draw, representation=rep, status='NOT_ESTIMABLE',
                                                        reason=failure))
                for rep, current in fits.items():
                    tags = dict(**label, draw=draw, representation=rep)
                    row = dict(**tags, status='COMPLETE')
                    if rep == 'R2_MFA':
                        row.update(clinical_qc=current.qc['status'],
                                   variable_metric='NOT_COMPARABLE_VARIABLE_METRIC' if any(
                                       model.scaler.columns[name].reference != sample.scaler.columns[name].reference
                                       for name in model.scaler.columns) else 'PATIENT_SPACE_PRIMARY',
                                   variables_with_weight_change=int((~np.isclose(anchor.weights, current.weights)).sum()))
                        compare_subspace(results, dict(**tags, comparator='ANCHOR_RESTRICTED'), anchor.scores[pos], current.scores, q)
                    fitted = geometry_distance(current, q)
                    if experiment == 'E1':
                        row['deterministic_equal'] = bool(np.allclose(fitted, anchor_dist[rep], rtol=1e-8, atol=1e-10))
                        if not row['deterministic_equal']:
                            row.update(status='TECHNICAL_INVALID', reason='DETERMINISTIC_REPLAY_MISMATCH')
                    results['fit_manifest'].append(row)
                    draws_by_rep[rep][draw] = current
                    compare_neighbors(results['neighborhood_stability'], dict(**tags, comparator='ANCHOR_RESTRICTED'),
                                      anchor_dist[rep], fitted, ids, local_tie, ks, raw_support[pos])
                    if len(pos) < n:
                        compare_full_anchor(results['neighborhood_stability'], dict(**tags, comparator='ANCHOR_FULL'),
                                            global_distance[rep], fitted, bundle.values.index, tie, pos, ks)
                    if experiment in ('E3', 'E4'):
                        comparators = {'ANCHOR_RESTRICTED': anchor_dist[rep]}
                        if rep == 'R3_IMPUTED':
                            comparators['R3_OBS'] = anchor_dist['R3_OBS']
                        if rep in subset_i0:
                            comparators['SUBSET_I0'] = geometry_distance(subset_i0[rep], q)
                            if rep == 'R2_MFA':
                                compare_subspace(results, dict(**tags, comparator='SUBSET_I0'),
                                                 subset_i0[rep].scores, current.scores, q)
                        for name, baseline in comparators.items():
                            compare_neighbors(results['imputation_sensitivity'], dict(**tags, comparator=name),
                                              baseline, fitted, ids, local_tie, ks, raw_support[pos])
            if experiment in ('E3', 'E4'):
                for rep, fitted in draws_by_rep.items():
                    for a, b in combinations(fitted, 2):
                        tag = dict(**label, draw=a, draw_comparator=b, representation=rep, comparator='SAME_FIT_DRAW')
                        compare_neighbors(results['imputation_sensitivity'], tag, geometry_distance(fitted[a], q),
                                          geometry_distance(fitted[b], q), ids, local_tie, ks, raw_support[pos])
                        if rep == 'R2_MFA':
                            compare_subspace(results, tag, fitted[a].scores, fitted[b].scores, q)
            elapsed = monotonic() - started
            for row in results['fit_manifest']:
                row['fit_group_elapsed_seconds'] = elapsed
            return results
        rows = cache(f'{experiment}_{subset}_{method}', task)
        for name, entries in rows.items():
            out[name].extend(entries)
    return out
