"""Structural nulls sharing the same permuted baseline across representations."""
from dataclasses import replace

import numpy as np

from ...stage02.s02_focused_geometry import gower_observed
from ...stage02.s02_reconstruction_data import child_seed, fingerprint
from .d03_geometry import GeometryModel, MFA, ObservedGower, encode, thresholds
from .d03_missingness import FIT_ERRORS, reason
from .d03_statistics import METRICS, contiguous_prefix, graph_variants, max_test, permuted_bundle


def observed_distances(support, config):
    return {f'R3_OBS/{key}': support.threshold(relative, total, domains)
            for key, relative, total, domains in thresholds(config)}


def null_attempt(model, config, protocol, null, index, tie, reference_eligible):
    seed = child_seed(config['seed'], 'structural_null', config['panel'], null, index)
    bundle, permutable = permuted_bundle(model.panel.bundle, seed, protocol if null == 'N1' else None)
    mask_checksum = fingerprint(bundle.observed.to_numpy().tolist(), bundle.applicability.to_numpy().tolist(),
                                bundle.opportunity.astype('string').fillna('').to_numpy().tolist(),
                                bundle.reasons.to_numpy().tolist())
    marginal_checksum = fingerprint([sorted(bundle.values[name].dropna().tolist()) for name in bundle.values])
    ids = bundle.values.index
    tag = dict(null=null, b=index, seed=seed, permutable=permutable,
               masks_sha256=mask_checksum, marginal_sha256=marginal_checksum)
    attempts, graphs, eigen = [], [], []
    try:
        fitted = GeometryModel(replace(model.panel, bundle=bundle), model.reviews)
    except FIT_ERRORS as exc:
        return dict(attempts=[dict(**tag, representation=rep, status='TECHNICAL_INVALID', reason=reason(exc))
                              for rep in ('R2_MFA', 'R3_OBS', 'R3_IMPUTED')], graphs=[], eigen=[])
    try:
        fitted_gower = ObservedGower.fit(bundle, fitted.scaler, fitted.settings)
        observed = observed_distances(fitted_gower.distance(bundle), config)
        if any(not np.array_equal(np.isfinite(distance), reference_eligible[key]) for key, distance in observed.items()):
            raise ValueError('OBSERVED_NULL_SUPPORT_CHANGED')
        graphs.extend(graph_records(observed, ids, tie, config, tag))
        attempts.append(dict(**tag, representation='R3_OBS', status='COMPLETE',
                             n_active=len(fitted_gower.active)))
    except FIT_ERRORS as exc:
        attempts.append(dict(**tag, representation='R3_OBS', status='TECHNICAL_INVALID', reason=reason(exc)))
    try:
        imputer = fitted.fit_imputer('I0', child_seed(seed, 'I0'))
        raw = encode(fitted, imputer, bundle, 0)
    except FIT_ERRORS as exc:
        attempts.extend(dict(**tag, representation=rep, status='TECHNICAL_INVALID', reason=reason(exc))
                        for rep in ('R2_MFA', 'R3_IMPUTED'))
        return dict(attempts=attempts, graphs=graphs, eigen=eigen)
    try:
        mfa = MFA.fit(fitted, raw)
        values, fractions = mfa.pca.explained_variance_, mfa.pca.explained_variance_ratio_
        rank = int(np.linalg.matrix_rank(mfa.weighted.to_numpy() - mfa.pca.mean_))
        clinical = 'CLINICAL_QC_FLAG' if mfa.qc['reasons'] else 'CLEAR'
        eigen = [dict(**tag, pc=j, rank=rank, eigenvalue=value, explained_fraction=fraction, status='COMPLETE')
                 for j, (value, fraction) in enumerate(zip(values, fractions), 1)]
        attempts.append(dict(**tag, representation='R2_MFA', status='COMPLETE', clinical_qc=clinical,
                             qc_flags=mfa.qc['reasons'], rank=rank))
    except FIT_ERRORS as exc:
        attempts.append(dict(**tag, representation='R2_MFA', status='TECHNICAL_INVALID', reason=reason(exc)))
    try:
        imputed, _ = gower_observed(fitted, raw)
        graphs.extend(graph_records({'R3_IMPUTED': imputed}, ids, tie, config, tag))
        attempts.append(dict(**tag, representation='R3_IMPUTED', status='COMPLETE'))
    except FIT_ERRORS as exc:
        attempts.append(dict(**tag, representation='R3_IMPUTED', status='TECHNICAL_INVALID', reason=reason(exc)))
    return dict(attempts=attempts, graphs=graphs, eigen=eigen)


def graph_records(distances, ids, tie, config, tag):
    return [dict(**tag, representation=rep, k=k, **stats)
            for rep, k, stats in graph_variants(distances, ids, tie, config)]


def null_stage(model, mfa, distances, protocol, tie, config, profile, cache):
    n = config['null'][f'{profile}_permutations']
    alpha = config['null']['alpha']
    primary_k = config['gower']['k_primary']
    coverage = config['gower']['min_node_coverage_for_global_claim']
    ids = model.panel.bundle.values.index
    real = {(rep, k): row for rep, k, row in graph_variants(distances, ids, tie, config)}
    eligibility = {key: np.isfinite(d) for key, d in distances.items() if key.startswith('R3_OBS/')}
    tables = {name: [] for name in ('null_attempts', 'null_eigenspectra', 'parallel_analysis',
                                   'graph_null_statistics', 'graph_null_draws')}
    decisions = {}
    for null in ('N0', 'N1'):
        if null == 'N1' and (protocol is None or not protocol.duplicated(keep=False).any()):
            tables['null_attempts'].extend(dict(null=null, representation=rep, status='NOT_ESTIMABLE',
                                               reason='NOT_ESTIMABLE_DESIGN_METADATA_OR_STRATUM_SUPPORT')
                                           for rep in ('R2_MFA', 'R3_OBS', 'R3_IMPUTED'))
            continue
        results = [cache(f'{null}_{j:03d}', lambda: null_attempt(model, config, protocol, null, j, tie, eligibility))
                   for j in range(n)]
        attempts = [r for result in results for r in result['attempts']]
        tables['null_attempts'].extend(attempts)
        tables['null_eigenspectra'].extend(r for result in results for r in result['eigen'])
        spectra = [r['eigen'] for r in results if r['eigen']]
        clean_b = {r['b'] for r in attempts if r.get('clinical_qc') ==
                   ('CLINICAL_QC_FLAG' if mfa.qc['reasons'] else 'CLEAR')}
        for sensitivity, observed, field, subset, expected in (
            ('PRIMARY', mfa.pca.explained_variance_, 'eigenvalue', spectra, n),
            ('TRACE_NORMALIZED', mfa.pca.explained_variance_ratio_, 'explained_fraction', spectra, n),
            ('QC_CONDITIONED_DESCRIPTIVE', mfa.pca.explained_variance_, 'eigenvalue',
             [s for s in spectra if s[0]['b'] in clean_b], len(clean_b)),
        ):
            rows = max_test(observed, [[r[field] for r in draw] for draw in subset], expected or n, alpha=alpha)
            q = contiguous_prefix(rows, alpha)
            tables['parallel_analysis'].extend(
                dict(representation='R2_MFA', null=null, sensitivity=sensitivity, pc=j, q_null=q,
                     selected_prefix=j <= q and profile == 'screen' and sensitivity == 'PRIMARY',
                     explained_fraction=mfa.pca.explained_variance_ratio_[j - 1], **row)
                for j, row in enumerate(rows, 1))
            if sensitivity == 'PRIMARY':
                decisions[null, 'R2_MFA'] = family_state(rows, q > 0, True, bool(mfa.qc['reasons']), q)
        for (rep, k), observed in real.items():
            draw_rows = [g for r in results for g in r['graphs'] if (g['representation'], g['k']) == (rep, k)]
            adequate = observed['coverage'] >= coverage and all(g['coverage'] >= coverage for g in draw_rows)
            tests = max_test([observed[m] for m in METRICS], [[g[m] for m in METRICS] for g in draw_rows],
                             n, bilateral=True, alpha=alpha)
            for metric, row in zip(METRICS, tests):
                if not adequate:
                    row.update(status='INSUFFICIENT_SUPPORT', p_adj=None, p_raw=None)
                tables['graph_null_statistics'].append(dict(null=null, representation=rep, k=k,
                    metric=metric, n_nodes=observed['n_nodes'], n_full_k=observed['n_full_k'],
                    coverage=observed['coverage'], direction='BILATERAL', **row))
            for g in draw_rows:
                tables['graph_null_draws'].extend(dict(null=null, b=g['b'], representation=rep, k=k,
                    metric=metric, value=g[metric], n_nodes=g['n_nodes'], n_nodes_eligible=g['n_full_k'],
                    status='COMPLETE' if g[metric] is not None else 'NOT_ESTIMABLE') for metric in METRICS)
            if k == primary_k and rep == 'R3_OBS/primary':
                signal = any(t.get('p_adj') is not None and t['p_adj'] <= alpha for t in tests)
                decisions[null, 'R3_OBS'] = family_state(tests, signal, adequate, False, None)
    result = {}
    for rep in ('R2_MFA', 'R3_OBS'):
        primary = decisions['N0', rep]
        sensitivity = decisions.get(('N1', rep), dict(status='NOT_ESTIMABLE_DESIGN_METADATA_OR_STRATUM_SUPPORT'))
        status = primary['status']
        if status == 'STRUCTURAL_CANDIDATE' and sensitivity['status'] == 'NULL_COMPATIBLE':
            status = 'DESIGN_SENSITIVE'
        result[rep] = dict(status='SMOKE_ONLY' if profile == 'smoke' else status,
                           q_null=0 if profile == 'smoke' else primary.get('q_null'), N0=primary, N1=sensitivity)
    return tables, result


def family_state(rows, significant, adequate, clinical, q):
    status = 'NULL_COMPATIBLE'
    if not adequate:
        status = 'INSUFFICIENT_SUPPORT'
    elif any(r['status'] == 'INCONCLUSIVE_NULL_INCOMPLETE' for r in rows):
        status = 'INCONCLUSIVE_NULL_INCOMPLETE'
    elif significant:
        status = 'CLINICAL_QC_REVIEW' if clinical else 'STRUCTURAL_CANDIDATE'
    return dict(status=status, q_null=q)
