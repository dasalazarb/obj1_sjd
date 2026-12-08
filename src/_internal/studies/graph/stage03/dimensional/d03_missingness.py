"""Availability, held-out recovery, and paired stress under artificial masking."""
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from ...stage02.s02_reconstruction_data import child_seed
from .d03_geometry import MFA, ObservedGower, encode, thresholds
from .d03_statistics import candidates, neighbors, overlap, pair_rho, quantiles, rho, tie_ranks

FIT_ERRORS = (ValueError, RuntimeError, ArithmeticError, KeyError, np.linalg.LinAlgError)


def reason(exc):
    # Never serialize values or patient identifiers that might appear in errors.
    code = str(exc).split(':', 1)[0]
    return code if code.isascii() and code.replace('_', '').isalnum() and code.isupper() else type(exc).__name__


def mask_distance(bundle, allow_unknown, *, groups=None, reasons=False):
    observed = bundle.observed.to_numpy()
    eligible = (bundle.eligible(allow_unknown) | bundle.observed).to_numpy()
    if reasons:
        observed = bundle.reasons.to_numpy()
        eligible = np.ones_like(eligible)
    weights = np.ones(observed.shape[1])
    if groups is not None:
        weights = (1. / groups.map(groups.value_counts())).to_numpy()
    shared = eligible[:, None, :] & eligible[None, :, :]
    denominator = shared @ weights
    mismatch = observed[:, None, :] != observed[None, :, :]
    return np.divide((mismatch & shared) @ weights, denominator, where=denominator > 0,
                     out=np.full(denominator.shape, np.nan))


def inventory(model):
    b = model.panel.bundle
    eligible = b.eligible(model.settings['allow_unknown']) | b.observed
    domains = model.scaler.audit.set_index('source').qc_domain
    audit, distribution = [], []
    groups = [('source', name, [name]) for name in b.values]
    groups += [('domain', name, block.index) for name, block in domains.groupby(domains)]
    groups.append(('panel', 'ALL', b.values.columns))
    for level, name, columns in groups:
        obs, e = b.observed[columns], eligible[columns]
        opportunity = b.opportunity[columns]
        reasons = b.reasons[columns]
        audit.append(dict(level=level, name=name, n_cells=obs.size, n_observed=int(obs.to_numpy().sum()),
                          n_eligible=int(e.to_numpy().sum()), n_patients=len(obs),
                          n_applicable=int(b.applicability[columns].eq('APPLICABLE').to_numpy().sum()),
                          n_unknown=int(b.applicability[columns].eq('UNKNOWN').to_numpy().sum()),
                          n_opportunity_known=int(opportunity.notna().to_numpy().sum()),
                          n_opportunity_present=int(opportunity.fillna(False).to_numpy().sum()),
                          **{key: int(reasons.eq(key).to_numpy().sum()) for key in
                             ('NOT_APPLICABLE', 'PROTOCOL_DESIGN', 'VISIT_TYPE',
                              'POTENTIALLY_INFORMATIVE', 'INDETERMINATE')}))
        if level != 'source':
            fraction = obs.sum(axis=1) / e.sum(axis=1).replace(0, np.nan)
            distribution.append(dict(level=level, name=name, n=int(fraction.notna().sum()),
                                     **quantiles(fraction, (0, .10, .25, .50, .75, .90, 1))))
    observed = b.observed.to_numpy(int)
    pairs = observed.T @ observed
    cooccurrence = []
    for left, right in combinations_with_replacement(domains.unique(), 2):
        a, z = (np.flatnonzero(domains.reindex(b.values.columns).eq(domain)) for domain in (left, right))
        block = pairs[np.ix_(a, z)]
        values = block[np.triu_indices_from(block, 1)] if left == right else block.ravel()
        cooccurrence.append(dict(left_domain=left, right_domain=right, n_source_pairs=len(values),
                                 n_patients=len(observed), **quantiles(values / len(observed))))
    return audit, distribution, cooccurrence


def association(model, mfa, ds, config, profile, protocol, ties):
    b = model.panel.bundle
    ids = b.values.index
    settings = config['association']
    count = settings[f'{profile}_permutations']
    seed = config['seed']
    support = b.observed.mean(axis=1).to_numpy()
    high = support >= np.quantile(support, config['masking']['high_support_quantile'])
    rng = np.random.default_rng(child_seed(seed, 'association'))
    permutations = [rng.permutation(len(ids)) for _ in range(count)]
    within = []
    if protocol is not None:
        groups = list(protocol.groupby(protocol).indices.values())
        for _ in range(count):
            positions = np.arange(len(ids))
            for group in groups:
                positions[group] = rng.permutation(group)
            within.append(positions)
    domains = model.scaler.audit.set_index('source').qc_domain.reindex(b.values.columns)
    comparisons = {
        'MASK': mask_distance(b, model.settings['allow_unknown']),
        'MASK_DOMAIN_WEIGHTED': mask_distance(b, model.settings['allow_unknown'], groups=domains),
        'MASK_REASON': mask_distance(b, model.settings['allow_unknown'], reasons=True),
    }
    if protocol is not None:
        labels = protocol.to_numpy()
        comparisons['DESIGN'] = (labels[:, None] != labels[None, :]).astype(float)
    rows, primary, permutation_rows = [], [], []
    ks = (config['gower']['k_primary'], *config['gower']['k_sensitivity'])
    for rep, distance in ds.items():
        if rep.startswith('R3_OBS/') and not rep.endswith('/primary'):
            continue
        rep = rep.split('/')[0]
        valid = candidates(distance, ids, ids)
        graph = neighbors(distance, valid, ties, ks[0])
        if rep.startswith('R2'):
            metric = mfa.scores80 if rep == 'R2_MFA' else mfa.weighted.to_numpy()
            centrality = {'CENTER_L2': np.linalg.norm(metric - metric.mean(axis=0), axis=1)}
        else:
            available = np.where(valid, distance, np.nan)
            centrality = {
                'MEAN_DISTANCE': np.divide(np.nansum(available, axis=1), valid.sum(axis=1),
                                           out=np.full(len(ids), np.nan), where=valid.any(axis=1)),
                'MEDIAN_DISTANCE': np.array([np.median(row[ok]) if ok.any() else np.nan for row, ok in zip(distance, valid)]),
                'K_DISTANCE': graph.kth,
            }
        for metric, values in centrality.items():
            for comparison, profile_values in (
                ('OBSERVED_FRACTION', support),
                ('MEAN_SHARED_SUPPORT', (b.observed.to_numpy(int) @ b.observed.to_numpy(int).T).mean(axis=1) / b.values.shape[1]),
            ):
                value, n = rho(values, profile_values)
                rows.append(dict(representation=rep, comparison=comparison, statistic=metric, value=value, n_nodes=n))
        if protocol is None:
            rows.append(dict(representation=rep, comparison='DESIGN', status='NOT_ESTIMABLE',
                             reason='NOT_ESTIMABLE_DESIGN_METADATA'))
        else:
            sizes = protocol.map(protocol.value_counts()).to_numpy()
            chance = (sizes - 1) / (len(ids) - 1)
            same = (graph.edges & (comparisons['DESIGN'] == 0)).sum(axis=1)
            count_edges = graph.edges.sum(axis=1)
            usable = count_edges > 0
            enrichment = same[usable] / count_edges[usable] - chance[usable]
            rows.append(dict(representation=rep, comparison='DESIGN', statistic='NEIGHBOR_ENRICHMENT',
                             value=enrichment.mean() if len(enrichment) else np.nan, n_nodes=len(enrichment)))
        for comparison, other in comparisons.items():
            value, n = pair_rho(distance, other)
            high_value, high_n = pair_rho(distance[np.ix_(high, high)], other[np.ix_(high, high)])
            row = dict(representation=rep, comparison=comparison, statistic='PAIR_SPEARMAN', value=value, n_pairs=n,
                       high_support_value=high_value, high_support_pairs=high_n,
                       status='COMPLETE' if np.isfinite(value) else 'NOT_ESTIMABLE')
            rows.append(row)
            if comparison in ('MASK', 'DESIGN') and rep != 'R2_MFA_FULL':
                primary.append(row)
                for scheme, schedule in [('UNRESTRICTED', permutations), ('WITHIN_PROTOCOL', within if comparison == 'MASK' else [])]:
                    statistics = []
                    for j, order in enumerate(schedule):
                        r, pairs = pair_rho(distance, other[np.ix_(order, order)])
                        statistics.append(r)
                        permutation_rows.append(dict(representation=rep, comparison=comparison, scheme=scheme,
                                                     permutation=j, n_pairs=pairs, rho=r))
                    if statistics and np.isfinite(value) and np.isfinite(statistics).all():
                        p = (1 + (np.abs(statistics) >= abs(value)).sum()) / (1 + len(statistics))
                        row['p_raw' if scheme == 'UNRESTRICTED' else 'p_within_protocol'] = p
            if comparison in ('MASK', 'DESIGN'):
                for k in ks:
                    rows.extend(dict(representation=rep, comparison=comparison, statistic='NEIGHBOR_OVERLAP', **r)
                                for r in overlap(distance, other, ids, ids, ties, k))
        if rep == 'R3_OBS':
            for k in ks:
                rows.extend(dict(representation=rep, comparison='R3_IMPUTED', statistic='NEIGHBOR_OVERLAP', **r)
                            for r in overlap(distance, ds['R3_IMPUTED'], ids, ids, ties, k))
    adjusted = 0.
    for i, row in enumerate(sorted(primary, key=lambda r: r.get('p_raw', 1.))):
        adjusted = max(adjusted, min(1., (len(primary) - i) * row.get('p_raw', 1.)))
        if 'p_raw' in row:
            row['p_holm'] = adjusted
    return rows, permutation_rows


def masking_plan(bundle, train, seed, mechanism, rate):
    rng = np.random.default_rng(seed)
    visible = bundle.observed & bundle.eligible()
    hidden = np.zeros(bundle.values.shape, bool)
    for i, available in enumerate(visible.to_numpy()):
        columns = np.flatnonzero(available)
        if mechanism == 'MCAR':
            hidden[i, rng.choice(columns, size=int(np.rint(rate * len(columns))), replace=False)] = True
        else:
            # Choose a donor near the requested rate. Keep its actual missing pattern.
            eligible_missing = train.eligible().to_numpy() & ~train.observed.to_numpy()
            intersections = eligible_missing & available
            rates = intersections.sum(axis=1) / max(1, len(columns))
            closest = np.flatnonzero(np.isclose(abs(rates - rate), abs(rates - rate).min()))
            hidden[i] = intersections[rng.choice(closest)]
    mask = pd.DataFrame(hidden, index=bundle.values.index, columns=bundle.values.columns)
    return bundle.hide(mask), hidden.sum(axis=1), visible.sum(axis=1).to_numpy()


def mask_features(bundle):
    return np.column_stack((bundle.observed, bundle.applicability.eq('APPLICABLE'),
                            bundle.applicability.eq('UNKNOWN'), bundle.observed.mean(axis=1)))


def heldout(model, config, profile, protocol):
    b = model.panel.bundle
    ids = b.values.index
    settings = config['association']
    seed = config['seed']
    folds = settings['folds']
    mask_config = config['masking']
    experiments = [(mechanism, rate, j) for mechanism in mask_config['mechanisms']
                   for rate in mask_config['rates'] for j in range(mask_config[f'{profile}_repeats'])]
    high = b.observed.mean(axis=1) >= b.observed.mean(axis=1).quantile(mask_config['high_support_quantile'])
    cv, results = [], []
    if len(ids) < folds:
        return [dict(status='NOT_ESTIMABLE', reason='INSUFFICIENT_FOLD_SUPPORT')], results
    k = config['gower']['k_primary']
    _, relative, total, domains = next(thresholds(config))
    for fold, (train, test) in enumerate(KFold(folds, shuffle=True, random_state=child_seed(seed, 'cv')).split(ids)):
        test_ids = ids[test]
        label = dict(fold=fold, n_train=len(train), n_test=len(test))
        try:
            ref = model.training_subset(ids[train])
        except FIT_ERRORS as exc:
            cv.append(dict(**label, status='NOT_ESTIMABLE', reason=reason(exc)))
            results.extend(dict(**label, mechanism=mechanism, target_rate=rate, replicate=j,
                                representation=rep, status='NOT_ESTIMABLE', reason=reason(exc))
                           for mechanism, rate, j in experiments for rep in ('R2_MFA', 'R3_OBS'))
            continue
        train_bundle, test_bundle = ref.panel.bundle, b.slice(rows=test_ids)
        test_ids = test_ids[high.loc[test_ids].to_numpy()]
        held = b.slice(rows=test_ids)
        tie = tie_ranks(test_ids, ids[train], seed)
        mfa_error = None
        try:
            imputer = ref.fit_imputer('I0', child_seed(seed, 'heldout', fold))
            raw = encode(ref, imputer, train_bundle, 0)
            mfa = MFA.fit(ref, raw)
            q = mfa.qc['n_components']
            target = mfa.project(ref, encode(ref, imputer, test_bundle, 0))[:, :q]
            reference = mfa.scores[:, :q]
            train_mask, test_mask = (mask_features(x) for x in (train_bundle, test_bundle))
            predictors = [('MASK', train_mask, test_mask)]
            if protocol is not None:
                groups = protocol.iloc[train].unique()
                a, z = (protocol.iloc[x].to_numpy()[:, None] == groups for x in (train, test))
                predictors += [('PROTOCOL', a, z), ('MASK_PROTOCOL', np.column_stack((a, train_mask)),
                                np.column_stack((z, test_mask)))]
            sst = float(np.square(target - reference.mean(axis=0)).sum())
            for name, x, y in predictors:
                predicted = Ridge(alpha=settings['ridge_alpha']).fit(x, reference).predict(y)
                sse = float(np.square(target - predicted).sum())
                cv.append(dict(**label, model=name, rank=q, sse=sse, sst=sst, r2=1 - sse / sst if sst else np.nan,
                               status='COMPLETE' if sst else 'NOT_ESTIMABLE'))
            base = target[high.loc[ids[test]].to_numpy()]
        except FIT_ERRORS as exc:
            mfa_error = reason(exc)
            cv.append(dict(**label, status='NOT_ESTIMABLE', reason=mfa_error))
        gower_error = None
        try:
            gower = ObservedGower.fit(train_bundle, ref.scaler, ref.settings)
            gower_base = gower.distance(held, train_bundle).threshold(relative, total, domains)
        except FIT_ERRORS as exc:
            gower_error = reason(exc)
        for mechanism, rate, j in experiments:
            tag = dict(**label, mechanism=mechanism, target_rate=rate, replicate=j, n_receivers=len(test_ids))
            if not len(test_ids):
                results.extend(dict(**tag, representation=rep, status='NOT_ESTIMABLE', reason='NO_HIGH_SUPPORT_HOLDOUT')
                               for rep in ('R2_MFA', 'R3_OBS'))
                continue
            hidden, n_hidden, n_visible = masking_plan(held, train_bundle, child_seed(seed, 'masking', fold, mechanism, rate, j),
                                                      mechanism, rate)
            tag.update(actual_rate=n_hidden.sum() / max(1, n_visible.sum()), n_visible=int(n_visible.sum()),
                       n_hidden=int(n_hidden.sum()))
            try:
                if gower_error:
                    raise ValueError(gower_error)
                masked_gower = gower.distance(hidden, train_bundle).threshold(relative, total, domains)
                valid = np.isfinite(gower_base) & np.isfinite(masked_gower)
                delta = np.where(valid, np.abs(gower_base - masked_gower), 0.)
                counts = valid.sum(axis=1)
                results.extend(mask_summary(tag, 'R3_OBS', gower_base, masked_gower, test_ids, ids[train], tie, k,
                                            np.divide(delta.sum(axis=1), counts, out=np.full(len(counts), np.nan),
                                                      where=counts > 0)))
            except FIT_ERRORS as exc:
                results.append(dict(**tag, representation='R3_OBS', status='NOT_ESTIMABLE', reason=reason(exc)))
            try:
                if mfa_error:
                    raise ValueError(mfa_error)
                projected = mfa.project(ref, encode(ref, imputer, hidden, 0))[:, :q]
                change = np.linalg.norm(projected, axis=1) - np.linalg.norm(base, axis=1)
                scale = np.median(pdist(reference))
                displacement = np.linalg.norm(projected - base, axis=1) / scale
                tag_mfa = dict(**tag, fraction_toward_center=(change < 0).mean(),
                               **{'center_change_' + key: val for key, val in quantiles(change).items()})
                results.extend(mask_summary(tag_mfa, 'R2_MFA', cdist(base, reference), cdist(projected, reference),
                                            test_ids, ids[train], tie, k, displacement))
            except FIT_ERRORS as exc:
                results.append(dict(**tag, representation='R2_MFA', status='NOT_ESTIMABLE', reason=reason(exc)))
    for name in sorted({row.get('model') for row in cv} - {None}):
        valid = [row for row in cv if row.get('model') == name and row['status'] == 'COMPLETE']
        sse, sst = (sum(row[key] for row in valid) for key in ('sse', 'sst'))
        cv.append(dict(fold='AGGREGATE', model=name, n_folds=len(valid), sse=sse, sst=sst,
                       r2=1 - sse / sst if sst else np.nan, status='COMPLETE' if len(valid) == folds else 'NOT_ESTIMABLE',
                       **{'fold_r2_' + key: val for key, val in quantiles([r['r2'] for r in valid]).items()}))
    return cv, results


def mask_summary(tag, rep, before, after, ids, train, tie, k, displacement):
    pre, post = (neighbors(x, candidates(x, ids, train), tie, k) for x in (before, after))
    return [dict(**tag, representation=rep, **row,
                 n_displacement=int(np.isfinite(displacement).sum()),
                 n_pairs_lost=int(np.isfinite(before).sum() - np.isfinite(after).sum()),
                 **{'displacement_' + key: val for key, val in quantiles(displacement, (.5, .9, .95)).items()},
                 **{'k_distance_change_' + key: val for key, val in quantiles(post.kth - pre.kth, (.5, .9, .95)).items()})
            for row in overlap(before, after, ids, train, tie, k)]
