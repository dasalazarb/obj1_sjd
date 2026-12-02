"""Corrected COMMON geometry; no calls to legacy R2/R3 scaling."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.metrics import pairwise_distances

from . import s02_legacy as legacy
from .s02_feature_registry import eligible_domain_map
from .s02_observed_scaling import representation_qc, variance_by_feature
from .s02_reconstruction_data import NotEstimable, encode_completed
from .s02_representations import Space, metric_mds

DOMAINS = ('GLANDULAR', 'HISTOPATHOLOGY', 'IMMUNOLOGY', 'SYSTEMIC_LABS', 'IMAGING', 'SYMPTOMS_QOL')
QC_DOMAINS = ('IMMUNOLOGY', 'SYSTEMIC_LABS', 'SALIVARY_GLAND', 'IMAGING', 'SYMPTOMS_QOL')


def require(condition, reason):
    if not condition:
        raise NotEstimable(reason)


def r2_registry(panel):
    mapped = eligible_domain_map(panel.registry, panel.encoded, purpose='exploratory')
    require(set(mapped.index) == set(panel.encoded), 'NOT_ESTIMABLE_COMMON_PANEL')
    require(mapped[['clinical_domain', 'subdomain', 'derivation_group']].notna().all().all(),
            'R2_INCOMPLETE_HIERARCHY')
    return mapped.loc[panel.encoded]


def hierarchical_matrix(scaled, meta):
    """Exactly one observed transform before the original three sigma levels."""
    require(set(scaled) == set(meta.index), 'R2_PANEL_MISMATCH')
    matrix = scaled.copy()
    rows = []

    def normalize(names, level, key):
        x = matrix.loc[:, names].to_numpy()
        sigma = legacy._first_singular_value(x, str(key))
        if sigma > 0:
            matrix.loc[:, names] = x / sigma
        else:
            matrix.loc[:, names] = 0.
        rows.append(dict(level=level, block=str(key), n_features=len(names),
                         sigma1_before_weighting=sigma, weight_applied=1./sigma if sigma else 0.))
        return sigma

    for (domain, sub, construct), part in meta.groupby(['clinical_domain', 'subdomain', 'derivation_group']):
        normalize(part.index.tolist(), 'CONSTRUCT', (domain, sub, construct))
    for (domain, sub), part in meta.groupby(['clinical_domain', 'subdomain']):
        normalize(part.index.tolist(), 'SUBDOMAIN', (domain, sub))
    active = sum(normalize(part.index.tolist(), 'DOMAIN', domain) > 0
                 for domain, part in meta.groupby('clinical_domain'))
    require(active >= 2 and np.linalg.matrix_rank(matrix.to_numpy()) >= 2, 'R2_INSUFFICIENT_RANK')
    return matrix, pd.DataFrame(rows)


def pca_space(raw, matrix, weights, config):
    cap = config['pca']['max_components']
    limit = min(len(matrix)-1, matrix.shape[1])
    if cap is not None:
        limit = min(limit, int(cap))
    require(limit >= 2, 'R2_INSUFFICIENT_DIMENSIONS')
    probe = PCA(n_components=limit, random_state=config['random_seed']).fit(matrix)
    hits = np.flatnonzero(np.cumsum(probe.explained_variance_ratio_) >= config['pca']['variance_target'])
    require(len(hits) > 0, 'R2_PCA_TARGET_NOT_REACHED')
    pca = PCA(n_components=max(2, int(hits[0]+1)), random_state=config['random_seed']).fit(matrix)
    x = pca.transform(matrix)
    return Space(raw, x[:, :2], x, pairwise_distances(x), weights, 'observed_hierarchical_MFA', list(raw)), pca


def pca_qc(matrix, pca, audit, domains=QC_DOMAINS):
    contributions = variance_by_feature(matrix, audit)
    shares = contributions.groupby('construct').share.sum()
    eigen = pca.explained_variance_
    require(np.isfinite(eigen).all() and eigen.sum() > 0, 'R2_INVALID_PCA')
    squared = pd.DataFrame(pca.components_.T**2, index=matrix.columns)
    groups = squared.groupby(audit.set_index('encoded').loc[matrix.columns, 'qc_domain']).sum()
    by_pc = groups.stack().rename('squared_loading').reset_index()
    by_pc.columns = ['domain', 'pc', 'squared_loading']
    by_pc['pc'] += 1
    by_pc['retained_share'] = by_pc.squared_loading * by_pc.pc.map(dict(enumerate(eigen, 1))) / eigen.sum()
    by_domain = by_pc.groupby('domain').retained_share.sum()
    reasons = ['CONSTRUCT_ABOVE_10_PERCENT:' + str(c) for c in shares[shares > .10].index]
    reasons += ['DOMAIN_BELOW_1_PERCENT:' + d for d in domains if by_domain.get(d, 0.) < .01]
    reasons += ['UNEXPECTED_DOMAIN:' + d for d in set(by_domain.index)-set(domains)]
    return dict(status='QC_BLOCKED' if reasons else 'PASS', reasons=reasons,
                max_construct_share=float(shares.max()), n_components=pca.n_components_,
                explained_fraction=float(pca.explained_variance_ratio_.sum())), contributions.reset_index(), by_pc


def gower_observed(model, raw):
    """Numeric/typed indicator Gower with training-observed ranges only.

    No additional standardization; affine scaling cancels in a range ratio.
    Saturate pairwise contributions, never clinical values.
    """
    audit = model.scaler.audit.set_index('encoded')
    meta = model.panel.bundle.metadata
    require(meta.kind.ne('nominal').all() and meta.construct.is_unique and
            meta.encoded.map(len).eq(1).all(), 'GOWER_COMMON_CONTRACT_MISMATCH')
    observed = encode_completed(model.panel.bundle, model.panel.bundle.values.where(
        model.panel.bundle.observed), model.panel.encoded)
    n = len(raw)
    tri = np.triu_indices(n, 1)
    total = np.zeros((n, n))
    denom = 0.
    rows = []
    for name in raw:
        a = audit.loc[name]
        transform = model.scaler.columns[name]
        x = raw[name].to_numpy(float)
        v = observed[name].dropna().to_numpy(float)
        require(np.isfinite(x).all(), 'GOWER_INCOMPLETE_COMPLETION')
        if a.source in model.reviews:
            require((x >= 0).all(), 'GOWER_NEGATIVE_APPROVED_LOG_INPUT')
        if transform.reference is not None:
            x, v = np.log1p(x/transform.reference), np.log1p(v/transform.reference)
        if not a.estimable or len(v) == 0 or np.ptp(v) <= 0:
            rows.append(dict(encoded=name, construct=a.construct, domain=a.qc_domain, active=False,
                             mass=0., n_out_of_range=0, n_saturated_pairs=0, max_pre_saturation=0.))
            continue
        low, high = (0., 1.) if a.kind == 'binary' else (float(v.min()), float(v.max()))
        delta = np.abs(x[:, None] - x[None, :])/(high-low)
        clipped = np.minimum(delta, 1.)
        total += clipped
        denom += 1.
        rows.append(dict(encoded=name, construct=a.construct, domain=a.qc_domain, active=True,
                         mass=float(clipped[tri].sum()), range_low=low, range_high=high,
                         n_out_of_range=int(((x < low) | (x > high)).sum()),
                         n_saturated_pairs=int((delta[tri] > 1.).sum()),
                         max_pre_saturation=float(delta[tri].max())))
    audit_out = pd.DataFrame(rows)
    require(denom >= 2 and set(audit_out.loc[audit_out.active, 'domain']) == set(QC_DOMAINS),
            'GOWER_INSUFFICIENT_ACTIVE_DOMAINS')
    d = total/denom
    require(np.isfinite(d).all() and np.allclose(d, d.T) and np.allclose(np.diag(d), 0.)
            and d.min() >= 0 and d.max() <= 1 and d[tri].sum() > 0, 'GOWER_INVALID_DISTANCE')
    audit_out['distance_share'] = audit_out.mass/audit_out.mass.sum()
    audit_out['out_of_range_fraction'] = audit_out.n_out_of_range/n
    audit_out['saturated_pair_fraction'] = audit_out.n_saturated_pairs/len(tri[0])
    return d, audit_out


def fit_geometry(model, rep, method, seed, draw=0):
    panel = model.panel
    imp = model.fit_imputer(method, seed)
    if rep == 'R0':
        space, completed = model.space(imp, draw=draw)
        qc, tables = representation_qc(model, space, completed, QC_DOMAINS, domain_minimum=.01)
        return space, qc, tables
    completed = imp.transform(panel.bundle, draw=draw)
    raw = encode_completed(panel.bundle, completed.values, panel.encoded)
    require(np.isfinite(raw.to_numpy()).all(), 'INCOMPLETE_TYPED_REPRESENTATION')
    for source in model.reviews:
        require((completed.values[source] >= 0).all(), 'NEGATIVE_APPROVED_LOG_INPUT')
    if rep == 'R2':
        meta = r2_registry(panel)
        matrix, weights = hierarchical_matrix(model.scaler.transform(raw), meta)
        space, pca = pca_space(raw, matrix, weights, panel.config)
        qc, contributions, by_pc = pca_qc(matrix, pca, model.scaler.audit)
        return space, qc, {'feature_contribution.csv': contributions, 'domain_contribution_by_pc.csv': by_pc,
                           'block_weights.csv': weights}
    if rep == 'R3':
        d, contributions = gower_observed(model, raw)
        lens = metric_mds(d, panel.config['random_seed'])
        require(np.isfinite(lens).all() and np.ptp(lens, axis=0).max() > 0, 'DEGENERATE_MDS_LENS')
        space = Space(raw, lens, d, d, pd.DataFrame(), 'observed_Gower_MDS', list(raw))
        return space, dict(status='PASS', reasons=[], n_active=int(contributions.active.sum()),
                           max_distance_share=float(contributions.distance_share.max())), {'gower_contribution.csv': contributions}
    raise ValueError('OUT_OF_SCOPE_REPRESENTATION')


def geometry_diagnostics(space, config, reference=None, positions=None):
    d = space.distance
    tri = np.triu_indices(len(d), 1)
    values = d[tri]
    q05, q50, q95 = np.percentile(values, [5, 50, 95])
    k = min(int(config['mapper']['eps_k_neighbors']), len(d)-1)
    kd = np.sort(d, axis=1)[:, k]
    eps = float(np.percentile(kd, config['mapper']['eps_percentile']))
    result = dict(distance_cv=float(values.std()/values.mean()), q05=float(q05), q50=float(q50),
                  q95=float(q95), relative_spread=float((q95-q05)/q50) if q50 > 0 else None,
                  eps=eps, kdist_median=float(np.median(kd)), n_pairs=len(values))
    for k in (5, 10, 15):
        if k >= len(d)/2:
            continue
        result['trustworthiness_'+str(k)] = float(trustworthiness(d, space.lens, metric='precomputed', n_neighbors=k))
    if reference is not None:
        prior = reference[np.ix_(positions, positions)]
        result['distance_spearman'] = float(spearmanr(prior[tri], values).statistic)
        def order(matrix):
            matrix = matrix.copy()
            np.fill_diagonal(matrix, np.inf)
            return np.argsort(matrix, axis=1, kind='stable')
        a, b = order(prior), order(d)
        for k in (5,10,15):
            if k < len(d):
                result['knn_overlap_'+str(k)] = float(np.mean([len(set(x[:k]) & set(y[:k]))/k for x,y in zip(a,b)]))
    return result
