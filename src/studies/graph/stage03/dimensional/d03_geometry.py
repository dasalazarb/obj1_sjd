"""Train-only MFA and observed/completed Gower geometry."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances

from ...stage02.s02_focused_geometry import (
    gower_observed, hierarchical_matrix, pca_qc, pca_space, r2_registry,
)
from ...stage02.s02_observed_scaling import ObservedR0
from ...stage02.s02_reconstruction import TypedImputer
from ...stage02.s02_reconstruction_data import NotEstimable, encode_completed


class GeometryModel(ObservedR0):
    def fit_imputer(self, method, seed):
        return TypedImputer(method, self.settings, seed).fit(self.panel.bundle)


def encode(model, imputer, bundle, draw):
    complete = imputer.transform(bundle, draw=draw).values
    if any((complete[source] < 0).any() for source in model.reviews):
        raise NotEstimable('NEGATIVE_APPROVED_LOG_INPUT')
    raw = encode_completed(bundle, complete, model.panel.encoded)
    if not np.isfinite(raw.to_numpy()).all():
        raise NotEstimable('INCOMPLETE_TYPED_REPRESENTATION')
    return raw


@dataclass
class MFA:
    pca: PCA
    scores: np.ndarray
    scores80: np.ndarray
    weighted: pd.DataFrame
    weights: pd.Series
    qc: dict

    @classmethod
    def fit(cls, model, raw):
        meta = r2_registry(model.panel)
        matrix, blocks = hierarchical_matrix(model.scaler.transform(raw), meta)
        # Each feature belongs to exactly one block at each of the three levels.
        weights = pd.Series(1., index=matrix.columns)
        for level, keys in (
            ('CONSTRUCT', ['clinical_domain', 'subdomain', 'derivation_group']),
            ('SUBDOMAIN', ['clinical_domain', 'subdomain']),
            ('DOMAIN', 'clinical_domain'),
        ):
            by_block = blocks.loc[blocks.level.eq(level)].set_index('block').weight_applied
            for name, group in meta.groupby(keys):
                weights.loc[group.index] *= by_block[str(name)]
        pca = PCA(n_components=min(len(matrix) - 1, matrix.shape[1]), svd_solver='full').fit(matrix)
        legacy, retained = pca_space(raw, matrix, blocks, model.panel.config)
        qc, _, _ = pca_qc(matrix, retained, model.scaler.audit)
        return cls(pca, pca.transform(matrix), legacy.cluster, matrix, weights, qc)

    def project(self, model, raw):
        scaled = model.scaler.transform(raw).loc[:, self.weights.index]
        return self.pca.transform(scaled * self.weights)


@dataclass
class PairSupport:
    distance: np.ndarray
    shared: np.ndarray
    joint: np.ndarray
    relative: np.ndarray
    total: np.ndarray
    domains: np.ndarray
    mass: list
    square: bool

    def threshold(self, relative, total, domains):
        valid = ((self.shared > 0) & (self.relative >= relative)
                 & (self.total >= total) & (self.domains >= domains))
        distance = np.where(valid, self.distance, np.nan)
        if self.square:
            np.fill_diagonal(distance, 0.)
        return distance


class ObservedGower:
    def __init__(self, columns, active, approved, allow_unknown):
        self.columns = columns
        self.active = active
        self.approved = approved
        self.allow_unknown = allow_unknown

    @staticmethod
    def values(bundle, source, reference, approved):
        values = bundle.values[source].to_numpy(float)
        if approved and np.any(values < 0):
            raise NotEstimable('GOWER_NEGATIVE_APPROVED_LOG_INPUT')
        return np.log1p(values / reference) if reference is not None else values

    @classmethod
    def fit(cls, train_bundle, scaler, config):
        metadata = train_bundle.metadata
        if (not metadata.construct.is_unique or not metadata.encoded.map(len).eq(1).all()
                or metadata.kind.eq('nominal').any()):
            raise NotEstimable('GOWER_PANEL_CONTRACT')
        audit = scaler.audit.set_index('source')
        eligible = train_bundle.eligible(config['allow_unknown']) | train_bundle.observed
        approved = set(audit.index[audit.decision.eq('OBSERVED_LOG_APPROVED')])
        active = {}
        for source in metadata.index:
            row = audit.loc[source]
            reference = scaler.columns[row.encoded].reference
            x = cls.values(train_bundle, source, reference, source in approved)
            observed = x[eligible[source].to_numpy() & np.isfinite(x)]
            if row.estimable and len(observed) and np.ptp(observed) > 0:
                span = 1. if row.kind == 'binary' else np.ptp(observed)
                active[source] = (reference, span, row.qc_domain)
        if not active:
            raise NotEstimable('GOWER_NO_ACTIVE_CONSTRUCT')
        return cls(metadata.copy(deep=True), active, approved, config['allow_unknown'])

    def distance(self, left, right=None):
        square = right is None
        right = left if square else right
        if any(not b.metadata.equals(self.columns) for b in (left, right)):
            raise NotEstimable('GOWER_PANEL_ORDER_OR_TYPE_MISMATCH')
        shape = (len(left.values), len(right.values))
        shared = np.zeros(shape, int)
        joint = np.zeros(shape, int)
        distance = np.zeros(shape)
        domain_support = {d: np.zeros(shape, bool) for _, _, d in self.active.values()}
        mass = []
        a, b = (x.eligible(self.allow_unknown) | x.observed for x in (left, right))
        audit = np.triu(np.ones(shape, bool), 1) if square else np.ones(shape, bool)
        for source, (reference, span, domain) in self.active.items():
            eligible = a[source].to_numpy()[:, None] & b[source].to_numpy()[None, :]
            x, y = (self.values(bundle, source, reference, source in self.approved)
                    for bundle in (left, right))
            delta = np.abs(x[:, None] - y[None, :]) / span
            valid = eligible & np.isfinite(delta)
            clipped = np.minimum(delta, 1.)
            shared += valid
            joint += eligible
            distance += np.where(valid, clipped, 0.)
            domain_support[domain] |= valid
            compared = valid & audit
            mass.append(dict(source=source, domain=domain, mass=clipped[compared].sum(),
                             n_pairs=int(compared.sum()), saturated=int(((delta > 1) & compared).sum())))
        for source in self.columns.index.difference(list(self.active)):
            mass.append(dict(source=source, status='INACTIVE_CONSTANT_OR_INSUFFICIENT_SUPPORT'))
        mean = np.divide(distance, shared, out=np.full(shape, np.nan), where=shared > 0)
        relative = np.divide(shared, joint, out=np.full(shape, np.nan), where=joint > 0)
        return PairSupport(mean, shared, joint, relative, shared / len(self.active),
                           sum(domain_support.values()), mass, square)


def thresholds(config):
    g = config['gower']
    relative = g['shared_applicable_weight_min']
    total = g['shared_total_active_weight_min']
    domains = g['shared_domains_min']
    yield 'primary', relative, total, domains
    for value in g['shared_applicable_weight_sensitivity']:
        yield f'applicable_{value}', value, total, domains
    for value in g['shared_domains_sensitivity']:
        yield f'domains_{value}', relative, total, value


def distances(model, mfa, raw, observed, config):
    result = {'R2_MFA': pairwise_distances(mfa.scores80),
              'R2_MFA_FULL': pairwise_distances(mfa.weighted),
              'R3_IMPUTED': gower_observed(model, raw)[0]}
    result.update({f'R3_OBS/{key}': observed.threshold(relative, total, domains)
                   for key, relative, total, domains in thresholds(config)})
    return result
