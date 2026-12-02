"""Training-only geometry for the prespecified corrected R0 representation."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import skew

from .s02_demography_ablation import DEMOGRAPHIC_LINEAGE
from .s02_reconstruction import TypedImputer
from .s02_reconstruction_data import NotEstimable, encode_completed, fingerprint
from .s02_representations import build_space

POLICY = 'observed_scaling_v1'  # archived compatibility route
APPROVED_POLICY = 'observed_scaling_v2'
QC_DOMAIN_ALIASES = {'GLANDULAR': 'SALIVARY_GLAND', 'HISTOPATHOLOGY': 'SALIVARY_GLAND'}
LOG_KINDS = {'continuous', 'quantized'}
RTOL = 32 * np.finfo(float).eps
# Source contract for Theander & Mandl grade, graph/_baseline_preparation.py.
ORDINAL_RANGES = {
    'ext__sgus_theander_final_score_grade': (0, 3),
    'ext__sgus_theander_sg_us_final_score_grade': (0, 3),
    **{f'ext__sgus_omeract_{side}_{gland}_grade': (0, 3)
       for side in ('l', 'r') for gland in ('parotid', 'submandibular')},
}


def clinical_range(source, review):
    bounds = review.get('ordinal_range', ORDINAL_RANGES.get(source))
    if bounds is None:
        return None
    if 'ordinal_range' in review and not review.get('evidence'):
        raise ValueError(f'UNDOCUMENTED_ORDINAL_RANGE: {source}')
    low, high = map(float, bounds)
    if not (np.isfinite([low, high, high - low]).all() and high > low):
        raise ValueError(f'INVALID_ORDINAL_RANGE: {source}')
    return low, high


def adjusted_skew(values):
    if len(values) < 3 or np.ptp(values) == 0:
        return np.nan
    # Normalize before calculating moments to keep the statistic unit invariant.
    relative = (values - values.min()) / np.ptp(values)
    return float(skew(relative, bias=False))


def log_decision(kind, enough, minimum, asymmetry, unit, review):
    if kind not in LOG_KINDS or not enough or not np.isfinite(asymmetry) or asymmetry <= 2:
        return 'IDENTITY_NOT_ELIGIBLE', None
    if minimum < 0:
        return 'IDENTITY_NOT_ELIGIBLE', None
    reviewed_unit = review.get('unit')
    known_snapshot_unit = isinstance(unit, str) and bool(unit.strip()) and not unit.startswith('requires_')
    if (review.get('decision') != 'LOG_APPROVED' or not review.get('evidence')
            or not isinstance(reviewed_unit, str) or not reviewed_unit.strip() or reviewed_unit.startswith('requires_')
            or (known_snapshot_unit and reviewed_unit != unit)
            or (not known_snapshot_unit and not review.get('snapshot_unit_evidence'))):
        return 'UNIT_REVIEW_REQUIRED', None
    reference = review.get('u')
    if (isinstance(reference, bool) or not isinstance(reference, (float, int))
            or not np.isfinite(reference) or reference <= 0):
        return 'UNIT_REVIEW_REQUIRED', None
    if not review.get('zeros') or not review.get('censoring'):
        return 'DOMAIN_REVIEW_REQUIRED', None
    return 'LOG_APPROVED', float(reference)


def training_log_decision(kind, values, enough, review):
    """Frozen candidate list; reference statistics use only observed training data."""
    if review.get('decision') != 'OBSERVED_LOG_APPROVED':
        return 'IDENTITY_NOT_ELIGIBLE', None, 'NOT_SELECTED'
    if kind not in LOG_KINDS:
        raise NotEstimable('APPROVED_LOG_KIND_MISMATCH')
    if not np.isfinite(values).all() or np.any(values < 0):
        raise NotEstimable('NEGATIVE_OR_NONFINITE_OBSERVED_INPUT_FOR_APPROVED_LOG')
    if not enough:
        return 'NOT_APPLICABLE', None, 'INSUFFICIENT_TRAINING_SUPPORT'
    median, q3 = float(np.median(values)), float(np.percentile(values, 75))
    if median > 0:
        return 'LOG_APPROVED', median, 'OBSERVED_MEDIAN'
    if q3 > 0:
        return 'LOG_APPROVED', q3, 'OBSERVED_Q3'
    return 'NOT_APPLICABLE', None, 'MEDIAN_AND_Q3_ZERO'


def column_scale(values, kind, enough, bounds):
    if not len(values):
        return None, None, 'NO_OBSERVATIONS'
    center = float(np.median(values))
    if not enough:
        return center, None, 'INSUFFICIENT_TRAINING_SUPPORT'
    span = float(np.ptp(values))
    if span == 0:
        return center, None, 'OBSERVED_CONSTANT'
    if kind in {'binary', 'nominal'}:
        return center, 1., 'TYPED_INDICATOR_RANGE'
    q1, q3 = np.percentile(values, [25, 75])
    iqr = float(q3 - q1)
    if np.isfinite(iqr) and iqr > RTOL * span:
        return center, iqr, 'OBSERVED_IQR'
    if kind == 'ordinal':
        if bounds is None:
            return center, None, 'NO_DOCUMENTED_ORDINAL_RANGE'
        low, high = bounds
        if values.min() < low or values.max() > high:
            raise ValueError('OBSERVED_ORDINAL_OUTSIDE_CLINICAL_RANGE')
        return center, high - low, 'DOCUMENTED_ORDINAL_RANGE'
    sd = float(np.std((values - values.min()) / span, ddof=1) * span)
    if np.isfinite(sd) and sd > RTOL * span:
        return center, sd, 'OBSERVED_SAMPLE_SD'
    return center, None, 'NO_POSITIVE_FINITE_SCALE'


@dataclass(frozen=True)
class ColumnTransform:
    center: float | None
    scale: float | None
    reference: float | None

    def apply(self, series):
        values = series.to_numpy(dtype=float)
        if self.reference is not None and np.any(values < 0):
            raise NotEstimable(f'NEGATIVE_INPUT_FOR_APPROVED_LOG: {series.name}')
        if self.scale is None:
            return np.zeros(len(values))
        if not np.isfinite(values).all():
            raise NotEstimable(f'INCOMPLETE_ACTIVE_GEOMETRY_COLUMN: {series.name}')
        if self.reference is not None:
            values = np.log1p(values / self.reference)
        result = (values - self.center) / self.scale
        if not np.isfinite(result).all():
            raise NotEstimable(f'NONFINITE_OBSERVED_TRANSFORM: {series.name}')
        return result


@dataclass(frozen=True)
class ObservedScaler:
    columns: dict
    audit: pd.DataFrame
    training_id: str
    policy: str = POLICY

    @classmethod
    def fit(cls, bundle, settings, reviews):
        selected = [name for encoded in bundle.metadata.encoded for name in encoded]
        if len(selected) != len(set(selected)):
            raise ValueError('DUPLICATE_OBSERVED_SCALER_ENCODING')
        fields = ['domain', 'construct', 'subdomain', 'family', 'role']
        lineage = bundle.metadata[fields].fillna('').astype(str).agg(' '.join, axis=1)
        if (lineage.str.contains(DEMOGRAPHIC_LINEAGE).any()
                or bundle.metadata.index.to_series().str.contains(DEMOGRAPHIC_LINEAGE).any()
                or any(DEMOGRAPHIC_LINEAGE.search(name) for name in selected)):
            raise ValueError('DEMOGRAPHIC_LINEAGE_IN_OBSERVED_GEOMETRY')
        observed_mask = bundle.observed
        eligible = bundle.eligible(settings['allow_unknown'])
        raw = encode_completed(bundle, bundle.values.where(observed_mask), selected)
        transforms, audit = {}, []
        policy = APPROVED_POLICY if any(r.get('decision') == 'OBSERVED_LOG_APPROVED' for r in reviews.values()) else POLICY
        for source, meta in bundle.metadata.iterrows():
            review = reviews.get(source, {})
            n = int(observed_mask[source].sum())
            denominator = int((eligible[source] | observed_mask[source]).sum())
            fraction = n / denominator if denominator else 0.
            enough = n >= max(2, settings['min_observations']) and fraction >= settings['min_fraction']
            values = raw[meta.encoded[0]].dropna().to_numpy()
            minimum = float(values.min()) if len(values) and meta.kind != 'nominal' else None
            asymmetry = adjusted_skew(values) if meta.kind in LOG_KINDS else np.nan

            domain_reason = 'NEGATIVE_OBSERVED_VALUES' if minimum is not None and minimum < 0 and meta.kind in LOG_KINDS else ''
            observed_median = float(np.median(values)) if len(values) and meta.kind != 'nominal' else None
            observed_q3 = float(np.percentile(values, 75)) if len(values) and meta.kind != 'nominal' else None
            if policy == APPROVED_POLICY:
                decision, reference, u_rule = training_log_decision(meta.kind, values, enough, review)
                if review.get('decision') == 'OBSERVED_LOG_APPROVED' and decision == 'NOT_APPLICABLE':
                    domain_reason = u_rule
            else:
                decision, reference = log_decision(meta.kind, enough, minimum, asymmetry, meta.units, review)
                u_rule = 'PHYSICAL_REFERENCE' if reference is not None else 'NOT_SELECTED'
                if review.get('decision') in {'LOG_APPROVED', 'UNIT_REVIEW_REQUIRED'} and domain_reason:
                    decision = 'DOMAIN_REVIEW_REQUIRED'
            bounds = clinical_range(source, review) if meta.kind == 'ordinal' else None
            for name in meta.encoded:
                values = raw[name].dropna().to_numpy()
                if reference is not None:
                    values = np.log1p(values / reference)
                    if not np.isfinite(values).all():
                        raise ValueError(f'NONFINITE_OBSERVED_LOG: {source}')
                center, scale, rule = column_scale(values, meta.kind, enough, bounds)
                transforms[name] = ColumnTransform(center, scale, reference)
                observed_variance = float(np.var((values - center) / scale, ddof=1)) if scale is not None else None
                audit.append(dict(source=source, encoded=name, construct=meta.construct, family=meta.family,
                                  domain=meta.domain, original_clinical_domain=meta.domain,
                                  qc_domain=QC_DOMAIN_ALIASES.get(meta.domain, meta.domain) if policy == APPROVED_POLICY else meta.domain,
                                  kind=meta.kind, snapshot_unit=meta.units,
                                  unit=review.get('unit') if policy == POLICY and reference is not None else meta.units,
                                  unit_limitation='SOURCE_UNIT_REVIEW_PENDING' if str(meta.units).startswith('requires_') else '',
                                  catalog_unit=review.get('catalog_unit'), n_observed=n,
                                  n_structural=int(bundle.applicability[source].eq('NOT_APPLICABLE').sum()),
                                  n_unknown=int(bundle.applicability[source].eq('UNKNOWN').sum()),
                                  n_levels_observed=int(raw[name].nunique()), observed_fraction=fraction,
                                  observed_min=minimum, observed_median=observed_median, observed_q3=observed_q3,
                                  observed_skew=asymmetry, center=center, scale=scale, u_rule=u_rule,
                                  observed_scaled_variance=observed_variance,
                                  scale_rule=rule, estimable=scale is not None, u=reference, decision=decision,
                                  decision_reason=domain_reason, evidence=review.get('evidence', ''),
                                  snapshot_unit_evidence=review.get('snapshot_unit_evidence', ''),
                                  zeros=review.get('zeros', ''), censoring=review.get('censoring', ''),
                                  ordinal_range=bounds, policy=policy))
        return cls(transforms, pd.DataFrame(audit), fingerprint(policy, bundle.values.index.tolist(),
                                                               bundle.metadata.to_dict('index'), settings, reviews), policy)

    @property
    def pending(self):
        return sorted(self.audit.loc[self.audit.decision.str.endswith('REVIEW_REQUIRED'), 'source'].unique())

    def transform(self, encoded):
        if self.pending:
            raise NotEstimable('PENDING_OBSERVED_TRANSFORMATION_REVIEW')
        if encoded.columns.has_duplicates or not set(encoded.columns) <= self.columns.keys():
            raise ValueError('OBSERVED_SCALER_PANEL_MISMATCH')
        return pd.DataFrame({name: self.columns[name].apply(encoded[name]) for name in encoded}, index=encoded.index)


class ObservedR0:
    """One training panel and scaler, shared across I0 and I3 imputations."""

    def __init__(self, panel, reviews):
        self.panel = panel
        self.settings = panel.protocol.settings
        self.reviews = reviews
        self.scaler = ObservedScaler.fit(panel.bundle, self.settings, reviews)

    def training_subset(self, rows):
        """Refit observed preprocessing on a new training subset of the frozen panel."""
        subset = type(self)(replace(self.panel, bundle=self.panel.bundle.slice(rows=rows)), self.reviews)
        reference = self.scaler.audit.set_index('encoded').decision
        subset.scaler.audit['reference_decision'] = subset.scaler.audit.encoded.map(reference)
        subset.scaler.audit['eligibility_changed'] = subset.scaler.audit.decision.ne(
            subset.scaler.audit.reference_decision)
        return subset

    def fit_imputer(self, method, seed):
        if method not in {'I0', 'I3'} or self.scaler.pending:
            raise NotEstimable('R0_IMPUTATION_METHOD_OR_TRANSFORMATION_NOT_APPROVED')
        return TypedImputer(method, self.settings, seed).fit(self.panel.bundle)

    def space(self, imputer, *, draw=0):
        panel = self.panel
        if imputer.train is not panel.bundle:
            raise ValueError('R0_IMPUTER_TRAINING_PANEL_MISMATCH')
        completion = imputer.transform(panel.bundle, draw=draw)
        encoded = encode_completed(panel.bundle, completion.values, panel.encoded)
        space = build_space('R0', encoded, panel.families, panel.config, panel.registry, panel.registry,
                            completion.values, {}, {}, retain_transform=True, observed_scaler=self.scaler)
        return space, completion

    def project(self, imputer, space, bundle, *, draw=0):
        if imputer.train is not self.panel.bundle or space.legacy_rep.observed_scaler is not self.scaler:
            raise ValueError('R0_PROJECTION_FIT_MISMATCH')
        result = imputer.transform(bundle, draw=draw)
        encoded = encode_completed(bundle, result.values, self.panel.encoded)
        return space.legacy_rep.project(encoded)


def variance_by_feature(matrix, audit):
    result = audit.set_index('encoded').loc[matrix.columns, ['source', 'construct', 'domain', 'family']].copy()
    result['original_clinical_domain'] = result['domain']
    if 'qc_domain' in audit:
        result['domain'] = audit.set_index('encoded').loc[matrix.columns, 'qc_domain']
    result['variance'] = matrix.var(ddof=1)
    total = result.variance.sum()
    if not np.isfinite(result.variance).all() or not np.isfinite(total) or total <= 0:
        raise NotEstimable('NONFINITE_OR_ZERO_TOTAL_PCA_INPUT_VARIANCE')
    result['share'] = result.variance / total
    return result


def representation_qc(model, space, completion, expected_domains, *, domain_minimum):
    audit = model.scaler.audit.set_index('encoded', drop=False)
    rep = space.legacy_rep
    matrix = rep.pca_input(space.raw)
    if (not audit.index.is_unique or set(audit.index) != set(matrix)
            or audit[['source', 'construct', 'domain', 'family']].isna().any().any()):
        raise NotEstimable('QC_FEATURE_MAP_NOT_EXHAUSTIVE')
    estimable = audit.loc[audit.estimable]
    if not np.isfinite(estimable[['scale', 'observed_scaled_variance']]).all().all() or not estimable.scale.gt(0).all():
        raise NotEstimable('QC_INVALID_ESTIMATED_SCALE')
    contributions = variance_by_feature(matrix, audit)
    summaries = [contributions.reset_index().assign(level='encoded', name=contributions.index)]
    for key in ('source', 'construct', 'domain', 'original_clinical_domain', 'family'):
        grouped = contributions.groupby(key)[['variance', 'share']].sum()
        summaries.append(grouped.reset_index(names='name').assign(level=key))

    pca = rep.pca
    components = pd.Index(range(1, pca.n_components_ + 1), name='pc')
    fractions = pca.explained_variance_ratio_
    eigenvalues = pca.explained_variance_
    squared = pd.DataFrame(pca.components_.T ** 2, index=matrix.columns, columns=components)
    if (not np.isfinite(eigenvalues).all() or eigenvalues.sum() <= 0 or not np.isfinite(fractions).all()
            or not np.allclose(squared.sum(), 1.) or not np.isclose(contributions.share.sum(), 1.)):
        raise NotEstimable('QC_INVALID_COMPONENT_LOADINGS_OR_VARIANCE')
    pca_components = pd.DataFrame(dict(pc=components, eigenvalue=eigenvalues, explained_fraction=fractions,
                                       cumulative_fraction=np.cumsum(fractions), in_lens=components <= 2))
    levels = [squared.rename_axis('group').assign(level='encoded')]
    for key in ('source', 'construct', 'family', 'domain', 'original_clinical_domain'):
        grouped = squared.groupby(audit['qc_domain'] if key == 'domain' else audit[key]).sum().rename_axis('group')
        if key == 'domain':
            grouped = grouped.reindex(sorted(set(expected_domains) | set(grouped.index)), fill_value=0.)
        levels.append(grouped.assign(level=key))
    loadings = pd.concat(levels).reset_index().melt(['group', 'level'], var_name='pc',
                                                  value_name='squared_loading')
    loadings['pc'] = loadings.pc.astype(int)
    loadings = loadings.merge(pca_components[['pc', 'eigenvalue', 'in_lens']], on='pc', validate='many_to_one')
    by_pc = loadings.loc[loadings.level.eq('domain')].copy()
    by_pc['retained_share'] = by_pc.squared_loading * by_pc.eigenvalue / eigenvalues.sum()
    lens_mass = eigenvalues[:2].sum()
    by_pc['lens_share'] = (by_pc.squared_loading * by_pc.eigenvalue / lens_mass).where(by_pc.in_lens, 0.)
    domains = by_pc.groupby('group')[['retained_share', 'lens_share']].sum()
    if not np.allclose(domains.sum(), 1.):
        raise NotEstimable('QC_DOMAIN_SHARES_DO_NOT_SUM_TO_ONE')

    reasons = []
    constructs = contributions.groupby('construct').share.sum()
    for key in constructs[constructs.gt(.10)].index:
        reasons.append(f'CONSTRUCT_ABOVE_10_PERCENT: {key}')
    for domain in expected_domains:
        if not contributions.loc[contributions.domain.eq(domain), 'variance'].gt(0).any():
            reasons.append(f'DOMAIN_ABSENT_OR_NOT_ESTIMABLE: {domain}')
        elif domains.at[domain, 'retained_share'] < domain_minimum:
            reasons.append(f'DOMAIN_BELOW_1_PERCENT: {domain}')
    for domain in sorted(set(contributions.domain) - set(expected_domains)):
        reasons.append(f'UNEXPECTED_DOMAIN: {domain}')
    original_by_pc = loadings.loc[loadings.level.eq('original_clinical_domain')].copy()
    original_by_pc['retained_share'] = original_by_pc.squared_loading * original_by_pc.eigenvalue / eigenvalues.sum()
    original_by_pc['lens_share'] = (original_by_pc.squared_loading * original_by_pc.eigenvalue / lens_mass).where(original_by_pc.in_lens, 0.)
    scaler_audit = model.scaler.audit.copy()
    imputed = completion.imputed_mask.mean()
    scaler_audit['imputed_fraction'] = scaler_audit.source.map(imputed)
    scaled = model.scaler.transform(space.raw)
    scaler_audit['completed_scaled_variance'] = scaler_audit.encoded.map(scaled.var(ddof=1))
    scaler_audit['weighted_variance'] = scaler_audit.encoded.map(contributions.variance)
    scaler_audit['completed_to_observed_scaled_variance'] = scaler_audit.completed_scaled_variance.div(
        scaler_audit.observed_scaled_variance.where(scaler_audit.estimable))
    scaler_audit['construct_weight'] = scaler_audit.encoded.map({
        name: weight for block in rep.fitted_blocks for name, weight in zip(block.columns, block.weights, strict=True)
    })

    balance = space.weights.copy()
    for i, block in enumerate(rep.fitted_blocks):
        frame = matrix.loc[:, list(block.columns)]
        sigma = np.linalg.svd(frame.to_numpy(), compute_uv=False)[0]
        by_construct = contributions.loc[list(block.columns)].groupby('construct').variance.sum()
        shares = by_construct / by_construct.sum() if by_construct.sum() > 0 else by_construct * 0.
        if sigma > 0 and not np.isclose(sigma, 1.):
            raise NotEstimable('QC_INVALID_NORMALIZED_BLOCK_SIGMA')
        balance.loc[i, 'sigma1_after_weighting'] = sigma
        balance.loc[i, 'maximum_construct_share'] = shares.max()
        balance.loc[i, 'top_5_construct_share'] = shares.nlargest(5).sum()
    block_constructs = contributions.groupby(['family', 'construct']).variance.sum().rename('variance').reset_index()
    totals = block_constructs.groupby('family').variance.transform('sum')
    block_constructs['block_share'] = block_constructs.variance.div(totals.where(totals.gt(0)))
    status = dict(status='QC_BLOCKED' if reasons else 'PASS', reasons=reasons, n_mapper_refits=0,
                  n_components=pca.n_components_, explained_fraction=float(fractions.sum()),
                  max_construct_share=float(constructs.max()), construct_limit=.10,
                  domain_minimum=domain_minimum, n_sources=int(audit.source.nunique()),
                  nonestimable_source_fraction=float(1 - audit.groupby('source').estimable.any().mean()),
                  domain_participation=domains.to_dict('index'))
    tables = {
        'observed_scaler_audit.csv': scaler_audit,
        'feature_contribution.csv': pd.concat(summaries, ignore_index=True),
        'block_weights.csv': balance,
        'construct_contribution_by_block.csv': block_constructs,
        'domain_contribution_by_pc.csv': by_pc,
        'original_domain_contribution_by_pc.csv': original_by_pc,
        'retained_squared_loadings.csv': loadings,
        'pca_components.csv': pca_components,
    }
    return status, tables
