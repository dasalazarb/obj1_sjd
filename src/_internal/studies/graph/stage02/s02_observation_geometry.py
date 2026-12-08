"""Observation profiles, comparable-pair distances, and Mapper distance lenses."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import spearmanr

from .s02_reconstruction import family_weights, pairwise_gower
from .s02_reconstruction_data import NotEstimable
from .s02_representations import Space

MASKS = ('B1', 'B2', 'B3', 'B4', 'B5', 'B6')


@dataclass
class ObservationProfile:
    values: pd.DataFrame
    denominators: pd.DataFrame
    evidence: str
    weights: dict | None = None


def group_profile(bundle, field, *, documented=True):
    groups = bundle.metadata.groupby(field, sort=True)
    eligible = bundle.applicability.ne('NOT_APPLICABLE')
    if documented:
        eligible &= bundle.opportunity.eq(True).fillna(False)
    values, denominators = {}, {}
    for group, part in groups:
        if group=='UNMAPPED' and field=='domain':
            continue
        opportunity = eligible[part.index]
        count = opportunity.sum(axis=1)
        denominators[group] = count
        values[group] = (bundle.observed[part.index] & opportunity).sum(axis=1)/count.where(count>0)
    index = bundle.values.index
    return ObservationProfile(pd.DataFrame(values, index=index), pd.DataFrame(denominators, index=index),
                              'DOCUMENTED_OPPORTUNITY' if documented else 'RAW_SELECTED_FEATURES_OPPORTUNITY_UNKNOWN')


def mask_profile(bundle, mask, temporal=None):
    if mask=='B1':
        comparable = bundle.applicability.ne('NOT_APPLICABLE') & ~bundle.opportunity.eq(False).fillna(False)
        return ObservationProfile(bundle.observed.astype(float).where(comparable), comparable.astype(int),
                                  'EFFECTIVE_AVAILABILITY', family_weights(bundle.metadata))
    if mask in {'B2','B3'}:
        field = 'family' if mask=='B2' else 'domain'
        result = group_profile(bundle, field)
        if not result.denominators.gt(0).any().any():
            return group_profile(bundle, field, documented=False)
        return result
    if mask=='B4':
        if temporal is None or not temporal.denominators.gt(0).any().any():
            raise NotEstimable('NO_VERIFIED_TEMPORAL_COLLECTION_OPPORTUNITIES')
        return temporal
    if mask=='B5':
        comparable = bundle.opportunity.eq(True).fillna(False) & bundle.reasons.isin(['OBSERVED','POTENTIALLY_INFORMATIVE'])
        positive = bundle.reasons.eq('POTENTIALLY_INFORMATIVE')
    else:
        comparable = bundle.reasons.isin(['OBSERVED','PROTOCOL_DESIGN','VISIT_TYPE'])
        positive = bundle.reasons.isin(['PROTOCOL_DESIGN','VISIT_TYPE'])
    if not (positive & comparable).any().any():
        raise NotEstimable('NO_DOCUMENTED_MISSINGNESS_REASON')
    return ObservationProfile(positive.astype(float).where(comparable), comparable.astype(int),
                              'DOCUMENTED_MISSINGNESS_REASON', family_weights(bundle.metadata))


def mask_distance(profile, *, jaccard=False):
    n = len(profile.values)
    numerator, support = np.zeros((n,n)), np.zeros((n,n))
    events = np.zeros((n,n))
    for feature in profile.values:
        x = profile.values[feature].to_numpy(float, na_value=np.nan)
        valid = np.isfinite(x[:, None]) & np.isfinite(x[None, :])
        weight = profile.weights[feature] if profile.weights else 1.
        numerator += np.where(valid, np.abs(x[:, None]-x[None, :]), 0.)*weight
        support += valid*weight
        if jaccard:
            events += (valid & ((x[:, None]==0) | (x[None, :]==0)))*weight
    denominator = events if jaccard else support
    out = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator>0)
    if jaccard:
        out[(events==0) & (support>0)] = 0.
    np.fill_diagonal(out, 0.)
    return out, support


def observed_distance(bundle, settings, *, weights=None, min_weight=None, spans=None):
    values = bundle.values
    possible = bundle.applicability.ne('NOT_APPLICABLE') & ~bundle.opportunity.eq(False).fillna(False)
    values = values.where(possible)
    weights = family_weights(bundle.metadata) if weights is None else weights
    result, shared, active = pairwise_gower(values, values, bundle.metadata, weights=weights, spans=spans)
    domains = np.zeros(result.shape, dtype=int)
    total_weight = np.zeros(result.shape)
    for domain, part in bundle.metadata.loc[active].groupby('domain'):
        has_domain = np.zeros(result.shape, dtype=bool)
        for feature in part.index:
            observed = values[feature].notna().to_numpy(dtype=bool)
            has_domain |= observed[:, None] & observed[None, :]
            # Nullable pandas booleans can otherwise become object arrays.
            # Unknown opportunity is already retained by possible above.
            eligible = possible[feature].to_numpy(dtype=bool, na_value=False)
            total_weight += (eligible[:, None] & eligible[None, :])*weights[feature]
        if domain!='UNMAPPED':
            domains += has_domain
    fraction = np.divide(shared, total_weight, out=np.full_like(shared,np.nan), where=total_weight>0)
    weight_gate = settings['min_shared_weight'] if min_weight is None else min_weight
    result[(domains<settings['min_shared_domains']) | ~(fraction>=weight_gate)] = np.nan
    np.fill_diagonal(result, 0.)
    return result, shared, total_weight, domains


def validate_distance(distance, *, complete=True):
    d = np.asarray(distance)
    if (d.ndim!=2 or len(d)<3 or d.shape[0]!=d.shape[1] or np.isinf(d).any() or
            np.any(d<0) or not np.allclose(d, d.T, equal_nan=True) or not np.allclose(np.diag(d), 0)):
        raise ValueError('INVALID_DISSIMILARITY_MATRIX')
    if complete and not np.isfinite(d).all():
        raise NotEstimable('INCOMPLETE_PAIRWISE_DISTANCES')
    return d


def normalized(distance):
    d = validate_distance(distance, complete=False)
    positive = d[np.isfinite(d) & (d>0)]
    if not len(positive):
        raise NotEstimable('DEGENERATE_DISTANCE')
    scale = float(np.median(positive))
    return d/scale, scale


def fuse_distance(clinical, observation, weight):
    if not 0<=weight<=1:
        raise ValueError('INVALID_DISTANCE_FUSION_WEIGHT')
    scales = {}
    if weight<1:
        clinical, scales['clinical_scale'] = normalized(clinical)
    if weight>0:
        observation, scales['mask_scale'] = normalized(observation)
    if weight==0:
        result = clinical
    elif weight==1:
        result = observation
    else:
        if clinical.shape!=observation.shape:
            raise ValueError('FUSION_DISTANCE_AXIS_MISMATCH')
        result = (1-weight)*clinical + weight*observation
    return validate_distance(result), scales


def distance_space(raw, distance, name):
    """Fixed PCoA lens, original dissimilarity for local DBSCAN."""
    distance = validate_distance(distance)
    square = distance**2
    gram = -.5*(square-square.mean(axis=0)-square.mean(axis=1)[:, None]+square.mean())
    values, vectors = eigh(gram)
    positive = values > np.finfo(float).eps*len(distance)*max(1., float(abs(values).max()))
    if positive.sum()<2:
        raise NotEstimable('FEWER_THAN_TWO_POSITIVE_LENS_DIMENSIONS')
    lens = vectors[:, -2:][:, ::-1]*np.sqrt(values[-2:][::-1])
    for j in range(2):
        pivot = np.argmax(np.abs(lens[:,j]))
        lens[:,j] *= np.sign(lens[pivot,j])
    length = np.linalg.norm(lens[:,None,:]-lens[None,:,:], axis=2)
    diagnostics = dict(positive_axes=int(positive.sum()), negative_axes=int((values < -1e-10).sum()),
        negative_inertia=float(-values[values<0].sum()/values[positive].sum()),
        relative_lens_stress=float(np.linalg.norm(length-distance)/np.linalg.norm(distance)),
        positive_inertia_first_two=float(values[-2:].sum()/values[positive].sum()))
    return Space(raw, lens, distance, distance, pd.DataFrame(), name, list(raw)), diagnostics


def geometric_comparison(left, right):
    """Distance ranks and neighborhood preservation on equal, explicitly ordered IDs."""
    if left.shape!=right.shape:
        raise ValueError('GEOMETRY_AXIS_MISMATCH')
    n = len(left)
    i, j = np.triu_indices(n, 1)
    x, y = left[i,j], right[i,j]
    good = np.isfinite(x) & np.isfinite(y)
    rank = spearmanr(x[good], y[good]).statistic if good.sum()>2 and np.ptp(x[good]) and np.ptp(y[good]) else np.nan
    details = [dict(metric='distance_spearman', value=rank, n_patients=n, n_pairs=int(good.sum()))]
    if good.all() and n>2:
        lhs, rhs = left.copy(), right.copy()
        np.fill_diagonal(lhs, np.inf)
        np.fill_diagonal(rhs, np.inf)
        a, b = np.argsort(lhs, axis=1, kind='stable'), np.argsort(rhs, axis=1, kind='stable')
        rank_a, rank_b = np.argsort(a, axis=1)+1, np.argsort(b, axis=1)+1
        for k in sorted({min(n-1,k) for k in [5,10,15]}):
            overlap = np.mean([len(set(l[:k]) & set(r[:k]))/k for l,r in zip(a,b)])
            details.append(dict(metric='knn_overlap', k=k, value=overlap, n_patients=n, n_pairs=int(good.sum())))
            if k<n/2:
                denom = n*k*(2*n-3*k-1)
                for metric, ranks, neighbors in [('trustworthiness', rank_a, b), ('continuity', rank_b, a)]:
                    penalties = np.maximum(0, np.take_along_axis(ranks, neighbors[:,:k], axis=1)-k)
                    details.append(dict(metric=metric, k=k, value=float(1-2*penalties.sum()/denom),
                                        n_patients=n, n_pairs=int(good.sum())))
    return details
