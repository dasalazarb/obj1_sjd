"""Training-only typed reconstruction for the Graph02 experiment matrix."""
from dataclasses import dataclass
from time import monotonic

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from .s02_nmf import MaskedNMF
from .s02_missingness_registry import NotEstimable as FactorFailure
from .s02_reconstruction_data import NotEstimable, child_seed

from src.studies.graph._baseline_preparation import DISCRETE

METHODS = ('I0', 'I1', 'I2', 'I3', 'I4', 'I5', 'I6')
COMMON_METHODS = tuple(method for method in METHODS if method!='I5')
STOCHASTIC_METHODS = {'I1','I2','I3','I4','I6'}
REGRESSION_KINDS = {'continuous', 'count', 'quantized', 'discrete_score'}
PMM_KINDS = REGRESSION_KINDS | {'ordinal'}


@dataclass
class Reconstruction:
    values: pd.DataFrame
    imputed_mask: pd.DataFrame
    diagnostics: list
    provenance: pd.DataFrame | None = None
    state: dict | None = None


def scales(x):
    """IQR with an explicit sample SD fallback on a nonconstant feature."""
    if len(x)<2:
        return np.nan
    iqr = np.percentile(x, 75) - np.percentile(x, 25)
    return float(iqr if iqr>0 else np.std(x, ddof=1))


def marginal(x, kind):
    if x.empty:
        return None
    if kind=='continuous':
        return x.median()
    if kind in DISCRETE - {'ordinal'}:
        return project_to_support(np.asarray([x.median()]), x.unique())[0]
    # The sorted first mode is deterministic, including ties.
    return x.mode().sort_values().iloc[0]


def project_to_support(estimates, donors):
    values = np.sort(np.asarray(donors, dtype=float))
    result = np.asarray(estimates, dtype=float).copy()
    valid = np.isfinite(result)
    if len(values):
        result[valid] = values[np.abs(result[valid,None]-values).argmin(axis=1)]
    return result


def finish_completion(bundle, completed, train, eligible, *, method, seed, diagnostics, abb_excluded=()):
    """Preserve primary predictions and run ABB on eligible residuals only."""
    primary = validate_completion(bundle, completed, eligible)
    observed = bundle.observed
    donors_observed = train.observed
    structural = bundle.applicability.eq('NOT_APPLICABLE')
    provenance = pd.DataFrame('UNRESOLVED', index=completed.index, columns=completed.columns)
    provenance = provenance.mask(observed, 'OBSERVED').mask(structural, 'STRUCTURAL_NOT_APPLICABLE')
    provenance = provenance.mask(primary, {'I0':'MEDIAN_MODE_IMPUTED', 'I5':'FACTORIAL_IMPUTED'}.get(
        method, 'MULTIVARIATE_IMPUTED'))
    counts = []
    for feature, meta in bundle.metadata.iterrows():
        pool = train.values.loc[donors_observed[feature], feature]
        targets = eligible[feature] & ~observed[feature] & completed[feature].isna()
        if method == 'I2':
            # Never hide a failed continuous projection behind a marginal draw.
            targets &= observed.any(axis=1) & (meta.kind != 'continuous')
        if method!='I0' and feature not in abb_excluded and not pool.empty and targets.any():
            rng = np.random.default_rng(child_seed(seed, 'abb', feature))
            bootstrap = rng.choice(pool.to_numpy(), size=len(pool), replace=True)
            completed.loc[targets, feature] = rng.choice(bootstrap, size=int(targets.sum()), replace=True)
            provenance.loc[targets, feature] = 'MARGINAL_ABB'
        abb = provenance[feature].eq('MARGINAL_ABB')
        missing = eligible[feature] & ~observed[feature]
        unresolved = missing & completed[feature].isna()
        n_missing = int(missing.sum())
        counts.append(dict(feature=feature, domain=meta.domain, event='transform',
            n_observed=int(observed[feature].sum()), n_eligible_missing=n_missing,
            n_primary=int(primary[feature].sum()), n_abb=int(abb.sum()),
            n_imputed=int(primary[feature].sum()+abb.sum()), n_unresolved=int(unresolved.sum()),
            n_structural=int(structural[feature].sum()), n_valid_donors=len(pool),
            n_donor_levels=int(pool.nunique()), abb_fraction_missing=float(abb.sum()/n_missing) if n_missing else 0.,
            abb_fraction_all=float(abb.mean()), reason=(
                'INACTIVE_NATIVE_FACTORIAL_COLUMN' if unresolved.any() and feature in abb_excluded
                else 'NO_VALID_TRAINING_DONORS' if unresolved.any() and pool.empty
                else 'INSUFFICIENT_TRAINING_SUPPORT' if unresolved.any()
                else 'SINGLE_DONOR_LEVEL' if abb.any() and pool.nunique()==1 else ''),
            donor_class_counts=pool.value_counts().to_json() if meta.kind in {'binary','ordinal','nominal'} else None))
    mask = validate_completion(bundle, completed, eligible)
    return Reconstruction(completed, mask, [*diagnostics, *counts], provenance)


def family_weights(meta):
    group = 'domain' if 'subdomain' in meta else 'family'
    if group == 'family':
        return (1/meta.groupby(group,dropna=False).family.transform('size')).to_dict()
    sizes = meta.groupby(['domain','subdomain'],dropna=False).domain.transform('size')
    subdomains = meta.groupby('domain',dropna=False).subdomain.transform('nunique')
    return (1/(sizes*subdomains)).to_dict()


def pairwise_gower(left, right, meta, *, weights=None, spans=None, comparable=None):
    """Return weighted dissimilarity, observed weight and active features."""
    shape = (len(left), len(right))
    numerator, support = np.zeros(shape), np.zeros(shape)
    weights = family_weights(meta) if weights is None else weights
    active = []
    for feature in meta.index:
        a, b = left[feature], right[feature]
        valid = a.notna().to_numpy()[:, None] & b.notna().to_numpy()[None, :]
        if comparable is not None:
            valid &= comparable[feature]
        if meta.at[feature, 'kind']=='nominal':
            av = a.astype('string').fillna('').to_numpy(dtype=str)
            bv = b.astype('string').fillna('').to_numpy(dtype=str)
            delta = av[:, None] != bv[None, :]
        else:
            av, bv = a.to_numpy(float, na_value=np.nan), b.to_numpy(float, na_value=np.nan)
            span = spans.get(feature, 0.) if spans is not None else b.max()-b.min()
            if not np.isfinite(span) or span<=0:
                continue
            delta = np.abs(av[:, None]-bv[None, :]) / span
        weight = weights[feature]
        numerator += np.where(valid, np.minimum(delta,1.), 0.) * weight
        support += valid * weight
        active.append(feature)
    distance = np.divide(numerator, support, out=np.full(shape, np.nan), where=support>0)
    return distance, support, active


class TypedImputer:
    """Fit once per training set and draw, then reconstruct aligned visible targets."""

    def __init__(self, method, settings, seed, groups=None):
        self.groups = groups
        if method not in (*COMMON_METHODS, 'SVD_BENCHMARK'):
            raise ValueError('UNKNOWN_COMMON_IMPUTER')
        self.method = method
        self.settings = settings
        self.seed = seed
        self.diagnostics = []

    def fit(self, train):
        started = monotonic()
        self.train = train
        x = train.values
        self.marginals, self.levels, self.reasons = {}, {}, {}
        summary = train.support()
        for feature, meta in train.metadata.iterrows():
            observed = x[feature].dropna()
            self.levels[feature] = tuple(sorted(observed.unique()))
            self.marginals[feature] = marginal(observed, meta.kind)
            row = summary.loc[feature]
            reason = ''
            if row.n_observed < self.settings['min_observations'] or not row.observed_fraction >= self.settings['min_fraction']:
                reason = 'INSUFFICIENT_TRAINING_OBSERVATIONS'
            elif ((self.method=='I1' and meta.kind not in PMM_KINDS)
                  or (self.method=='I3' and meta.kind not in REGRESSION_KINDS)):
                if observed.nunique()<2 or observed.value_counts().min()<self.settings['min_class']:
                    reason = 'INSUFFICIENT_TRAINING_CLASS_SUPPORT'
            self.reasons[feature] = reason
            self.diagnostics.append(dict(feature=feature, event='support', reason=reason, **row.to_dict()))
        if self.method in {'I1', 'I3'}:
            self._fit_chain()
        elif self.method in ('I2', 'SVD_BENCHMARK'):
            self._fit_low_rank()
        self.diagnostics.append(dict(event='fit', seconds=monotonic()-started, seed=self.seed,
                                     variant='nmf_regularized' if self.method=='I2' else self.method,
                                     variation={'I0':'deterministic','I1':'likelihood_bootstrap_PMM_ABB',
                                                'I2':'residual_ABB','I3':'forest_bootstrap_ABB',
                                                'I4':'residual_ABB','I6':'ABB'}.get(self.method)))
        return self

    def _initial(self, raw):
        return raw.fillna({key: value for key, value in self.marginals.items() if value is not None})

    def _predictors(self, feature):
        x = self.train.values
        reference = x[feature].notna()
        scores = []
        for name, meta in self.train.metadata.iterrows():
            constructs = self.train.metadata.get('construct')
            if (name==feature or self.reasons[name] or len(self.levels[name])<2 or
                (constructs is not None and constructs[name]==constructs[feature])):
                continue
            if meta.role in {'administrative_confounder', 'post_baseline_outcome', 'independent_baseline_anchor'}:
                continue
            support = int((reference & x[name].notna()).sum())
            if support >= max(3, self.settings['min_class']):
                cost = len(self.levels[name]) if meta.kind=='nominal' else 1
                scores.append((-support, name, cost))
        budget = min(self.settings['max_predictors'], max(1, int(reference.sum())//3))
        names = []
        for _, name, cost in sorted(scores):
            if cost<=budget:
                names.append(name)
                budget -= cost
        return names

    def _design(self, frame, predictors):
        arrays = []
        for feature in predictors:
            series = frame[feature]
            if self.train.metadata.at[feature, 'kind']=='nominal':
                arrays.extend(series.eq(level).fillna(False).to_numpy(float)
                              for level in self.levels[feature])
            else:
                arrays.append(series.to_numpy(float, na_value=np.nan))
        return np.column_stack(arrays)

    def _fit_chain(self):
        rng = np.random.default_rng(self.seed)
        raw = self.train.values
        eligible = self.train.eligible(self.settings['allow_unknown'])
        filled = self._initial(raw)
        predictors = {feature: self._predictors(feature) for feature in raw if not self.reasons[feature]}
        self.chain = []
        last_change = None
        for sweep in range(self.settings['mice_iterations'] if self.method=='I1' else self.settings['forest_iterations']):
            steps = []
            previous = filled.copy()
            for feature in sorted(predictors, key=lambda name: (raw[name].isna().sum(), name)):
                names = predictors[feature]
                if not names:
                    continue
                seen = raw[feature].notna().to_numpy()
                kind = self.train.metadata.at[feature, 'kind']
                values = raw.loc[seen,feature].to_numpy()
                regression = kind in (PMM_KINDS if self.method=='I1' else REGRESSION_KINDS)
                levels = None if regression else np.asarray(self.levels[feature])
                y = np.searchsorted(levels,values) if levels is not None else values
                if regression and np.ptp(y)==0:
                    continue
                observed_features = self._design(filled.loc[seen], names)
                center, scale = observed_features.mean(axis=0), observed_features.std(axis=0)
                scale = np.where(scale>0, scale, 1.)
                x = (observed_features-center)/scale
                indices = np.arange(len(y))
                options = {}
                if self.method=='I1':
                    if regression:
                        indices = rng.choice(indices, size=len(indices), replace=True)
                        model = Ridge(alpha=self.settings['ridge'])
                    else:
                        # The weighted likelihood bootstrap keeps all supported classes.
                        options['sample_weight'] = rng.exponential(size=len(y))
                        model = LogisticRegression(C=1/self.settings['ridge'], max_iter=500)
                else:
                    params = dict(n_estimators=self.settings['forest_trees'], max_features='sqrt',
                                  min_samples_leaf=self.settings['forest_leaf'], n_jobs=1,
                                  random_state=child_seed(self.seed, feature, sweep))
                    model = RandomForestRegressor(**params) if regression else RandomForestClassifier(**params)
                model.fit(x[indices], y[indices], **options)
                if isinstance(model, LogisticRegression) and model.n_iter_.max()>=model.max_iter:
                    self.diagnostics.append(dict(feature=feature, event='chain', iteration=sweep,
                                                 reason='LOGISTIC_NONCONVERGENCE'))
                    continue
                donors = (model.predict(x), y) if self.method=='I1' and regression else None
                if donors is not None and len(y)<2:
                    continue
                step = (feature, kind, names, center, scale, model, donors, levels)
                steps.append(step)
                self._apply_step(filled, raw, eligible, step, rng)
                target = filled[feature].dropna()
                self.diagnostics.append(dict(feature=feature, event='chain', iteration=sweep,
                    n_predictors=x.shape[1], n_training_targets=len(y),
                    n_donors=len(y) if donors else None,
                    pmm_k=min(self.settings['pmm_donors'],len(y)) if donors else None,
                    fit_error=float(np.mean(np.abs(model.predict(x)-y))) if regression
                              else float(np.mean(model.predict(x)!=y)),
                    mean=float(target.mean()) if kind=='continuous' else None,
                    sd=float(target.std()) if kind=='continuous' else None))
            change = self._chain_change(raw, filled, previous)
            # MissForest stops when both changes worsen, keeping the earlier sweep.
            stopped = self.method=='I3' and last_change is not None and all(
                b>=a for a,b in zip(last_change, change)) and any(b>a for a,b in zip(last_change, change))
            self.diagnostics.append(dict(event='chain_change', iteration=sweep, continuous_change=change[0],
                                         categorical_change=change[1], reason='WORSENED_STOP' if stopped else ''))
            if stopped:
                break
            self.chain.append(steps)
            last_change = change
            if self.method=='I3' and max(change)==0:
                break

    def _chain_change(self, raw, filled, previous):
        numer = denom = class_diff = class_total = 0.
        for feature, meta in self.train.metadata.iterrows():
            missing = raw[feature].isna() & filled[feature].notna() & previous[feature].notna()
            after, before = filled.loc[missing, feature], previous.loc[missing, feature]
            if meta.kind=='continuous':
                scale = scales(raw[feature].dropna())
                if scale>0:
                    numer += float((((after-before)/scale)**2).sum())
                    denom += len(after)
            else:
                class_diff += int((after!=before).sum())
                class_total += len(after)
        return numer/max(denom, 1), class_diff/max(class_total, 1)

    def _apply_step(self, filled, raw, eligible, step, rng):
        feature, kind, names, center, scale, model, donors, levels = step
        rows = eligible[feature] & raw[feature].isna() & raw[names].notna().any(axis=1)
        if not rows.any():
            return rows
        x = (self._design(filled.loc[rows], names)-center)/scale
        if donors is not None:
            scores, values = donors
            distance = np.abs(model.predict(x)[:, None]-scores[None, :])
            k = min(self.settings['pmm_donors'], len(values))
            nearest = np.argsort(distance, axis=1, kind='stable')[:, :k]
            predicted = values[nearest[np.arange(len(x)), rng.integers(k, size=len(x))]]
        elif self.method=='I1' and levels is not None:
            probabilities = model.predict_proba(x)
            selected = (rng.random(size=(len(x), 1)) > probabilities.cumsum(axis=1)).sum(axis=1)
            predicted = model.classes_[np.minimum(selected, len(model.classes_)-1)]
        else:
            predicted = model.predict(x)
        if levels is None and kind in DISCRETE and donors is None:
            predicted = project_to_support(predicted, self.levels[feature])
        filled.loc[rows, feature] = levels[predicted] if levels is not None else predicted
        return rows

    def _low_rank(self, raw, rank, shrink, *, phase='final', inner_fold=None):
        if self.method == 'I2':
            meta = self.train.metadata.loc[raw.columns]
            weights = family_weights(meta)
            if {'domain','subdomain','construct'} <= set(meta):
                fields = ['domain','subdomain','construct']
                constructs = meta.groupby(fields[:2],dropna=False).construct.transform('nunique')
                subdomains = meta.groupby('domain',dropna=False).subdomain.transform('nunique')
                sizes = meta.groupby(fields,dropna=False).domain.transform('size')
                weights = (1/(sizes*constructs*subdomains)).to_dict()
            model = MaskedNMF(rank, self.settings, self.seed)
            started = monotonic()
            reason = ''
            try:
                model.fit(raw, [weights[c] for c in raw])
            except FactorFailure as exc:
                reason = str(exc)
                raise NotEstimable(reason) from exc
            finally:
                if self.settings.get('nmf_diagnostic_audit', False):
                    context = dict(nmf_phase=phase, inner_fold=inner_fold, n_train=len(raw),
                                   n_continuous_features=raw.shape[1])
                    self.diagnostics.extend({**context, **row} for row in model.start_diagnostics)
                    self.diagnostics.append(dict(event='nmf_fit_attempt', **context, rank=rank,
                        reason=reason, status='NOT_ESTIMABLE' if reason else 'PASS',
                        seconds=monotonic()-started, **model.diagnostics))
            scale = raw.apply(lambda col: scales(col.dropna()))
            return model.minimums, scale, model, dict(rank=rank, estimator='nmf_regularized',
                converged=True, **model.diagnostics)
        center = raw.median()
        scale = raw.apply(lambda col: scales(col.dropna()))
        z = ((raw-center)/scale).to_numpy(float)
        observed = np.isfinite(z)
        filled = np.where(observed, z, 0.)
        largest = np.linalg.svd(filled, compute_uv=False)[0]
        for iteration in range(self.settings['low_rank_iterations']):
            left, singular, right = np.linalg.svd(filled, full_matrices=False)
            value = np.maximum(singular[:rank]-largest*shrink, 0.)
            completed = (left[:, :rank]*value) @ right[:rank]
            updated = np.where(observed, z, completed)
            relative = np.linalg.norm(updated-filled)/max(1., np.linalg.norm(filled))
            filled = updated
            if relative <= self.settings['low_rank_tolerance']:
                break
        active = value>0
        if not active.any():
            raise NotEstimable('LOW_RANK_COLLAPSE')
        return center, scale, right[:rank][active].T, dict(
            rank=int(active.sum()), penalty=largest*shrink, iterations=iteration+1,
            relative_change=float(relative), converged=relative<=self.settings['low_rank_tolerance'],
            observed_loss=float(np.mean((completed[observed]-z[observed])**2)))

    def _fit_low_rank(self):
        names = [c for c, row in self.train.metadata.iterrows()
                 if (row.kind == 'continuous' or self.method == 'SVD_BENCHMARK' and row.kind in REGRESSION_KINDS) and not self.reasons[c] and len(self.levels[c])>1]
        raw = self.train.values[names]
        if self.method=='I2':
            raw = raw.where(self.train.eligible(self.settings['allow_unknown'])[names])
        self.low_rank = None
        limit = min(raw.shape)-1
        if limit<1:
            self.diagnostics.append(dict(event='tuning', reason='INSUFFICIENT_CONTINUOUS_FACTORS'))
            return
        rng = np.random.default_rng(child_seed(self.seed, 'inner_tuning'))
        folds = []
        groups = np.asarray(self.groups if self.groups is not None else raw.index)
        for held in np.array_split(rng.permutation(pd.unique(groups)), self.settings['inner_folds']):
            rows = np.flatnonzero(np.isin(groups, held))
            if len(rows)==0:
                continue
            test = raw.iloc[rows]
            mask = pd.DataFrame(rng.random(test.shape)<.2, index=test.index, columns=test.columns) & test.notna()
            adjustment = raw.drop(index=test.index)
            if len(adjustment)<3 or (adjustment.nunique()<2).any() or not mask.any().any():
                continue
            folds.append((adjustment, test, mask))
        chosen = None
        for rank in sorted({min(limit, val) for val in self.settings['low_rank_ranks']}):
            for shrink in ([self.settings['nmf_penalty']] if self.method=='I2' else self.settings['low_rank_shrinkage']):
                scores = []
                for inner_fold, (adjustment, test, mask) in enumerate(folds):
                    if rank>=min(adjustment.shape):
                        continue
                    try:
                        model = self._low_rank(adjustment, rank, shrink, phase='inner', inner_fold=inner_fold)
                    except NotEstimable:
                        continue
                    estimate = self._project(test.mask(mask), model)
                    residual = (estimate-test)/model[1]
                    scored = residual.where(mask).stack()
                    if self.method=='I2' and self.settings.get('nmf_diagnostic_audit', False):
                        self.diagnostics.append(dict(event='nmf_inner_projection', rank=rank, inner_fold=inner_fold,
                            n_evaluable=int(mask.to_numpy().sum()), n_imputed=len(scored),
                            **model[2].diagnostics))
                    if len(scored):
                        # Charge uncovered held targets a fixed loss in training-scale units.
                        missing = int(mask.to_numpy().sum())-len(scored)
                        scores.append(float(((scored**2).sum()+4*missing)/(len(scored)+missing)))
                if scores and (chosen is None or (np.mean(scores), rank, shrink)<chosen):
                    chosen = (np.mean(scores), rank, shrink)
        if chosen is None:
            self.diagnostics.append(dict(event='tuning', reason='LOW_RANK_TUNING_NOT_ESTIMABLE'))
            return
        error, rank, shrink = chosen
        try:
            self.low_rank = self._low_rank(raw, rank, shrink)
        except NotEstimable as exc:
            self.diagnostics.append(dict(event='low_rank', reason=str(exc)))
            return
        self.diagnostics.append(dict(event='low_rank', requested_rank=rank, masked_loss=error,
                                     n_inner_folds=len(folds), **self.low_rank[3]))

    def _project(self, raw, model):
        center, scale, loadings, _ = model
        if isinstance(loadings, MaskedNMF):
            return loadings.predict(raw)
        z = ((raw[center.index]-center)/scale).to_numpy(float)
        estimate = np.full_like(z, np.nan)
        penalty = self.settings['ridge']*np.eye(loadings.shape[1])
        for i, row in enumerate(z):
            observed = np.isfinite(row)
            if observed.any():
                basis = loadings[observed]
                score = np.linalg.solve(basis.T@basis+penalty, basis.T@row[observed])
                estimate[i] = loadings @ score
        return pd.DataFrame(estimate, index=raw.index, columns=center.index)*scale+center

    def _neighbors(self, bundle, eligible):
        raw, train = bundle.values, self.train.values
        completed = raw.copy()
        weights = family_weights(self.train.metadata)
        for feature, meta in self.train.metadata.iterrows():
            target = eligible[feature] & raw[feature].isna()
            if self.reasons[feature] or not target.any():
                continue
            predictors = [c for c in train if c!=feature and len(self.levels[c])>1 and not self.reasons[c]]
            donors = train.loc[train[feature].notna()]
            if not predictors:
                continue
            spans = {c: train[c].max()-train[c].min() for c in predictors
                     if self.train.metadata.at[c,'kind']!='nominal'}
            distance, support, active = pairwise_gower(raw.loc[target, predictors], donors[predictors],
                self.train.metadata.loc[predictors], weights=weights, spans=spans)
            for i, patient in enumerate(raw.index[target]):
                same_patient = pd.array(
                    donors.index == patient, dtype='boolean'
                ).to_numpy(dtype=bool, na_value=False)
                distance[i, same_patient] = np.nan
            total = sum(weights[c] for c in active)
            valid = np.isfinite(distance) & (support>=self.settings['knn_overlap']*total)
            shared_domains = np.zeros(distance.shape,dtype=int)
            for _, names in self.train.metadata.loc[active].groupby('domain').groups.items():
                left = raw.loc[target,names].notna().to_numpy()
                right = donors.loc[:,names].notna().to_numpy()
                shared_domains += (left[:,None,:] & right[None,:,:]).any(axis=2)
            valid &= shared_domains >= self.settings['min_shared_domains']
            for row, dist, mask in zip(raw.index[target], distance, valid):
                idx = np.flatnonzero(mask)
                nearest = idx[np.argsort(dist[idx], kind='stable')[:self.settings['knn_k']]]
                if len(nearest)<self.settings['knn_min_donors']:
                    continue
                closest = donors[feature].iloc[nearest]
                mass = 1/np.maximum(dist[nearest], 1e-8)
                if meta.kind=='continuous':
                    value = np.average(closest, weights=mass)
                else:
                    votes = pd.Series(mass).groupby(closest.to_numpy()).sum()
                    value = votes.idxmax()
                completed.at[row, feature] = value
        return completed

    def transform(self, bundle, *, draw=0):
        raw, eligible = bundle.values, bundle.eligible(self.settings['allow_unknown'])
        if not raw.columns.equals(self.train.values.columns):
            raise ValueError('RECONSTRUCTION_PANEL_MISMATCH')
        completed = raw.copy()
        if self.method in {'I1', 'I3'}:
            filled = self._initial(raw)
            rng = np.random.default_rng(child_seed(self.seed, 'transform', draw))
            for steps in self.chain:
                for step in steps:
                    rows = self._apply_step(filled, raw, eligible, step, rng)
                    completed.loc[rows, step[0]] = filled.loc[rows, step[0]]
        elif self.method=='I4':
            completed = self._neighbors(bundle, eligible)
        elif self.method=='I0':
            completed = raw.fillna({name:value for name,value in self.marginals.items()
                                    if value is not None}).where(eligible | bundle.observed)
        elif self.method in ('I2','SVD_BENCHMARK') and self.low_rank is not None:
            projection = raw.where(eligible) if self.method=='I2' else raw
            estimate = self._project(projection, self.low_rank)
            if self.method=='I2':
                self.diagnostics = [entry for entry in self.diagnostics if entry['event'] not in ('projection','clinical_bound')]
                model = self.low_rank[2]
                projection_diagnostics = dict(model.diagnostics)
                if self.settings.get('nmf_diagnostic_audit', False):
                    _, _, below, insufficient, abstained, _ = model.projection_support(projection)
                    targets = (eligible & ~bundle.observed).loc[:, bundle.metadata.kind.eq('continuous')]
                    modeled = targets.loc[:, model.span.index]
                    below_gate = below if model.projection_policy=='ROW_ABSTAIN' else np.zeros(len(below),bool)
                    projection_diagnostics.update(n_continuous_targets=int(targets.to_numpy().sum()),
                        n_targets_with_incompatible_observation=int(modeled.loc[below].to_numpy().sum()),
                        n_targets_below_training_minimum=int(modeled.loc[below_gate].to_numpy().sum()),
                        n_targets_insufficient_evidence=int(modeled.loc[insufficient & ~below_gate].to_numpy().sum()),
                        n_targets_recovered_below_minimum=int(modeled.loc[below & ~abstained].to_numpy().sum()),
                        n_targets_outside_model=int(targets.drop(columns=model.span.index).to_numpy().sum()))
                self.diagnostics.append(dict(event='projection', **projection_diagnostics))
            for feature in estimate:
                rows = eligible[feature] & raw[feature].isna()
                values = estimate.loc[rows, feature].to_numpy()
                if bundle.metadata.at[feature,'kind'] in DISCRETE:
                    values = project_to_support(values, self.levels[feature])
                if self.method=='I2':
                    limits = self.train.metadata.loc[feature]
                    lower,upper = limits.get('valid_lower'),limits.get('valid_upper')
                    bounded = np.clip(values,lower if pd.notna(lower) else -np.inf,
                                      upper if pd.notna(upper) else np.inf)
                    adjusted = int(np.sum(np.isfinite(values) & (bounded!=values)))
                    if adjusted:
                        self.diagnostics.append(dict(event='clinical_bound',feature=feature,n_adjusted=adjusted))
                    values = bounded
                completed.loc[rows,feature] = values
        result = finish_completion(bundle, completed, self.train, eligible, method=self.method,
            seed=child_seed(self.seed, 'completion', draw), diagnostics=self.diagnostics)
        if self.method=='I2' and self.low_rank is not None:
            result.state = self.low_rank[2].state()
        if self.method=='I0':
            result.state = dict(estimator='median_mode', marginals=self.marginals)
        return result


def validate_completion(bundle, completed, eligible):
    raw = bundle.values
    if not completed.index.equals(raw.index) or not completed.columns.equals(raw.columns):
        raise ValueError('MISALIGNED_RECONSTRUCTION_AXES')
    if not completed.dtypes.equals(raw.dtypes) or not completed.where(bundle.observed).equals(raw):
        raise ValueError('RECONSTRUCTION_CHANGED_OBSERVED_VALUES_OR_TYPES')
    mask = completed.notna() & ~bundle.observed
    if (mask & ~eligible).any().any():
        raise ValueError('RECONSTRUCTION_CHANGED_INELIGIBLE_CELLS')
    for name, meta in bundle.metadata.iterrows():
        proposed = completed.loc[mask[name], name]
        valid = np.isfinite(proposed).all() if meta.kind=='continuous' else proposed.isin(meta.levels).all()
        if not valid:
            raise ValueError('RECONSTRUCTION_PRODUCED_INVALID_VALUES')
    return mask
