"""Training-only typed reconstruction for the Graph02 experiment matrix."""
from dataclasses import dataclass
from time import monotonic

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from .s02_reconstruction_data import NotEstimable, child_seed

METHODS = ('I0', 'I1', 'I2', 'I3', 'I4', 'I5')


@dataclass
class Reconstruction:
    values: pd.DataFrame
    imputed_mask: pd.DataFrame
    diagnostics: list


def scales(x):
    """IQR with an explicit sample SD fallback on a nonconstant feature."""
    if len(x)<2:
        return np.nan
    iqr = np.percentile(x, 75) - np.percentile(x, 25)
    return float(iqr if iqr>0 else np.std(x, ddof=1))


def marginal(x, kind):
    if x.empty:
        return None
    return x.median() if kind=='continuous' else x.mode().sort_values().iloc[0]


def family_weights(meta):
    sizes = meta.groupby('family', dropna=False).family.transform('size')
    return (1 / sizes).to_dict()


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
        numerator += np.where(valid, delta, 0.) * weight
        support += valid * weight
        active.append(feature)
    distance = np.divide(numerator, support, out=np.full(shape, np.nan), where=support>0)
    return distance, support, active


class TypedImputer:
    """Fit once per training set and draw, then reconstruct aligned visible targets."""

    def __init__(self, method, settings, seed):
        if method not in METHODS[:-1]:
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
            elif self.method in {'I1', 'I3'} and meta.kind != 'continuous':
                if observed.nunique()<2 or observed.value_counts().min()<self.settings['min_class']:
                    reason = 'INSUFFICIENT_TRAINING_CLASS_SUPPORT'
            self.reasons[feature] = reason
            self.diagnostics.append(dict(feature=feature, event='support', reason=reason, **row.to_dict()))
        if self.method in {'I1', 'I3'}:
            self._fit_chain()
        elif self.method=='I2':
            self._fit_low_rank()
        self.diagnostics.append(dict(event='fit', seconds=monotonic()-started, seed=self.seed,
                                     variant='I2_NUMERIC_PLUS_I0' if self.method=='I2' else self.method))
        return self

    def _initial(self, raw):
        return raw.fillna({key: value for key, value in self.marginals.items() if value is not None})

    def _predictors(self, feature):
        x = self.train.values
        reference = x[feature].notna()
        scores = []
        for name, meta in self.train.metadata.iterrows():
            if name==feature or self.reasons[name] or len(self.levels[name])<2:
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
                levels = np.asarray(self.levels[feature]) if kind!='continuous' else None
                y = np.searchsorted(levels,values) if levels is not None else values
                if kind=='continuous' and np.ptp(y)==0:
                    continue
                observed_features = self._design(filled.loc[seen], names)
                center, scale = observed_features.mean(axis=0), observed_features.std(axis=0)
                scale = np.where(scale>0, scale, 1.)
                x = (observed_features-center)/scale
                indices = np.arange(len(y))
                options = {}
                if self.method=='I1':
                    if kind=='continuous':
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
                    model = RandomForestRegressor(**params) if kind=='continuous' else RandomForestClassifier(**params)
                model.fit(x[indices], y[indices], **options)
                if isinstance(model, LogisticRegression) and model.n_iter_.max()>=model.max_iter:
                    self.diagnostics.append(dict(feature=feature, event='chain', iteration=sweep,
                                                 reason='LOGISTIC_NONCONVERGENCE'))
                    continue
                donors = (model.predict(x), y) if self.method=='I1' and kind=='continuous' else None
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
                    fit_error=float(np.mean(np.abs(model.predict(x)-y))) if kind=='continuous'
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
        elif self.method=='I1' and kind!='continuous':
            probabilities = model.predict_proba(x)
            selected = (rng.random(size=(len(x), 1)) > probabilities.cumsum(axis=1)).sum(axis=1)
            predicted = model.classes_[np.minimum(selected, len(model.classes_)-1)]
        else:
            predicted = model.predict(x)
        filled.loc[rows, feature] = levels[predicted] if levels is not None else predicted
        return rows

    def _low_rank(self, raw, rank, shrink):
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
                 if row.kind=='continuous' and not self.reasons[c] and len(self.levels[c])>1]
        raw = self.train.values[names]
        self.low_rank = None
        limit = min(raw.shape)-1
        if limit<1:
            self.diagnostics.append(dict(event='tuning', reason='INSUFFICIENT_CONTINUOUS_FACTORS'))
            return
        rng = np.random.default_rng(child_seed(self.seed, 'inner_tuning'))
        folds = []
        for rows in np.array_split(rng.permutation(len(raw)), self.settings['inner_folds']):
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
            for shrink in self.settings['low_rank_shrinkage']:
                scores = []
                for adjustment, test, mask in folds:
                    if rank>=min(adjustment.shape):
                        continue
                    try:
                        model = self._low_rank(adjustment, rank, shrink)
                    except NotEstimable:
                        continue
                    estimate = self._project(test.mask(mask), model)
                    residual = (estimate-test)/model[1]
                    scored = residual.where(mask).stack()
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
            distance, support, active = pairwise_gower(raw.loc[target, predictors], donors[predictors],
                self.train.metadata.loc[predictors], weights=weights)
            total = sum(weights[c] for c in active)
            valid = np.isfinite(distance) & (support>=self.settings['knn_overlap']*total)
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
        else:
            filled = self._initial(raw)
            if self.method=='I2':
                numeric = list(bundle.metadata.index[bundle.metadata.kind.eq('continuous')])
                filled[numeric] = raw[numeric]
                if self.low_rank is not None:
                    estimate = self._project(raw, self.low_rank)
                    filled[estimate.columns] = raw[estimate.columns].fillna(estimate)
            for feature in raw:
                if not self.reasons[feature]:
                    rows = eligible[feature] & raw[feature].isna()
                    completed.loc[rows, feature] = filled.loc[rows, feature]
        mask = validate_completion(bundle, completed, eligible)
        diagnostics = self.diagnostics + [
            dict(feature=c, event='transform', n_imputed=int(mask[c].sum()),
                 n_unresolved=int((eligible[c] & completed[c].isna()).sum()),
                 reason=self.reasons[c] or ('UNSUPPORTED_RECONSTRUCTION' if (eligible[c] & completed[c].isna()).any() else ''))
            for c in completed]
        return Reconstruction(completed, mask, diagnostics)


def validate_completion(bundle, completed, eligible):
    raw = bundle.values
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
