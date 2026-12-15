"""Regularized NMF on observed continuous cells, with inductive NNLS scoring."""
from time import monotonic

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from threadpoolctl import threadpool_limits

from .s02_missingness_registry import NotEstimable


def objective(vector, z, mask, weights, rank, penalty):
    """Index before subtraction so even NaN/Inf placeholders have no effect."""
    n = len(z)
    w = vector[:n*rank].reshape(n, rank)
    h = vector[n*rank:].reshape(rank, -1)
    residual = w @ h
    residual[~mask] = 0
    residual[mask] -= z[mask]
    weighted = residual * weights
    value = np.sum(residual * weighted) + penalty * np.sum(vector**2)
    gradient = np.concatenate(((weighted @ h.T).ravel(), (w.T @ weighted).ravel()))
    return value, 2 * (gradient + penalty * vector)


class MaskedNMF:
    def __init__(self, rank, settings, seed):
        self.rank, self.seed = int(rank), int(seed)
        self.penalty = float(settings.get('nmf_penalty', .1))
        self.starts = int(settings.get('nmf_starts', 3))
        self.minimum = int(settings.get('nmf_min_observed', 1))
        self.projection_policy = settings.get('nmf_projection_policy', 'ROW_ABSTAIN')
        if self.projection_policy not in {'ROW_ABSTAIN', 'EXCLUDE_INCOMPATIBLE'}:
            raise ValueError('INVALID_NMF_PROJECTION_POLICY')
        self.options = dict(maxiter=settings.get('max_iterations', settings.get('nmf_iterations', settings.get('low_rank_iterations'))),
                            ftol=settings.get('convergence_tolerance', settings.get('low_rank_tolerance')))
        if min(self.penalty, self.starts, self.minimum, *self.options.values()) <= 0:
            raise ValueError('INVALID_NMF_SETTINGS')
        self.diagnostics = dict(convergence_status='NOT_STARTED', iterations_run=0)
        self.audit_starts = settings.get('nmf_diagnostic_audit', False)
        self.start_diagnostics = []

    def fit(self, raw, weights):
        x = raw.to_numpy(dtype=float, na_value=np.nan)
        mask = np.isfinite(x)
        mask[mask.sum(axis=1) < self.minimum] = False
        n, p = x.shape
        if not 0 < self.rank < min(mask.any(axis=1).sum(), p) or (mask.sum(axis=0)<2).any():
            raise NotEstimable('NMF_INSUFFICIENT_TRAINING_SUPPORT')
        observed = raw.where(mask)
        self.minimums = observed.min().astype(float)
        self.span = observed.max().astype(float) - self.minimums
        if (self.span <= 0).any() or np.isinf(x).any():
            raise NotEstimable('NMF_INVALID_TRAINING_RANGE')
        self.weights = np.asarray(weights, float)
        if (self.weights.shape != (p,) or not np.isfinite(self.weights).all()
                or (self.weights <= 0).any()):
            raise ValueError('INVALID_NMF_FEATURE_WEIGHTS')
        self.weights = self.weights / self.weights.mean()
        z = (x - self.minimums.to_numpy()) / self.span.to_numpy()
        rng = np.random.default_rng(self.seed)
        best, losses = None, []
        with threadpool_limits(limits=1):
            for start in range(self.starts):
                initial = rng.uniform(.05, 1, size=(n+p)*self.rank) / np.sqrt(self.rank)
                started = monotonic()
                result = minimize(objective, initial, args=(z, mask, self.weights, self.rank, self.penalty),
                                  method='L-BFGS-B', jac=True, bounds=[(0, None)]*len(initial),
                                  options=self.options)
                self.diagnostics.update(iterations_run=result.nit, convergence_status='NMF_NONCONVERGENCE')
                converged = bool(result.success and np.isfinite(result.fun) and result.x.any())
                if self.audit_starts:
                    self.start_diagnostics.append(dict(event='nmf_start', nmf_start=start,
                        rank=self.rank, fit_seed=self.seed, max_iterations=self.options['maxiter'],
                        iterations_run=int(result.nit), optimizer_status=int(result.status),
                        convergence_status='CONVERGED' if converged else 'NMF_NONCONVERGENCE',
                        optimizer_message=str(result.message), objective_value=float(result.fun),
                        seconds=monotonic()-started))
                if converged:
                    losses.append(result.fun)
                    if best is None or result.fun < best.fun:
                        best, selected = result, start
        if best is None:
            raise NotEstimable('NMF_NONCONVERGENCE')
        self.W = best.x[:n*self.rank].reshape(n, self.rank)
        self.H = best.x[n*self.rank:].reshape(self.rank, p)
        self.iterations = best.nit
        self.diagnostics.update(iterations_run=best.nit, convergence_status='CONVERGED',
            objective_value=float(best.fun), nmf_penalty=self.penalty, nmf_start=selected,
            n_starts=self.starts, n_converged=len(losses), initialization_loss_range=float(np.ptp(losses)),
            observed_loss=float(np.mean(((self.W @ self.H)[mask] - z[mask])**2)))
        return self

    def state(self):
        return dict(estimator='nmf_regularized', columns=list(self.span.index),
                    minimum=self.minimums.tolist(), span=self.span.tolist(), H=self.H.tolist(),
                    weights=self.weights.tolist(), penalty=self.penalty, minimum_observed=self.minimum,
                    projection_policy=self.projection_policy)

    def projection_support(self, raw):
        """Keep incompatible observations out of NNLS, not out of the patient record."""
        z = ((raw[self.span.index] - self.minimums) / self.span).to_numpy(float, na_value=np.nan)
        incompatible = np.isfinite(z) & (z < 0)
        below = incompatible.any(axis=1)
        valid = np.isfinite(z)
        if self.projection_policy == 'EXCLUDE_INCOMPATIBLE':
            valid &= ~incompatible
            # Do not relax the existing support rule for unaffected patients.
            required = np.where(below, max(self.minimum, self.rank), self.minimum)
            insufficient = valid.sum(axis=1) < required
            for i in np.flatnonzero(below & ~insufficient):
                if np.linalg.matrix_rank(self.H[:, valid[i]].T) < self.rank:
                    insufficient[i] = True
            abstained = insufficient.copy()
        else:
            insufficient = valid.sum(axis=1) < self.minimum
            abstained = below | insufficient
        return z, valid, below, insufficient, abstained, incompatible

    def predict(self, raw):
        z, valid, below, insufficient, abstained, incompatible = self.projection_support(raw)
        self.diagnostics.update(projection_policy=self.projection_policy,
                                n_below_training_minimum=int(below.sum()),
                                n_insufficient_evidence=int(insufficient.sum()),
                                n_abstained=int(abstained.sum()),
                                n_incompatible_coordinates=int(incompatible.sum()),
                                n_recovered_below_minimum=int((below & ~abstained).sum()))
        estimate = np.full_like(z, np.nan)
        ridge = np.sqrt(self.penalty)*np.eye(self.rank)
        for i in np.flatnonzero(~abstained):
            usable = valid[i]
            weights = np.sqrt(self.weights[usable])
            design = np.vstack([self.H[:, usable].T * weights[:, None], ridge])
            target = np.r_[z[i, usable] * weights, np.zeros(self.rank)]
            scores, _ = nnls(design, target)
            estimate[i] = scores @ self.H
        return pd.DataFrame(estimate, index=raw.index, columns=self.span.index)*self.span + self.minimums

    def transform(self, raw):
        return raw.fillna(self.predict(raw))
