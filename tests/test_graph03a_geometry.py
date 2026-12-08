from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src._internal.studies.graph.stage02.s02_focused_geometry import gower_observed
from src._internal.studies.graph.stage03.dimensional.d03_geometry import GeometryModel, MFA, ObservedGower, encode
from src._internal.studies.graph.stage03.dimensional.d03_missingness import masking_plan
from src._internal.studies.graph.stage03.dimensional.d03_statistics import candidates, graph_statistics, neighbors, tie_ranks
from src._internal.studies.graph.stage03.dimensional.d03_stability import principal_angles
from tests.test_graph02_observed_scaling import make_panel


def graph_model(missing=False):
    rng = np.random.default_rng(841)
    values = rng.uniform(1, 8, size=(42, 15))
    values[:, 2] += 2 * values[:, 0]
    if missing:
        values[::7, 0] = np.nan
        values[::11, 3] = np.nan
    names = [f'x{i}' for i in range(values.shape[1])]
    domains = ['IMMUNOLOGY', 'SYSTEMIC_LABS', 'GLANDULAR', 'IMAGING', 'SYMPTOMS_QOL']
    panel = make_panel(dict(zip(names, values.T)), domains={name: domains[i % 5] for i, name in enumerate(names)})
    panel.registry['exploratory_technical_eligible'] = True
    panel.registry['temporality'] = 'baseline'
    return GeometryModel(panel, {'x0': {'decision': 'OBSERVED_LOG_APPROVED'}})


def test_observed_gower_matches_complete_graph02_and_saturates_holdout():
    model = graph_model()
    b = model.panel.bundle
    fitted = ObservedGower.fit(b, model.scaler, model.settings)
    ref = fitted.distance(b)
    old, _ = gower_observed(model, b.values)
    np.testing.assert_allclose(ref.threshold(.4, .25, 2), old)
    query = b.slice(rows=[0])
    values = query.values.copy()
    values.loc[0, 'x1'] = 1e6
    out = fitted.distance(replace(query, values=values), b)
    assert out.distance.shape == (1, len(b.values))
    assert out.distance.max() <= 1
    assert next(row for row in out.mass if row['source'] == 'x1')['saturated'] == len(b.values)


def test_pairwise_support_masks_and_zero_denominator():
    model = graph_model()
    b = model.panel.bundle.slice(rows=[0, 1, 2])
    values = b.values.copy()
    values.loc[1, values.columns[1:]] = np.nan
    values.loc[2] = np.nan
    applicability = b.applicability.mask(values.isna(), 'NOT_APPLICABLE')
    reasons = b.reasons.mask(values.isna(), 'NOT_APPLICABLE')
    b = replace(b, values=values, applicability=applicability, reasons=reasons)
    gower = ObservedGower.fit(model.panel.bundle, model.scaler, model.settings).distance(b)
    assert gower.shared[0, 1] == gower.joint[0, 1] == 1
    assert gower.relative[0, 1] == 1 and gower.total[0, 1] == pytest.approx(1 / 15)
    assert gower.domains[0, 1] == 1
    assert np.isnan(gower.relative[0, 2])
    assert np.isnan(gower.threshold(.4, .25, 2)[0, 1])
    assert np.diag(gower.threshold(.4, .25, 2)).sum() == 0


def test_knn_tie_stability_and_graph_metrics():
    ids = np.array(['a', 'b', 'c', 'd'])
    d = np.array([[0, 1, 1, np.nan], [1, 0, 1, np.nan], [1, 1, 0, np.nan], [np.nan, np.nan, np.nan, 0]])
    permutation = np.array([2, 0, 3, 1])

    def knn(distance, labels, k):
        return neighbors(distance, candidates(distance, labels, labels), tie_ranks(labels, labels, 1), k)

    graph = knn(d, ids, 1)
    shuffled = knn(d[np.ix_(permutation, permutation)], ids[permutation], 1)
    np.testing.assert_array_equal(graph.edges[np.ix_(permutation, permutation)], shuffled.edges)
    stats = graph_statistics(knn(d, ids, 2))
    assert stats['n_edges'] == 6 and stats['n_isolated'] == 1
    assert stats['clustering'] == stats['largest_component_fraction'] == .75
    assert stats['reciprocity'] == 1 and stats['max_indegree'] == 2


def test_frozen_mfa_projection_and_masking_preserve_train_and_observations():
    model = graph_model(missing=True)
    whole = model.panel.bundle
    train = model.training_subset(whole.values.index[6:])
    b = train.panel.bundle
    imputer = train.fit_imputer('I0', 18)
    raw = encode(train, imputer, b, 0)
    mfa = MFA.fit(train, raw)
    np.testing.assert_allclose(mfa.project(train, raw), mfa.scores, atol=1e-12)
    query = whole.slice(rows=whole.values.index[:6])
    before = query.values.copy()
    hidden, lost, eligible = masking_plan(query, b, 2, 'MCAR', .3)
    assert (lost <= eligible).all() and (lost > 0).all()
    pd.testing.assert_frame_equal(query.values, before)
    np.testing.assert_allclose(hidden.values.where(hidden.observed), before.where(hidden.observed), equal_nan=True)
    assert not set(hidden.values.index) & set(b.values.index)
    reference = mfa.pca.components_.copy()
    assert not np.allclose(mfa.project(train, encode(train, imputer, query, 0)),
                           mfa.project(train, encode(train, imputer, hidden, 0)))
    np.testing.assert_array_equal(reference, mfa.pca.components_)


def test_principal_angles_rotation_orthogonality_and_rank_guards():
    a, _ = np.linalg.qr(np.column_stack((np.ones(10), np.random.default_rng(3).normal(size=(10, 4)))))
    x, y = a[:, 1:3], a[:, 3:5]
    same, _ = principal_angles(x, x[:, ::-1] * [-1, 1], 2)
    other, angles = principal_angles(x, y, 2)
    assert same['similarity'] == pytest.approx(1)
    assert other['similarity'] == pytest.approx(0)
    np.testing.assert_allclose(angles, 90)
    with pytest.raises(ValueError, match='INSUFFICIENT_COMMON_RANK'):
        principal_angles(x, np.column_stack((x[:, 0], x[:, 0])), 2)
