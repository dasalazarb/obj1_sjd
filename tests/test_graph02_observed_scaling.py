from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src._internal.studies.graph.stage02.s02_observed_scaling import (
    POLICY, ObservedR0, ObservedScaler, log_decision, representation_qc,
)
from src._internal.studies.graph.stage02.s02_reconstruction_data import NotEstimable, make_bundle
from src._internal.studies.graph.stage02.s02_reconstruction_run import load_protocol
from src.studies.graph._pipeline import load_pipeline

entrypoint = import_module('src.studies.graph.02_graph_observed_scaling')
SETTINGS = dict(allow_unknown=True, min_observations=3, min_fraction=.10)


def make_panel(values, kinds=None, domains=None, constructs=None):
    kinds, domains, constructs = kinds or {}, domains or {}, constructs or {}
    values = pd.DataFrame(values, dtype=float)
    unit, family = 'synthetic_unit', 'LAB'
    meta = pd.DataFrame([
        dict(kind=kinds.get(name, 'continuous'), levels=tuple(sorted(values[name].dropna().unique())),
             encoded=(name,), encoding=(), construct=constructs.get(name, name),
             family=family, domain=domains.get(name, 'IMMUNOLOGY'),
             role='discovery_candidate', units=unit, subdomain='synthetic')
        for name in values
    ], index=values.columns)
    registry = pd.DataFrame([
        dict(feature=name, source_column=name, family=family, technical_family=family, clinical_domain=row.domain,
             subdomain=row.subdomain, derivation_group=row.construct, role=row.role, threshold='synthetic')
        for name, row in meta.iterrows()
    ])
    settings = dict(load_protocol(profile='screen', seed=20261130).settings, **SETTINGS, forest_trees=3,
                    forest_iterations=1, forest_leaf=2)
    config = dict(load_pipeline()['sensitivity'], random_seed=20261130)
    return entrypoint.support.FrozenPanel(make_bundle(values, meta), list(values), registry,
                                          dict.fromkeys(values, family), config,
                                          SimpleNamespace(settings=settings, seed=20261130))


def approve(reference=1., unit='synthetic_unit'):
    return dict(decision='LOG_APPROVED', unit=unit, u=reference, evidence=['synthetic measurement contract'],
                zeros='valid measured zero', censoring='none')


def test_scales_use_observed_and_retain_typed_semantics():
    panel = make_panel({
        'collapse': [1., 2., 5., 7.] + [np.nan] * 12, 'rare': [0.] * 15 + [1.],
        'ordinal': [0.] * 15 + [3.], 'zero_iqr': [0.] * 15 + [3.],
        'constant': [1.] * 16, 'missing': [np.nan] * 16, 'unit_iqr': [0., 1.] * 8,
    }, {'rare': 'binary', 'ordinal': 'ordinal', 'zero_iqr': 'discrete_score'})
    reviews = {'ordinal': {'ordinal_range': [0, 3], 'evidence': ['synthetic range']}}
    model = ObservedR0(panel, reviews)
    imputer = model.fit_imputer('I0', 10)
    completion = imputer.transform(panel.bundle)
    assert completion.values.collapse.quantile(.75) == completion.values.collapse.quantile(.25)
    audit = model.scaler.audit.set_index('source')
    assert audit.at['collapse', 'scale'] == pytest.approx(3.75)
    assert audit.at['rare', 'scale'] == 1.
    assert audit.at['rare', 'scale_rule'] == 'TYPED_INDICATOR_RANGE'
    assert audit.at['ordinal', 'scale'] == 3.
    assert audit.at['zero_iqr', 'scale'] == pytest.approx(.75)
    assert audit.at['unit_iqr', 'scale_rule'] == 'OBSERVED_IQR'
    assert audit.at['unit_iqr', 'scale'] == 1.
    assert audit.at['constant', 'scale_rule'] == 'OBSERVED_CONSTANT'
    assert audit.at['missing', 'scale_rule'] == 'NO_OBSERVATIONS'
    assert model.scaler.transform(completion.values)[['constant', 'missing']].eq(0.).all().all()


@pytest.mark.parametrize('kind', ['continuous', 'quantized'])
def test_log_unit_invariance_with_zeros_and_projection_guard(kind):
    values = np.r_[[0., 0., 1., 2., 3., 4., 5., 7., 9.], 400.]
    transformed = []
    for factor, unit in [(1., 'unit_a'), (1e4, 'unit_b'), (1e-7, 'unit_c')]:
        panel = make_panel({'test': values * factor}, {'test': kind})
        bundle = replace(panel.bundle, metadata=panel.bundle.metadata.assign(units=unit))
        scaler = ObservedScaler.fit(bundle, SETTINGS, {'test': approve(2. * factor, unit)})
        assert scaler.audit.decision.item() == 'LOG_APPROVED'
        assert scaler.audit.observed_min.item() == 0
        transformed.append(scaler.transform(bundle.values).test.to_numpy())
        with pytest.raises(NotEstimable, match='NEGATIVE_INPUT'):
            scaler.transform(pd.DataFrame({'test': [-1.]}))
    np.testing.assert_allclose(transformed, [transformed[0]] * 3)


def test_log_strict_threshold_and_pending_evidence():
    for kind in ('continuous', 'quantized'):
        assert log_decision(kind, True, 0., 2., 'synthetic_unit', approve())[1] is None
        assert log_decision(kind, True, 0., 2.001, 'synthetic_unit', approve())[1] == 1.
    for kind in ('ordinal', 'discrete_score', 'nominal', 'binary'):
        assert log_decision(kind, True, 0., 8., 'synthetic_unit', approve())[0] == 'IDENTITY_NOT_ELIGIBLE'
    assert log_decision('continuous', True, 0., 3., 'different', approve())[0] == 'UNIT_REVIEW_REQUIRED'
    assert log_decision('continuous', True, 0., 3., '', approve())[0] == 'UNIT_REVIEW_REQUIRED'
    no_censor = dict(approve(), censoring=None)
    assert log_decision('continuous', True, 0., 3., 'synthetic_unit', no_censor)[0] == 'DOMAIN_REVIEW_REQUIRED'
    panel = make_panel({'test': [0.] * 9 + [45.]})
    model = ObservedR0(panel, {})
    assert model.scaler.pending == ['test']
    with pytest.raises(NotEstimable, match='NOT_APPROVED'):
        model.fit_imputer('I0', 0)


def test_structural_missingness_stays_out_of_fit_and_blocks_incomplete_active_geometry():
    panel = make_panel({'x': [1., 3., 4., 6., np.nan, np.nan]})
    bundle = panel.bundle
    applicability = bundle.applicability.copy()
    applicability.loc[4, 'x'] = 'NOT_APPLICABLE'
    reasons = bundle.reasons.copy()
    reasons.loc[4, 'x'] = 'NOT_APPLICABLE'
    panel.bundle = replace(bundle, applicability=applicability, reasons=reasons)
    model = ObservedR0(panel, {})
    assert model.scaler.audit.n_observed.item() == 4
    assert model.scaler.audit.n_structural.item() == 1
    result = model.fit_imputer('I0', 0).transform(panel.bundle)
    assert pd.isna(result.values.at[4, 'x'])
    assert not result.imputed_mask.at[4, 'x']
    with pytest.raises(NotEstimable, match='INCOMPLETE_ACTIVE_GEOMETRY_COLUMN'):
        model.scaler.transform(result.values)


@pytest.mark.parametrize(('column', 'construct'), [('demo__age_at_baseline', 'age'), ('alias', 'age_band')])
def test_demographic_lineage_blocks_scaling(column, construct):
    panel = make_panel({column: [1., 2., 3.]}, constructs={column: construct})
    with pytest.raises(ValueError, match='DEMOGRAPHIC_LINEAGE'):
        ObservedR0(panel, {})


def geometry_panel():
    rng = np.random.default_rng(44)
    values = rng.normal(size=(60, 24))
    values[::9, 0] = np.nan
    values[::7, 1] = np.nan
    return make_panel(dict(zip([f'x{i}' for i in range(24)], values.T, strict=True)),
                      domains={f'x{i}': 'SYSTEMIC_LABS' for i in range(12)})


def test_r0_i0_i3_use_same_scaler_and_held_out_projection_does_not_refit():
    panel = geometry_panel()
    model = ObservedR0(panel, {})
    i0 = model.fit_imputer('I0', 42)
    i3_first = model.fit_imputer('I3', 42)
    i3_second = model.fit_imputer('I3', 43)
    spaces = [model.space(model_imputer, draw=draw)[0]
              for model_imputer, draw in ((i0, 0), (i3_first, 0), (i3_second, 1))]
    for space in spaces:
        assert space.legacy_rep.observed_scaler is model.scaler
        assert space.legacy_rep.scaling_policy == POLICY
        np.testing.assert_allclose(space.cluster, space.legacy_rep.project(space.raw.iloc[:, ::-1]))
    assert not spaces[1].raw.equals(spaces[2].raw)
    train = model.training_subset(panel.bundle.values.index[:45])
    fitted = train.fit_imputer('I0', 0)
    space, _ = train.space(fitted)
    held_out = panel.bundle.slice(rows=panel.bundle.values.index[45:])
    before = train.scaler.audit.copy()
    assert train.project(fitted, space, held_out).shape == (15, space.cluster.shape[1])
    pd.testing.assert_frame_equal(train.scaler.audit, before)
    assert train.scaler.training_id != model.scaler.training_id
    assert train.scaler.audit.center.ne(model.scaler.audit.center).any()
    assert 'eligibility_changed' in train.scaler.audit


def test_qc_audits_all_retained_components_and_reports_absent_domains():
    panel = geometry_panel()
    model = ObservedR0(panel, {})
    space, completion = model.space(model.fit_imputer('I0', 42))
    real_domains = ['IMMUNOLOGY', 'SYSTEMIC_LABS']
    qc, tables = representation_qc(model, space, completion, real_domains, domain_minimum=.01)
    assert qc['status'] == 'PASS', qc
    by_pc = tables['domain_contribution_by_pc.csv']
    assert by_pc.pc.nunique() == space.cluster.shape[1] > 2
    np.testing.assert_allclose(by_pc.groupby('pc').squared_loading.sum(), 1.)
    assert by_pc.retained_share.sum() == pytest.approx(1.)
    assert by_pc.lens_share.sum() == pytest.approx(1.)
    for _, group in tables['feature_contribution.csv'].groupby('level'):
        assert group.share.sum() == pytest.approx(1.)
    blocked, _ = representation_qc(model, space, completion, real_domains + ['IMAGING'], domain_minimum=.01)
    assert blocked['status'] == 'QC_BLOCKED'
    assert blocked['reasons'] == ['DOMAIN_ABSENT_OR_NOT_ESTIMABLE: IMAGING']
    assert blocked['n_mapper_refits'] == 0


def test_qc_blocks_dominant_construct_and_gate_prevents_any_pca(monkeypatch):
    values = np.linspace(-1., 1., 30)
    panel = make_panel({'a': values, 'b': values ** 2, 'c': values ** 3})
    model = ObservedR0(panel, {})
    space, completion = model.space(model.fit_imputer('I0', 42))
    qc, _ = representation_qc(model, space, completion, ['IMMUNOLOGY'], domain_minimum=.01)
    assert qc['status'] == 'QC_BLOCKED'
    assert any(reason.startswith('CONSTRUCT_ABOVE_10_PERCENT') for reason in qc['reasons'])
    monkeypatch.setattr(model, 'fit_imputer', lambda *a: pytest.fail('PCA preconditions not met'))
    qc, tables = entrypoint.evaluate_reference(model, ['IMMUNOLOGY'], {'approved': False, 'minimum': .01})
    assert qc['status'] == 'QC_BLOCKED' and qc['n_pca_fits'] == 0 and not tables

def test_v2_observed_reference_frozen_candidates_and_qc_alias():
    from src._internal.studies.graph.stage02.s02_observed_scaling import APPROVED_POLICY
    review = {'x': {'decision': 'OBSERVED_LOG_APPROVED'}}
    values = np.array([0., 0., 0., 1., 3., 8.])
    fitted = []
    for factor in (1., 1000.):
        panel = make_panel({'x': values * factor, 'unselected': [0., 0., 0., 0., 0., 999.]},
                           domains={'x': 'GLANDULAR', 'unselected': 'HISTOPATHOLOGY'})
        model = ObservedR0(panel, review)
        assert model.scaler.policy == APPROVED_POLICY
        a = model.scaler.audit.set_index('source')
        assert a.at['x', 'u'] == pytest.approx(.5 * factor)
        assert a.at['x', 'decision'] == 'LOG_APPROVED'
        assert a.at['unselected', 'decision'] == 'IDENTITY_NOT_ELIGIBLE'
        assert set(a.qc_domain) == {'SALIVARY_GLAND'}
        assert set(a.original_clinical_domain) == {'GLANDULAR', 'HISTOPATHOLOGY'}
        fitted.append(model.scaler.transform(panel.bundle.values).x)
    np.testing.assert_allclose(fitted[0], fitted[1])


def test_v2_reference_fallback_and_negatives():
    from src._internal.studies.graph.stage02.s02_observed_scaling import training_log_decision
    review = {'decision': 'OBSERVED_LOG_APPROVED'}
    assert training_log_decision('continuous', np.array([0., 0., 0., 2., 4.]), True, review) == ('LOG_APPROVED', 2., 'OBSERVED_Q3')
    assert training_log_decision('continuous', np.array([0., 0., 0., 0., 4.]), True, review) == ('NOT_APPLICABLE', None, 'MEDIAN_AND_Q3_ZERO')
    with pytest.raises(NotEstimable, match='NEGATIVE'):
        training_log_decision('continuous', np.array([-1., 2., 3.]), True, review)
