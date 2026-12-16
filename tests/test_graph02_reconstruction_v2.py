"""Contract and synthetic integration tests for the profile-based Graph02 study."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from src.studies.graph import _pipeline
from src._internal.studies.graph.stage02.s02_contracts import MANIFEST, validate_release
from src._internal.studies.graph.stage02.s02_native_completion import native_completion
from src._internal.studies.graph.stage02.s02_observation_geometry import (
    distance_space, fuse_distance, mask_distance, mask_profile, observed_distance,
)
from src._internal.studies.graph.stage02.s02_reconstruction import TypedImputer
from src._internal.studies.graph.stage02.s02_reconstruction_data import NotEstimable, make_bundle
from src._internal.studies.graph.stage02.s02_reconstruction_evaluation import artificial_mask, co_membership, robust_cores, score_target
from src._internal.studies.graph.stage02.s02_reconstruction_run import OWNED, load_protocol
from src._internal.studies.graph.stage03.s03_release_reader import read_release


@pytest.fixture
def protocol():
    return load_protocol(profile='smoke')


@pytest.fixture
def mixed():
    rng = np.random.default_rng(33)
    signal = rng.normal(size=40)
    x = pd.DataFrame({'x':signal+rng.normal(size=40)*.2, 'y':2*signal+rng.normal(size=40)*.4,
        'z':-signal+rng.normal(size=40)*.3, 'categorical':pd.array(np.where(signal>0,'b','a'),dtype='string'),
        'binary':(rng.uniform(size=40)>.3).astype(float), 'ordinal':np.tile([0.,.5,1.,.5],10)},
        index=pd.Index([f'p{i}' for i in range(40)],name='patient_id'))
    x.loc['p1','x'] = np.nan
    x.loc['p5','y'] = np.nan
    x.loc['p12','categorical'] = pd.NA
    x.loc['p10','ordinal'] = np.nan
    x.loc['p19','binary'] = np.nan
    x.loc['p21','z'] = np.nan
    meta = pd.DataFrame({'kind':['continuous','continuous','continuous','nominal','binary','ordinal'],
        'family':['LAB','LAB','PRO','EXT','EXT','EXT'], 'domain':['D01','D02','D02','D01','D01','D02'],
        'role':'feature','levels':[(),(),(),('a','b'),(0.,1.),(0.,.5,1.)]}, index=x.columns)
    return make_bundle(x,meta)


def test_bundle_conflicts_and_types(mixed):
    with pytest.raises(ValueError,match='MISALIGNED'):
        replace(mixed,metadata=mixed.metadata.iloc[::-1])
    with pytest.raises(ValueError,match='DUPLICATE'):
        replace(mixed,values=mixed.values.rename(index={'p1':'p2'}))
    invalid = mixed.values.copy()
    invalid.loc['p0','binary'] = 2.
    with pytest.raises(ValueError,match='INVALID_TYPED_FEATURE'):
        replace(mixed,values=invalid)
    applicability = mixed.applicability.copy()
    applicability.loc['p0','x'] = 'NOT_APPLICABLE'
    with pytest.raises(ValueError,match='APPLICABILITY_CONFLICT'):
        replace(mixed,applicability=applicability)
    original = mixed.observed
    mutated = mixed.observed
    mutated.iloc[0,0] = False
    pd.testing.assert_frame_equal(original,mixed.observed)


@pytest.mark.parametrize('method',['I0','I1','I2','I3','I4','I6'])
def test_implementation_preserves_types_observations_and_structural_gaps(method,mixed,protocol):
    applicability = mixed.applicability.copy()
    applicability.loc['p1','x'] = 'NOT_APPLICABLE'
    mixed = make_bundle(mixed.values,mixed.metadata,applicability=applicability)
    before = mixed.observed
    with threadpool_limits(1):
        result = TypedImputer(method,protocol.settings,26).fit(mixed).transform(mixed)
    pd.testing.assert_frame_equal(before,mixed.observed)
    pd.testing.assert_frame_equal(result.values.where(before),mixed.values)
    assert not result.imputed_mask.loc['p1','x']
    assert pd.isna(result.values.loc['p1','x'])
    assert result.provenance.loc['p1','x'] == 'STRUCTURAL_NOT_APPLICABLE'
    assert result.imputed_mask.sum().sum()>=4
    assert result.values.loc['p12','categorical'] in {'a','b'}
    assert result.values.loc['p10','ordinal'] in {0.,.5,1.}
    assert result.values.loc['p19','binary'] in {0.,1.}
    if method=='I2':
        assert result.provenance.loc['p12','categorical'] == 'MARGINAL_ABB'
        assert any(row.get('event')=='low_rank' and 'rank' in row for row in result.diagnostics)
    if method=='I3':
        assert any(row.get('event')=='chain_change' for row in result.diagnostics)


def test_pmm_bootstraps_training_parameters_and_draws_from_observed_donors(mixed,protocol):
    train = mixed.slice(mixed.values.index[:30])
    test = mixed.slice(mixed.values.index[30:])
    hidden = pd.DataFrame(False,index=test.values.index,columns=test.values.columns)
    hidden.loc[:,'x'] = True
    visible = test.hide(hidden)
    samples = []
    for seed in [1,2,3,1]:
        fit = TypedImputer('I1',protocol.settings,seed).fit(train)
        pred = fit.transform(visible).values.x
        assert pred.isin(train.values.x.dropna()).all()
        samples.append(pred)
    pd.testing.assert_series_equal(samples[0],samples[3])
    assert not samples[0].equals(samples[1])
    altered = test.values.copy()
    altered.x *= 10000
    pd.testing.assert_frame_equal(visible.values,replace(test,values=altered).hide(hidden).values)
    assert all(i in train.values.index for i in fit.train.values.index)
    assert not set(fit.train.values.index)&set(visible.values.index)


def test_knn_uses_abb_without_shared_observations(mixed,protocol):
    train = mixed.slice(mixed.values.index[:30])
    row = mixed.slice(['p39'])
    unseen = row.hide(row.observed)
    estimate = TypedImputer('I4',protocol.settings,1).fit(train).transform(unseen)
    assert estimate.imputed_mask.all().all()
    assert estimate.provenance.eq('MARGINAL_ABB').all().all()
    for feature in train.values:
        assert estimate.values[feature].isin(train.values[feature].dropna()).all()
    reference = TypedImputer('I0',protocol.settings,1).fit(train).transform(unseen)
    assert reference.imputed_mask.all().all()


def test_benchmark_hides_only_observed_cells_and_counts_unresolved(mixed):
    for scenario in ('MCAR','MAR','BLOCK','MNAR'):
        hidden = artificial_mask(mixed,scenario,.2,13)
        pd.testing.assert_frame_equal(hidden,artificial_mask(mixed,scenario,.2,13))
        assert not (hidden & ~mixed.observed).any().any()
        visible = mixed.hide(hidden)
        assert not (visible.observed & hidden).any().any()
        target = hidden.sum().idxmax()
        expected = mixed.values.loc[hidden[target],target]
        if mixed.metadata.at[target,'kind']!='continuous':
            assert len(expected)>0
            continue
        prediction = expected.copy()
        prediction.iloc[0] = np.nan
        scores = score_target(expected,prediction,mixed.values[target],'continuous',())
        assert scores['n_evaluable']==len(expected)
        assert scores['n_unresolved']==1


def test_observation_opportunity_and_reason_gates(mixed):
    opportunity = mixed.opportunity.copy()
    opportunity.loc[:,['x','y']] = True
    opportunity.loc['p1','x'] = False
    reasons = mixed.reasons.copy()
    reasons.loc['p1','x'] = 'PROTOCOL_DESIGN'
    reasons.loc['p5','y'] = 'POTENTIALLY_INFORMATIVE'
    bundle = replace(mixed,opportunity=opportunity,reasons=reasons)
    coverage = mask_profile(bundle,'B2')
    assert coverage.denominators.loc['p1','LAB']==1
    assert coverage.values.loc['p1','LAB']==1.
    assert pd.isna(coverage.values.loc['p1','EXT'])
    assert mask_profile(bundle,'B5').values.loc['p5','y']==1.
    assert mask_profile(bundle,'B6').values.loc['p1','x']==1.
    assert mask_profile(mixed,'B3').evidence.startswith('RAW_SELECTED')
    with pytest.raises(NotEstimable,match='TEMPORAL'):
        mask_profile(mixed,'B4')
    d,support = mask_distance(mask_profile(bundle,'B1'),jaccard=True)
    assert d[0,2]==0 and support[0,2]>0


def test_observed_distance_nullable_opportunity(mixed, protocol):
    bundle = mixed.slice(columns=['x', 'y', 'z'])
    opportunity = bundle.opportunity.astype('boolean')
    opportunity.loc['p1', 'x'] = False
    bundle = replace(bundle, opportunity=opportunity)
    distance, shared, total, domains = observed_distance(
        bundle, protocol.settings, min_weight=0.
    )
    assert total.dtype == np.dtype('float64')
    assert np.isfinite(total).all()
    assert total[0, 1] < total[0, 2]
    assert total[0, 2] > 0
    np.testing.assert_allclose(total, total.T)
    assert np.all(shared <= total + 1e-12)


def test_distance_endpoints_and_non_euclidean_lens(mixed,protocol):
    a = np.array([[0.,1,2],[1,0,1],[2,1,0]])
    b = np.array([[0.,2,3],[2,0,2],[3,2,0]])
    undefined = a.copy()
    undefined[1,2] = undefined[2,1] = np.nan
    np.testing.assert_array_equal(fuse_distance(a,undefined,0)[0],a)
    np.testing.assert_array_equal(fuse_distance(undefined,b,1)[0],b/2)
    np.testing.assert_array_equal(fuse_distance(a,b,.25)[0],.75*a+.25*b/2)
    with pytest.raises(NotEstimable,match='INCOMPLETE_PAIRWISE'):
        fuse_distance(a,undefined,.2)
    harsh = mixed.slice(columns=['x','y','z'])
    distance,shared,total,domains = observed_distance(harsh,protocol.settings,min_weight=.99)
    assert shared[0,1]<total[0,1] and domains[0,1]==1
    assert np.isnan(distance[0,1])
    with pytest.raises(NotEstimable,match='INCOMPLETE_PAIRWISE'):
        distance_space(harsh.values,distance,'test')
    space,diagnostics = distance_space(mixed.values.iloc[:3],b,'test')
    np.testing.assert_array_equal(space.distance,b)
    assert diagnostics['positive_axes']==2


def mock_mapped(labels):
    labels = np.array(labels,dtype=float)
    supports = [set(np.flatnonzero(labels==c)) for c in range(2)]
    p = np.array([labels==0,labels==1],float).T
    return {'hard':labels,'probabilities':p,'covered':np.isfinite(labels),
            'community_sets':supports,'supported':np.array([True,True])}


def test_consensus_draw_balance_permutation_and_zero_support(protocol):
    a = mock_mapped([0,0,1,np.nan])
    permuted = mock_mapped([1,1,0,np.nan])
    b = mock_mapped([0,1,1,np.nan])
    consensus = co_membership({'R0':{'I0':[b],'I1':[a,permuted,a,permuted]}},4)
    assert consensus['hard'][0,1]==pytest.approx(.5)
    assert consensus['soft'][0,1]==pytest.approx(.5)
    assert consensus['draw_count'][0,1]==5
    assert consensus['hard_w'][0,3]==0 and np.isnan(consensus['hard'][0,3])
    hard = np.array([[1,.9,0],[.9,1,.9],[0,.9,1]])
    settings = {**protocol.settings,'min_core_size':2}
    cores = robust_cores({'hard':hard,'hard_w':np.ones_like(hard),'representation_count':np.ones_like(hard)},settings,
                          min_representations=1)
    assert len(cores)==1 and set(cores[0]) != {0,1,2}


def test_native_dependency_and_hierarchy_gate(monkeypatch,mixed,protocol):
    monkeypatch.setattr('src._internal.studies.graph.stage02.s02_native_completion.shutil.which',lambda _:None)
    arguments = ([],{},{},{},protocol.settings,1)
    with pytest.raises(NotEstimable,match='RSCRIPT_UNAVAILABLE'):
        native_completion(mixed,'R0',*arguments)
    with pytest.raises(NotEstimable,match='HIERARCHICAL'):
        native_completion(mixed,'R2',*arguments)


def test_operational_profiles_use_stable_separate_destinations(tmp_path, monkeypatch):
    from argparse import Namespace
    from src._internal.studies.graph.stage02 import s02_pipeline, s02_reconstruction_cli

    cfg = _pipeline.load_pipeline()
    canonical = tmp_path / 'outputs' / 'tables' / 'studies' / 'graph' / '02_graph_representation_sensitivity'
    cfg['paths']['output_02'] = str(canonical)
    effective = tmp_path / 'effective.parquet'
    pd.DataFrame({'fixture': [1]}).to_parquet(effective)
    cfg['paths']['integrated'] = str(effective)

    def publish_fixture(config, *, root, preflight_only):
        root.mkdir(parents=True, exist_ok=True)
        (root / s02_reconstruction_cli.RECONSTRUCTION_MANIFEST).write_text('{}')
        return root

    monkeypatch.setattr(s02_pipeline, 'run', publish_fixture)
    args = Namespace(profile='screen', synthetic=False, input=None,
                     config=None, seed=None, stage='release', dry_run=False,
                     preflight_only=False, resume=False, output_dir=None, workers=1)
    screen = s02_reconstruction_cli.run_profile(cfg, args)
    assert screen == canonical / 'reconstruction' / 'clinical' / 'screen' / 'release'
    assert s02_reconstruction_cli.run_profile(cfg, args) == screen
    args.stage = 'diagnostics'
    assert s02_reconstruction_cli.run_profile(cfg, args) == screen.with_name('diagnostics')
    args.stage = 'release'
    args.preflight_only = True
    assert s02_reconstruction_cli.run_profile(cfg, args) == screen.with_name('preflight')
    args.profile, args.preflight_only = 'full', False
    assert s02_reconstruction_cli.run_profile(cfg, args) == screen.parents[1] / 'full' / 'release'
    args.profile = 'smoke'
    assert s02_reconstruction_cli.run_profile(cfg, args) == canonical / 'reconstruction' / 'synthetic' / 'smoke' / 'release'


@pytest.fixture(scope='module')
def smoke_release(tmp_path_factory):
    import runpy
    graph = Path(__file__).parents[1]/'src/studies/graph/02_graph_representation_sensitivity.py'
    entrypoint = runpy.run_path(str(graph))['main']
    root = tmp_path_factory.mktemp('graph02-v2')
    result = entrypoint(['--profile','smoke','--output-dir',str(root),'--resume'])
    assert result['run_dir'].is_relative_to(root/'synthetic')
    return result['manifest'],entrypoint,root


def test_smoke_release_and_graph03_checksums(smoke_release,monkeypatch):
    path,_,_ = smoke_release
    module = 'src._internal.studies.graph.stage02.s02_reconstruction.TypedImputer'
    monkeypatch.setattr(f'{module}.fit',lambda *args,**kwargs: pytest.fail('Graph03 must not refit'))
    graph03,_,frames = read_release(_pipeline.load_pipeline(),path)
    metadata = json.loads((path.parent/'02_release_manifest.json').read_text())
    assert metadata['scientific_status']=='CLINICAL_RUN_NOT_EXECUTED'
    assert graph03['primary_reference_id']=='R0' and graph03['reconstruction_v2']['graph03_defining'] is False
    assert set(frames['baseline_raw'].patient_id) == set(frames['membership'].patient_id)
    assert OWNED<=set(p.name for p in path.parent.iterdir())
    registry = pd.read_csv(path.parent/'02_experiment_manifest.csv')
    native = registry.loc[registry.kind.eq('values') & registry.panel.eq('NATIVE')]
    assert len(native[['representation','method']].drop_duplicates())==35
    assert set(native.loc[native.status.eq('PASS'),'representation'])=={'R0','R1','R2','R3','R4'}
    assert native.loc[native.representation.eq('R3') & native.method.eq('I5'),'status'].tolist()==['NOT_APPLICABLE']
    assert not registry.kind.isin(['legacy_missingness','factorial']).any()
    assert registry.experiment_id.is_unique
    assert set(registry.loc[registry.kind.isin(['mask_only','mask_only_link']),'mask'])=={f'B{i}' for i in range(1,7)}
    output = path.parent/'02_patient_membership.parquet'
    original = output.read_bytes()
    try:
        output.write_bytes(original+b'\n')
        with pytest.raises(ValueError,match='SHA_MISMATCH'):
            validate_release(path)
    finally:
        output.write_bytes(original)


def test_versioned_resume_verifies_existing_results(smoke_release):
    path,entrypoint,root = smoke_release
    replay = entrypoint(['--profile','smoke','--output-dir',str(root),'--resume'])
    assert replay['manifest']==path
    assert replay['execution_status']=='VERIFIED_EXISTING'



def test_abb_training_pool_excludes_hidden_and_held_out_targets(mixed,protocol):
    train = mixed.slice(mixed.values.index[:30])
    test = mixed.slice(mixed.values.index[30:])
    hidden = test.observed
    visible = test.hide(hidden)
    fit = TypedImputer('I6',protocol.settings,114).fit(train)
    draws = [fit.transform(visible, draw=draw) for draw in range(12)]
    pd.testing.assert_frame_equal(draws[0].values, fit.transform(visible,draw=0).values)
    assert any(not draws[0].values.equals(result.values) for result in draws[1:])
    for result in draws:
        assert result.provenance.eq('MARGINAL_ABB').all().all()
        for feature in train.values:
            assert result.values[feature].isin(train.values[feature].dropna()).all()
    assert not set(visible.values.index) & set(train.values.index)


def test_abb_preserves_supported_rare_class_and_reports_empty_donor_pool(mixed,protocol):
    raw = mixed.values.copy()
    raw['categorical'] = pd.Series('a', index=raw.index, dtype='string')
    raw.loc['p0','categorical'] = 'b'
    raw.loc['p12','categorical'] = pd.NA
    raw.loc[:,'z'] = np.nan
    bundle = make_bundle(raw,mixed.metadata)
    for method in ('I1','I3','I6'):
        result = TypedImputer(method,protocol.settings,19).fit(bundle).transform(bundle)
        assert result.values.loc['p0','categorical'] == 'b'
        assert result.provenance.loc['p12','categorical'] == 'MARGINAL_ABB'
        assert result.provenance.z.eq('UNRESOLVED').all()
        assert any(row.get('reason') == 'NO_VALID_TRAINING_DONORS' and row.get('feature') == 'z'
                   for row in result.diagnostics)


def test_discrete_i0_median_projects_to_observed_support():
    from src._internal.studies.graph.stage02.s02_reconstruction import marginal
    assert marginal(pd.Series([1., 3.]), 'discrete_score') == 1.


def test_shared_effective_catalog_and_next_clinical_visit():
    from src.studies.graph._baseline_preparation import prepare_baseline

    n = 40
    anchor = pd.Timestamp('2022-01-01')
    idx = np.arange(n)
    baseline = pd.DataFrame({
        'patient_id': [f'p{i:02}' for i in idx],
        'clinical_episode_id': 'initial', 'clinical_anchor_date': anchor,
        'clinical_baseline_date': anchor, 'clinical_visit': True,
        'clinical_visit_number': 1, 'is_clinical_baseline': True,
        'demo__age_at_baseline': 38+idx/6, 'demo__age_at_visit': 38+idx/6,
        'demo__sex': np.where(idx%7, 'female', 'male'),
        'demo__race': np.where(idx%2, 'White', 'Asian'),
        'demo__ethnicity': np.where(idx%3, 'Hispanic', 'Not Hispanic'),
        'demo__protocol': 'old-protocol',
        'lab__sodium__value': np.where(idx<28,135+idx%6,np.nan),
        'lab__novel_bilirubin__value': np.where(idx<35,.1+idx/100,np.nan),
        'lab__hscrp__value': np.where(idx<20,.3+idx/100,np.nan),
        'lab__cryoglobulins__text': ['neg','negative','pos','indeterminate']*(n//4),
        'ext__biopsy_focus_score': np.where(idx<26,idx/10,np.nan),
        'ext__ocular_schirmer_min': np.where(idx<32,idx%14,np.nan),
        'ext__sgus_omeract_l_parotid_grade': np.where(idx<11,idx%4,np.nan),
        'essdai__total': idx%8, 'esspri__total': idx%5, 'lab__hla_drb1__value': idx%2,
        'pop__status': 'Pop1',
    })
    features = [c for c in baseline if c.startswith(('lab__','ext__')) and 'hla' not in c]
    baseline.loc[[35,36,37,38,39],features] = np.nan
    baseline.loc[35:39,'demo__age_at_visit'] = np.nan
    baseline.loc[0,'lab__novel_bilirubin__value'] = 0.0
    baseline['lab__novel_bilirubin__measurement_date'] = anchor
    baseline.loc[3,'lab__novel_bilirubin__measurement_date'] = pd.Timestamp('2022-02-01')

    def visit(patient, name, days, order, *, clinical=True, has_values=True):
        row = baseline.loc[[patient]].copy()
        row.loc[:,features] = baseline.loc[1,features].to_numpy() if has_values else np.nan
        row = row.assign(clinical_episode_id=name, clinical_anchor_date=anchor+pd.Timedelta(days=days),
                         clinical_visit_number=order, is_clinical_baseline=False,
                         clinical_visit=clinical, demo__protocol='new-protocol', demo__age_at_visit=48.)
        return row

    episodes = pd.concat([
        baseline,visit(35,'same-day-next',0,2),visit(35,'admin',0,2,clinical=False),
        visit(36,'next-insufficient',30,2,has_values=False),visit(36,'third',50,3),
        visit(37,'ambiguous',0,1),visit(38,'admin-only',2,2,clinical=False),
        visit(0,'already-supported',3,2),
    ], ignore_index=True)
    episodes.loc[39,'is_clinical_baseline'] = False
    before = episodes.copy(deep=True)
    lab_map = pd.DataFrame(columns=['lab','s4_group','s4_subgroup','mapping_status'])
    result = prepare_baseline(episodes, lab_map)
    selection = result.selection.set_index('patient_id')
    assert selection.loc['p00','selected_baseline_episode_id'] == 'initial'
    assert selection.loc['p35','selected_baseline_episode_id'] == 'same-day-next'
    assert selection.loc['p35','baseline_shift_days'] == 0
    assert selection.loc['p36','reason'] == 'INSUFFICIENT_NEXT_CLINICAL_SUPPORT'
    assert selection.loc['p37','reason'] == 'AMBIGUOUS_NEXT_VISIT_ORDER'
    assert selection.loc['p38','reason'] == 'NO_NEXT_CLINICAL_VISIT'
    assert selection.loc['p39','reason'] == 'NO_OFFICIAL_BASELINE'
    selected = result.baseline.set_index('patient_id')
    assert selected.loc['p35','demo__age_at_baseline'] == 48.
    assert selected.loc['p00','lab__novel_bilirubin__value'] == 0.
    assert pd.isna(selected.loc['p03','lab__novel_bilirubin__value'])
    assert selected.loc['p01','lab__cryoglobulins__text'] == 0.
    assert pd.isna(selected.loc['p03','lab__cryoglobulins__text'])
    assert 'lab__sodium__value' in result.typed
    assert 'lab__novel_bilirubin__value' in result.typed
    assert 'lab__hscrp__value' in result.typed
    assert 'ext__biopsy_focus_score' in result.typed
    assert 'ext__sgus_omeract_l_parotid_grade' not in result.typed
    assert not set(result.typed) & {'demo__protocol','essdai__total','esspri__total','lab__hla_drb1__value','pop__status'}
    assert selection.loc['p35','original_clinical_coverage'] == 0.
    assert result.manifest.set_index('feature').loc['lab__sodium__value','coverage_pre'] >= .70
    assert isinstance(result.typed['demo__race'].dtype,pd.StringDtype)
    pd.testing.assert_frame_equal(episodes,before)


@pytest.mark.parametrize('constructs, expected', [(20,'official'), (21,'next')])
def test_baseline_support_boundary_is_not_rounded(constructs, expected):
    from src.studies.graph._baseline_preparation import prepare_baseline

    n = 25
    anchor = pd.Timestamp('2022-01-01')
    rng = np.random.default_rng(318)
    clinical = [f'lab__sodium_assay_{i}__value' for i in range(constructs)]
    official = pd.DataFrame(rng.uniform(130,148,(n,constructs)),columns=clinical)
    official.loc[0,clinical[1:]] = np.nan
    official = official.assign(patient_id=[f'p{i:02}' for i in range(n)],
                               clinical_episode_id='official',clinical_anchor_date=anchor,
                               is_clinical_baseline=True,clinical_visit=True,clinical_visit_number=1)
    next_visit = official.iloc[[1]].assign(patient_id='p00',clinical_episode_id='next',
                                          clinical_anchor_date=pd.Timestamp('2022-02-01'),
                                          is_clinical_baseline=False,clinical_visit_number=2)
    lab_map = pd.DataFrame(columns=['lab','s4_group','s4_subgroup','mapping_status'])
    result = prepare_baseline(pd.concat([official,next_visit],ignore_index=True),lab_map)
    first = result.selection.set_index('patient_id').loc['p00']
    assert first.preliminary_denominator == constructs
    assert first.original_clinical_coverage == 1/constructs
    assert first.selected_baseline_episode_id == expected

def test_parallel_benchmark_matches_serial(mixed, protocol):
    from src._internal.studies.graph.stage02.s02_parallel import resolve_workers
    from src._internal.studies.graph.stage02.s02_reconstruction_evaluation import benchmark
    if resolve_workers(2)<2:
        pytest.skip('Two allocated CPU cores required')
    settings = {**protocol.settings,'outer_folds':2,'inner_folds':2,'draws':1,
                'mcar_rates':[.2],'other_rates':[],'mask_repeats':1}
    with threadpool_limits(limits=1):
        serial = benchmark(mixed,settings,123,workers=1)
        parallel = benchmark(mixed,settings,123,workers=2)
    for a,b in zip(serial,parallel):
        left, right = pd.DataFrame(a), pd.DataFrame(b)
        # Wall-clock fit duration is telemetry, not a reproducible model output.
        # Its presence and validity must agree; its measured value need not.
        if 'seconds' in left or 'seconds' in right:
            assert 'seconds' in left and 'seconds' in right
            pd.testing.assert_series_equal(left['seconds'].isna(), right['seconds'].isna())
            for frame in (left, right):
                durations = frame['seconds'].dropna()
                assert np.isfinite(durations).all() and durations.ge(0).all()
            left, right = left.drop(columns='seconds'), right.drop(columns='seconds')
        pd.testing.assert_frame_equal(left,right,check_exact=False,
                                     rtol=1e-9,atol=1e-10)


def test_nmf_diagnostic_starts_keep_identical_initializations(monkeypatch, mixed, protocol):
    from scipy.optimize import OptimizeResult
    from src._internal.studies.graph.stage02 import s02_nmf
    from src._internal.studies.graph.stage02.s02_missingness_registry import NotEstimable as NmfFailure

    initializations = []
    def fail(objective, initial, *, args, method, jac, bounds, options):
        initializations.append(initial.copy())
        return OptimizeResult(success=False, x=initial, fun=1.0, nit=options['maxiter'],
                              status=1, message='iteration limit')
    monkeypatch.setattr(s02_nmf, 'minimize', fail)
    raw = mixed.values[['x','y','z']]
    for budget in (100, 300):
        model = s02_nmf.MaskedNMF(2, {**protocol.settings, 'nmf_iterations':budget,
                                      'nmf_starts':3, 'nmf_diagnostic_audit':True}, seed=17)
        with pytest.raises(NmfFailure, match='NMF_NONCONVERGENCE'):
            model.fit(raw, [1.,1.,1.])
        assert len(model.start_diagnostics)==3
        assert all(row['iterations_run']==budget and row['convergence_status']=='NMF_NONCONVERGENCE'
                   for row in model.start_diagnostics)
    for a, b in zip(initializations[:3],initializations[3:]):
        np.testing.assert_array_equal(a,b)


def test_focused_benchmark_preserves_masks_and_baseline(mixed, protocol):
    from src._internal.studies.graph.stage02.s02_reconstruction_evaluation import benchmark

    settings = {**protocol.settings, 'draws':1, 'mask_repeats':1, 'mcar_rates':[.2],
                'other_rates':[], 'nmf_diagnostic_audit':True}
    first = benchmark(mixed, settings, 33, methods=('I0','I2'))
    second = benchmark(mixed, {**settings, 'nmf_iterations':100}, 33, methods=('I0','I2'))
    assert first[3]==second[3]
    assert {r['method'] for r in first[0]}=={'I0','I2'}
    baseline = lambda rows: [r for r in rows if r['method']=='I0']
    pd.testing.assert_frame_equal(pd.DataFrame(baseline(first[0])),pd.DataFrame(baseline(second[0])))
    assert any(row['event']=='nmf_start' for row in first[1])


def test_factorial_diagnostic_keeps_failed_targets_and_pairs_masks(mixed, protocol):
    from types import SimpleNamespace
    from src._internal.studies.graph.stage02.s02_pre_full_diagnostics import transductive_panel

    settings = {**protocol.settings, 'mask_repeats':1, 'mcar_rates':[.2], 'other_rates':[.2]}
    attempts, inputs = [], []
    tables = {'diagnostics':[], 'benchmark':[]}
    def fit(bundle, method, draw, seed, rep, selected):
        inputs.append((method,bundle.values.copy()))
        if method=='I5':
            raise NotEstimable('RSCRIPT_UNAVAILABLE')
        return TypedImputer('I0',settings,seed).fit(bundle).transform(bundle)
    study = SimpleNamespace(settings=settings, seed=33, tables=tables, panels={'R4':list(mixed.values)},
        completed={'R4':mixed}, bundle_for=lambda completed,rep,panel: completed[rep],
        feature_id=lambda bundle:'fixture', selected=lambda bundle,panel:panel, fit=fit,
        record=lambda **row: attempts.append(row))
    transductive_panel(study,'R4','NATIVE')
    assert inputs[0][0]=='I5'
    for (m0,x0),(m5,x5) in zip(inputs[1::2],inputs[2::2]):
        assert (m0,m5)==('I0','I5')
        pd.testing.assert_frame_equal(x0,x5)
        assert (mixed.observed & x5.isna()).any().any()
    frame = pd.DataFrame(tables['benchmark'])
    assert set(frame.design)=={'TRANSDUCTIVE'}
    grouped = frame.groupby(['scenario','mask_sha256','method']).n_evaluable.sum().unstack()
    assert grouped.I0.equals(grouped.I5)
    assert frame.loc[frame.method.eq('I5'),'n_imputed'].sum()==0
    assert all(r['status']=='NOT_ESTIMABLE' for r in attempts if r['method']=='I5')


def test_nmf_projection_candidate_preserves_observations_and_requires_rank():
    from src._internal.studies.graph.stage02.s02_nmf import MaskedNMF

    columns = ['a','b','c','d']
    raw = pd.DataFrame([[-.5,.8,.3,np.nan],[-.5,.8,np.nan,np.nan],
                        [.4,.8,.3,np.nan],[np.nan,np.nan,np.nan,np.nan]], columns=columns)
    settings = {'nmf_iterations':300, 'low_rank_tolerance':1e-4, 'nmf_penalty':.1}
    def model(policy):
        fitted = MaskedNMF(2, {**settings,'nmf_projection_policy':policy}, 4)
        fitted.minimums = pd.Series(0., index=columns)
        fitted.span = pd.Series(1., index=columns)
        fitted.weights = np.ones(4)
        fitted.H = np.array([[1.,1.,0.,.7],[0.,0.,1.,.5]])
        return fitted
    reference = model('ROW_ABSTAIN')
    alternative = model('EXCLUDE_INCOMPATIBLE')
    old = reference.transform(raw)
    new = alternative.transform(raw)
    pd.testing.assert_frame_equal(new.where(raw.notna()),raw)
    assert pd.isna(old.at[0,'d']) and np.isfinite(new.at[0,'d'])
    assert pd.isna(new.at[1,'d']) and pd.isna(new.at[3,'d'])
    pd.testing.assert_series_equal(old.loc[2],new.loc[2])
    assert alternative.diagnostics['n_recovered_below_minimum']==1
    # Rank-deficient remaining coordinates also cause abstention.
    altered = alternative.H.copy()
    alternative.H[:,2] = alternative.H[:,1]
    assert pd.isna(alternative.transform(raw).at[0,'d'])
    alternative.H = altered
    assert alternative.options['maxiter']==300
    assert alternative.state()['projection_policy']=='EXCLUDE_INCOMPATIBLE'


def test_native_factorial_support_and_safe_error():
    from src._internal.studies.graph.stage02.s02_native_completion import active_columns, runner_error

    with pytest.raises(NotEstimable, match='INACTIVE_NATIVE_FACTORIAL_COLUMN:inactive'):
        active_columns(pd.DataFrame({'active':[0.,1.,np.nan],'inactive':[1.,1.,np.nan]}))
    assert runner_error('GRAPH02_R_STAGE:TUNE\nError: The algorithm fails to converge') == (
        'NATIVE_FACTORIAL_RUNNER_FAILED:TUNE:NONCONVERGENCE')
    assert runner_error('GRAPH02_R_STAGE:IMPUTE\nError: sensitive payload') == (
        'NATIVE_FACTORIAL_RUNNER_FAILED:IMPUTE:UNCLASSIFIED_R_ERROR')


@pytest.mark.parametrize('policy',['NOMINAL_ONLY','NOMINAL_BINARY'])
def test_native_famd_shared_factor_codes_are_not_abb(mixed, protocol, policy):
    import shutil
    import subprocess

    rscript = shutil.which('Rscript')
    if rscript is None:
        pytest.skip('Rscript unavailable')
    check = subprocess.run([rscript,'--vanilla','-e',
        'quit(status=if(requireNamespace("missMDA", quietly=TRUE)) 0 else 2)'],
        capture_output=True, timeout=30)
    if check.returncode:
        pytest.skip('missMDA unavailable')
    raw = mixed.values.copy()
    raw['categorical2'] = pd.Series(np.where(np.arange(len(raw))%2==0,'a','b'),
                                    index=raw.index,dtype='string')
    raw.loc[['p4','p9'],'categorical2'] = pd.NA
    meta = pd.concat([mixed.metadata, mixed.metadata.loc[['categorical']].rename(
        index={'categorical':'categorical2'})])
    bundle = make_bundle(raw,meta)
    settings = {**protocol.settings, 'famd_categorical_policy':policy}
    result = native_completion(bundle,'R4',[],{},{},{},settings,17)
    pd.testing.assert_frame_equal(result.values.where(bundle.observed),raw)
    for feature in ['categorical','categorical2'] + (['binary'] if policy=='NOMINAL_BINARY' else []):
        hidden = ~bundle.observed[feature]
        assert result.imputed_mask.loc[hidden,feature].all()
        assert result.provenance.loc[hidden,feature].eq('FACTORIAL_IMPUTED').all()
        assert result.values.loc[hidden,feature].isin(raw[feature].dropna()).all()


@pytest.mark.parametrize('rep',['R0','R1','R4'])
def test_inactive_factorial_source_keeps_original_denominator(monkeypatch,mixed,protocol,rep):
    """Mock only the R boundary, not the Python completion/provenance contract."""
    from types import SimpleNamespace
    from src._internal.studies.graph.stage02 import s02_native_completion as native

    raw = mixed.values.copy()
    raw['binary'] = raw.binary.where(raw.binary.isna(),0.)
    meta = mixed.metadata.copy()
    meta['encoded'] = [(c,) if c!='categorical' else ('cat_a','cat_b') for c in raw]
    meta['encoding'] = [('a','b') if c=='categorical' else () for c in raw]
    bundle = make_bundle(raw,meta)
    selected = [name for names in meta.encoded for name in names]
    calls = []
    monkeypatch.setattr(native.shutil,'which',lambda _: '/fake/Rscript')
    def run(args,**kwargs):
        if '-e' in args:
            return SimpleNamespace(returncode=0)
        visible = pd.read_csv(args[3])
        calls.append(visible.copy())
        assert 'binary' not in visible
        for col in visible:
            visible[col] = visible[col].fillna(visible[col].mode().iloc[0])
        visible.to_csv(args[4],index=False)
        return SimpleNamespace(returncode=0,stdout='1 1.23 2 0',stderr='')
    monkeypatch.setattr(native.subprocess,'run',run)
    def scaler(encoded,*args,**kwargs):
        order = list(reversed(encoded.columns))
        return (encoded-encoded.median()).fillna(0)[order].to_numpy(),order,None
    monkeypatch.setattr(native.legacy,'prepare_matrix',scaler)
    result = native.native_completion(bundle,rep,selected,{}, {}, {},protocol.settings,1)
    assert len(calls)==1
    pd.testing.assert_frame_equal(result.values.where(bundle.observed),raw)
    assert pd.isna(result.values.at['p19','binary'])
    assert result.provenance.at['p19','binary']=='UNRESOLVED'
    assert not result.imputed_mask.at['p19','binary']
    assert result.imputed_mask.at['p1','x']
    assert any(row.get('event')=='native_inactive_source' and row['feature']=='binary'
               and row['n_unresolved']==1 for row in result.diagnostics)


def test_paired_primary_budgets_and_fusion_grid(protocol):
    from src._internal.studies.graph.stage02.s02_reconstruction_run import fusion_weights
    from src._internal.studies.graph.stage02.s02_resampling import comparison_budget,draw_indices
    settings = {**protocol.settings,'subsamples':200,'bootstrap_replicates':100,
                'secondary_subsampling_replicates':60,'secondary_bootstrap_replicates':20,
                'final_representation_ids':['R0','R1','R2','R3','R4']}
    grid = [0.,.05,.1,.2,.3,.5,1.]
    assert all(fusion_weights('I0',mask,settings)==grid for mask in ('B1','B2','B3'))
    assert fusion_weights('I5','B2',settings)==[0.,.1,.2,.5,1.]
    for kind,method,panel in [('values','I0','NATIVE'),('values','I0','COMMON'),
                              ('values','I5','NATIVE'),('fusion','I0','NATIVE'),
                              ('mask_only','MASK','NATIVE')]:
        row=dict(kind=kind,method=method,panel=panel,representation='R0')
        assert comparison_budget(row,settings)==(200,100,'PRIMARY_PAIRED')
    assert comparison_budget(dict(kind='fusion',method='I1',panel='NATIVE',representation='R0'),settings)==(
        60,20,'SECONDARY_EXPLORATORY')
    for mode in ('classic_bootstrap','repeated_subsampling'):
        a=draw_indices(159,.8,123,mode)
        b=draw_indices(159,.8,123,mode)
        np.testing.assert_array_equal(a,b)
        if mode=='classic_bootstrap':
            assert len(a)==159 and len(np.unique(a))<len(a)


def test_node_size_strata_boundaries():
    from src._internal.studies.graph.stage02.s02_topology import node_size_stratum
    assert [node_size_stratum(n) for n in (1,10,11,20,21,40,41)]==[
        'le10','le10','11_20','11_20','21_40','21_40','gt40']


def test_grouped_refits_match_individual_candidates(protocol):
    """Compare candidate generation and the existing recovery denominators."""
    import networkx as nx
    from src._internal.studies.graph.stage02.s02_representations import Space
    from src._internal.studies.graph.stage02.s02_resampling import grouped_candidates,resample
    from src._internal.studies.graph.stage02.s02_parallel import resolve_workers
    ids = np.array([f'p{i}' for i in range(12)])
    settings = {**protocol.settings,'patient_fraction':.8,'minimum_match_patients':2,
        'minimum_evaluable_replicates':2,'minimum_success_fraction':.5,
        'match_jaccard':.5,'stable_threshold':.8,'workers':1}
    reference = [set(range(7)),set(range(5,12))]
    def scene():
        return dict(ids=ids,nodes={'a':set(ids[:7]),'b':set(ids[5:])},
                    edges={('a','b')},results={})
    def space(draw,offset=0):
        x = draw.astype(float)+offset
        lens = np.column_stack([x,x*x])
        distance = np.abs(x[:,None]-x[None,:])
        return Space(pd.DataFrame({'x':x}),lens,lens,distance,pd.DataFrame(),'test',['x'])
    def mapped(space):
        x = space.raw.x.to_numpy()
        a,b = set(np.flatnonzero(x<=6)),set(np.flatnonzero(x>=5))
        hard = np.where(x<=6,0.,1.)
        nerve = nx.Graph()
        nerve.add_nodes_from(['a','b'])
        if a&b:
            nerve.add_edge('a','b')
        return dict(community_sets=[a,b],supported=np.array([True,True]),hard=hard,
                    ties=np.zeros(len(x),bool),nodes={'a':a,'b':b},nerve=nerve)
    for mode in ('classic_bootstrap','repeated_subsampling'):
        plans = [dict(row={'experiment_id':name,'offset':offset},ids=ids,requested=count)
                 for name,offset,count in [('first',0,5),('second',1,3)]]
        calls = []
        def fit_for_draw(draw):
            calls.append(draw.copy())
            return lambda row:space(draw,row['offset'])
        serial = grouped_candidates(plans,len(ids),fit_for_draw,mapped,settings,
                                    seed=123,method=mode,workers=1)
        assert len(calls)==5
        if resolve_workers(2)>=2:
            parallel = grouped_candidates(plans,len(ids),fit_for_draw,mapped,settings,
                                          seed=123,method=mode,workers=2)
            for key,rows in serial.items():
                for a,b in zip(rows,parallel[key]):
                    assert a[:2]==b[:2] and a[3:]==b[3:]
                    np.testing.assert_array_equal(a[2],b[2])
        for plan in plans:
            row = plan['row']; name=row['experiment_id']
            one,grouped = scene(),scene()
            kwargs=dict(seed=123,identifier=name,method=mode,replicates=plan['requested'])
            expected=resample(reference,len(ids),lambda draw:space(draw,row['offset']),
                              mapped,settings,topology=one,**kwargs)
            actual=resample(reference,len(ids),None,None,settings,topology=grouped,
                            computed=serial[name],**kwargs)
            for key in ('pair_denom','pair_same'):
                np.testing.assert_array_equal(expected[key],actual[key])
            for key in ('stability','attempts','alignments','assignments'):
                pd.testing.assert_frame_equal(pd.DataFrame(expected[key]),pd.DataFrame(actual[key]))
            for key in ('nodes','edges'):
                a,b=one['results'][mode][key],grouped['results'][mode][key]
                pd.testing.assert_frame_equal(pd.DataFrame.from_dict(a,orient='index'),
                                              pd.DataFrame.from_dict(b,orient='index'))


def test_draw_local_preparation_and_exact_bundle_reuse(mixed):
    from src._internal.studies.graph.stage02.s02_reconstruction_run import ReconstructionStudy
    from src._internal.studies.graph.stage02.s02_representations import Space
    from src._internal.studies.graph.stage02.s02_observation_geometry import ObservationProfile
    worker = object.__new__(ReconstructionStudy)
    worker.ids,worker.seed = mixed.values.index,42
    calls = {'prepare':0,'fit':0,'mask':0}
    # Same feature names and count, but a different observed value.
    raw = mixed.values.copy()
    raw.iloc[0,0] += 1.
    different = replace(mixed,values=raw)
    def prepare(ids):
        calls['prepare']+=1
        return {'R0':['x','y']},{'R0':mixed},{'R0':mixed,'COMMON':mixed}
    worker.prepare = prepare
    worker.selected = lambda bundle,panel:panel
    worker.fit = lambda *args,**kwargs: calls.__setitem__('fit',calls['fit']+1)
    def native(rep,bundle,result,selected):
        x=np.arange(len(bundle.values),dtype=float)
        lens=np.column_stack([x,x*x])
        d=np.abs(x[:,None]-x[None,:])
        return Space(bundle.values,lens,lens,d,pd.DataFrame(),'test',selected)
    worker.native_space=native
    def profile(bundle,mask,ids):
        calls['mask']+=1
        observed=pd.DataFrame({'a':np.tile([0.,1.],len(ids)//2)},index=bundle.values.index)
        return ObservationProfile(observed,observed.notna().astype(int),'test')
    worker._profile=profile
    row=dict(representation='R0',method='I0',kind='values',panel='NATIVE')
    fit=worker.refit_for_draw(np.arange(len(worker.ids)))
    fit(row);fit({**row,'panel':'COMMON'})
    fit({**row,'kind':'fusion','mask':'B1','weight':.1})
    fit({**row,'kind':'fusion','mask':'B1','weight':.5})
    assert calls=={'prepare':1,'fit':1,'mask':1}
    fit({**row,'method':'I1'})
    assert calls['fit']==2
    worker.prepare=lambda ids:({'R0':['x','y']},{'R0':mixed},{'R0':mixed,'COMMON':different})
    fit=worker.refit_for_draw(np.arange(len(worker.ids)))
    fit(row);fit({**row,'panel':'COMMON'})
    assert calls['fit']==4


def test_parallel_benchmark_pooled_and_prepared_once(mixed,protocol):
    from src._internal.studies.graph.stage02.s02_parallel import resolve_workers
    from src._internal.studies.graph.stage02.s02_reconstruction_evaluation import benchmark
    if resolve_workers(2)<2:
        pytest.skip('Two allocated CPU cores required')
    settings={**protocol.settings,'outer_folds':2,'draws':2,'mcar_rates':[.2],
              'other_rates':[],'mask_repeats':2}
    calls=[]
    def panels(train,test):
        calls.append((tuple(train),tuple(test)))
        return mixed.slice(train),mixed.slice(test)
    with threadpool_limits(limits=1):
        serial=benchmark(mixed,settings,101,fold_panels=panels,workers=1,methods=('I0','I4','I6'))
        parallel=benchmark(mixed,settings,101,fold_panels=panels,workers=2,methods=('I0','I4','I6'))
    assert len(calls)==4
    assert calls[:2]==calls[2:]
    assert any(row.get('draw')=='pooled' for row in serial[0])
    for a,b in zip(serial,parallel):
        left,right=pd.DataFrame(a),pd.DataFrame(b)
        pd.testing.assert_frame_equal(left.drop(columns='seconds',errors='ignore'),
                                     right.drop(columns='seconds',errors='ignore'),
                                     check_exact=False,rtol=1e-9,atol=1e-10)


def test_bounded_ordered_map_equivalence():
    from src._internal.studies.graph.stage02.s02_parallel import ordered_map,resolve_workers
    if resolve_workers(2)<2:
        pytest.skip('Two allocated CPU cores required')
    assert list(ordered_map(lambda x:x*x,range(11),2,bounded=True))==[x*x for x in range(11)]


def test_parallel_smoke_equivalence(smoke_release,tmp_path):
    """Integration check on synthetic inputs only; never write clinical outputs."""
    from src._internal.studies.graph.stage02.s02_parallel import resolve_workers
    if resolve_workers(2)<2:
        pytest.skip('Two allocated CPU cores required')
    serial,entrypoint,_=smoke_release
    parallel=entrypoint(['--profile','smoke','--synthetic','--workers','2',
                         '--output-dir',str(tmp_path/'parallel'),'--resume'])['manifest']
    assert json.loads((serial.parent/'02_release_manifest.json').read_text())['source_input_sha256']==(
        json.loads((parallel.parent/'02_release_manifest.json').read_text())['source_input_sha256'])
    for artifact in ('02_imputation_benchmark.csv','02_imputation_diagnostics.csv',
                     '02_experiment_manifest.csv','02_method_comparison.csv',
                     '02_node_stability.csv','02_edge_stability.csv',
                     '02_mask_sensitivity.csv','02_negative_controls.csv'):
        a,b=(pd.read_csv(p.parent/artifact,low_memory=False) for p in (serial,parallel))
        # Timings, process/warning telemetry and manifest identity are not
        # scientific quantities. All scenario IDs and denominators must agree.
        excluded=['seconds','warnings']
        a,b=a.drop(columns=excluded,errors='ignore'),b.drop(columns=excluded,errors='ignore')
        pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1e-8,atol=1e-9,
                                     obj=artifact)


def test_clinical_parallel_equivalence(monkeypatch,tmp_path):
    """Opt-in local test; read the approved canonical input, publish nothing."""
    import os
    if os.environ.get('GRAPH02_CLINICAL_EQUIVALENCE')!='1':
        pytest.skip('Explicit local clinical equivalence opt-in required')
    from src._internal.studies.graph.stage02 import s02_pipeline
    from src._internal.studies.graph.stage02.s02_reconstruction_run import ReconstructionStudy,load_protocol
    from src._internal.studies.graph.stage02.s02_reconstruction_data import child_seed
    from src._internal.studies.graph.stage02.s02_resampling import grouped_candidates,compute_candidate
    from src._internal.studies.graph.stage02.s02_mapper_engine import analyze
    from src._internal.studies.graph.stage02.s02_parallel import resolve_workers
    if resolve_workers(2)<2:
        pytest.skip('Two allocated CPU cores required')
    cfg=_pipeline.load_pipeline()
    protocol=load_protocol(profile='screen',stage='representations')
    protocol.workers=2
    cfg['_reconstruction']=protocol
    # Reuse the real production input preparation, but intercept the study
    # before publishing anything. Do not copy clinical records to pytest tmp.
    monkeypatch.setattr(s02_pipeline,'save_table',lambda *args,**kwargs:None)
    monkeypatch.setattr(s02_pipeline,'write_json',lambda *args,**kwargs:None)
    checked=[]
    def check(study,*args,**kwargs):
        worker=study.refit_worker()
        ids=np.asarray(study.ids,dtype=str)
        settings=study.settings
        config=study.config
        specs=[('values','R0','I0','NATIVE',None,None),
               ('values','R0','I0','COMMON',None,None),
               ('values','R0','I4','NATIVE',None,None),
               ('fusion','R0','I0','NATIVE','B1',.1),
               ('fusion','R0','I0','NATIVE','B2',.5),
               ('mask_only','R0','MASK','NATIVE','B3',1.)]
        plans=[]
        for i,(kind,rep,method,panel,mask,weight) in enumerate(specs):
            row=dict(experiment_id=f'clinical_check_{i}',kind=kind,representation=rep,
                     method=method,panel=panel,mask=mask,weight=weight)
            plans.append(dict(row=row,ids=ids,requested=3))
        with threadpool_limits(limits=1):
            for mode in ('classic_bootstrap','repeated_subsampling'):
                def mapper(space):
                    return analyze(space,config)
                grouped=grouped_candidates(plans,len(ids),worker.refit_for_draw,mapper,settings,
                                           seed=study.seed,method=mode,workers=2)
                for plan in plans:
                    row=plan['row']
                    for candidate in grouped[row['experiment_id']]:
                        r,replicate_seed,draw,_,_=candidate
                        expected=compute_candidate(r,replicate_seed,draw,
                            lambda positions:worker._refit(positions,row,child_seed(study.seed,tuple(positions.tolist()))),
                            mapper,identifier=row['experiment_id'],method=mode,ids=ids)
                        assert candidate[:2]==expected[:2] and candidate[3:]==expected[3:]
                        np.testing.assert_array_equal(candidate[2],expected[2])
                assert all(len(grouped[p['row']['experiment_id']])==3 for p in plans)
            # A small clinical benchmark checks the real training catalogue,
            # shared hidden masks, paired I0 comparisons and pooled draws.
            reduced={**settings,'outer_folds':2,'draws':2,'mcar_rates':[.2],
                     'other_rates':[],'mask_repeats':1}
            snapshots=[]
            for workers in (1,2):
                study.protocol.workers=workers
                study.tables={name:[] for name in study.tables}
                study.benchmark(settings=reduced,methods=('I0','I4'))
                snapshots.append({key:pd.DataFrame(study.tables[key]).drop(columns='seconds',errors='ignore')
                                  for key in ('benchmark','diagnostics','attempts','hidden','dependence')})
            for key in snapshots[0]:
                pd.testing.assert_frame_equal(snapshots[0][key],snapshots[1][key],
                                             check_exact=False,rtol=1e-8,atol=1e-9)
        checked.append(True)
    monkeypatch.setattr(ReconstructionStudy,'run',check)
    assert s02_pipeline._execute(cfg,tmp_path,False,tmp_path,Path('.'),{})=='PARTIAL_OR_EXPLORATORY'
    assert checked==[True]
