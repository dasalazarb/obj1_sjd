"""Contract and synthetic integration tests for the profile-based Graph02 study."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from src.studies.graph import _pipeline
from src.studies.graph.stage02.s02_contracts import MANIFEST, validate_release
from src.studies.graph.stage02.s02_native_completion import native_completion
from src.studies.graph.stage02.s02_observation_geometry import (
    distance_space, fuse_distance, mask_distance, mask_profile, observed_distance,
)
from src.studies.graph.stage02.s02_reconstruction import TypedImputer
from src.studies.graph.stage02.s02_reconstruction_data import NotEstimable, make_bundle
from src.studies.graph.stage02.s02_reconstruction_evaluation import artificial_mask, co_membership, robust_cores, score_target
from src.studies.graph.stage02.s02_reconstruction_run import OWNED, load_protocol
from src.studies.graph.stage03.s03_release_reader import read_release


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


@pytest.mark.parametrize('method',['I0','I1','I2','I3','I4'])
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
    assert result.imputed_mask.sum().sum()>=4
    assert result.values.loc['p12','categorical'] in {'a','b'}
    assert result.values.loc['p10','ordinal'] in {0.,.5,1.}
    assert result.values.loc['p19','binary'] in {0.,1.}
    if method=='I2':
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


def test_knn_has_no_marginal_fallback(mixed,protocol):
    train = mixed.slice(mixed.values.index[:30])
    row = mixed.slice(['p39'])
    unseen = row.hide(row.observed)
    estimate = TypedImputer('I4',protocol.settings,1).fit(train).transform(unseen)
    assert not estimate.imputed_mask.any().any()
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
    monkeypatch.setattr('src.studies.graph.stage02.s02_native_completion.shutil.which',lambda _:None)
    arguments = ([],{},{},{},protocol.settings,1)
    with pytest.raises(NotEstimable,match='RSCRIPT_UNAVAILABLE'):
        native_completion(mixed,'R0',*arguments)
    with pytest.raises(NotEstimable,match='HIERARCHICAL'):
        native_completion(mixed,'R2',*arguments)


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
    module = 'src.studies.graph.stage02.s02_reconstruction.TypedImputer'
    monkeypatch.setattr(f'{module}.fit',lambda *args,**kwargs: pytest.fail('Graph03 must not refit'))
    graph03,_,frames = read_release(_pipeline.load_pipeline(),path)
    metadata = json.loads((path.parent/'02_release_manifest.json').read_text())
    assert metadata['scientific_status']=='CLINICAL_RUN_NOT_EXECUTED'
    assert graph03['primary_reference_id']=='R0' and graph03['reconstruction_v2']['graph03_defining'] is False
    assert set(frames['baseline_raw'].patient_id) == set(frames['membership'].patient_id)
    assert OWNED<=set(p.name for p in path.parent.iterdir())
    registry = pd.read_csv(path.parent/'02_experiment_manifest.csv')
    native = registry.loc[registry.kind.eq('values') & registry.panel.eq('NATIVE')]
    assert len(native[['representation','method']].drop_duplicates())==30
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
