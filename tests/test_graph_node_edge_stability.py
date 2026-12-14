"""Synthetic patient-level acceptance tests for the Mapper node release."""
import json
import numpy as np
import pandas as pd
import pytest
from src._internal.studies.graph.stage02.s02_nmf import MaskedNMF, objective
from src._internal.studies.graph.stage02.s02_node_matching import METHODS, Recovery, match_nodes
from src._internal.studies.graph.stage02.s02_contracts import NODE_FILES, validate_node_inventory
from src._internal.studies.graph.stage02.s02_missingness_registry import NotEstimable
from src._internal.studies.graph.stage02.s02_node_report import payload
from src._internal.studies.graph.stage03.s03_release_reader import validate_topology
from src._internal.studies.graph.stage03.s03_topology import characterize, edge_groups, profile_engine
from src.studies.graph._pipeline import digest

SETTINGS = dict(minimum_match_patients=3,match_jaccard=.5,minimum_evaluable_replicates=2,
                minimum_success_fraction=.95,stable_threshold=.8)
NODES = {'A':set('1234'),'B':set('345'),'C':set('678')}
EDGES = {('A','B')}


def test_masked_loss_and_inductive_projection():
    raw = pd.DataFrame([[-2,0,4],[1,np.nan,2],[3,1,0],[4,2,1],[5,4,2]],columns=list('xyz'))
    mask = raw.notna().to_numpy()
    params = np.arange(8)/10
    left = objective(params,raw.fillna(-1e80).to_numpy(),mask,np.ones(3),1,.1)
    right = objective(params,raw.fillna(1e90).to_numpy(),mask,np.ones(3),1,.1)
    for a,b in zip(left,right):
        np.testing.assert_array_equal(a,b)
    cfg = dict(max_iterations=200,convergence_tolerance=1e-7,nmf_starts=3)
    model = MaskedNMF(1,cfg,42).fit(raw,[1,1,2])
    repeat = MaskedNMF(1,cfg,42).fit(raw,[1,1,2])
    before = model.state()
    assert before==repeat.state() and (model.H>=0).all() and (model.W>=0).all()
    new = pd.DataFrame([[-3,3,np.nan],[np.nan]*3, [0,2,np.nan]],columns=raw.columns)
    result = model.transform(new)
    assert result.z.isna().tolist()==[True,True,False]
    assert model.diagnostics['n_below_training_minimum']==1 and before==model.state()
    pd.testing.assert_frame_equal(result.where(new.notna()),new)
    with pytest.raises(NotEstimable,match='NONCONVERGENCE'):
        MaskedNMF(1,{**cfg,'max_iterations':1},42).fit(raw,[1,1,1])


def test_matching_is_not_forced_one_to_one():
    candidates = {'x':set('1234'),'y':set('1234'),'z':set('567')}
    matches,_ = match_nodes(NODES,candidates,set('123457'),SETTINGS)
    assert matches['A']['ambiguous'] and matches['A']['split'] and matches['A']['candidate']=='x'
    assert matches['A']['jaccard']==1 and 'C' not in matches
    assert matches['B']['jaccard']==.4 and not matches['B']['recovered']


@pytest.mark.parametrize('mode',METHODS)
def test_recovery_denominators_and_distinct_pairs(mode):
    recovery = Recovery(NODES,EDGES,SETTINGS)
    def observe(rep,nodes,edges=EDGES,ids='12345678'):
        recovery.observe(dict(seed=rep,replicate_id=rep,sample_sha256=mode),set(ids),nodes,edges)
    observe(0,NODES,ids='1122334455678')
    observe(1,{'A':set('123'),'B':set('45')},set())
    observe(2,{'X':set('12345')},set())
    observe(3,{'A':set('1234'),'B':set('345')},ids='12345')
    observe(4,{},set())
    result = recovery.finish(6,5,False)
    edge = result['edges']['A','B']
    assert edge['n_evaluable']==5 and edge['n_recovered']==2 and edge['n_failed']==1
    assert edge['n_merged']==1 and edge['n_edge_absent']==1 and edge['n_lost_endpoint']==1
    assert edge['connectivity']==pytest.approx(2/3) and edge['recovery']==.4
    assert edge['status']=='QC_FAILED' and result['nodes']['C']['n_evaluable']==4
    assert result['nodes']['C']['jaccard_mean']==.25
    assert result['patients']['3']['sampled']==5 and result['support']['A','B','3']['recovered']==2


def test_absent_and_replaced_original_support():
    recovery = Recovery({'A':set('1234'),'B':set('4567')},EDGES,SETTINGS)
    for r,ids in enumerate(['1235678','12345678']):
        recovery.observe(dict(seed=r,replicate_id=r,sample_sha256='hash'),set(ids),
                         {'A':set('1238'),'B':set('5678')},EDGES)
    result = recovery.finish(2,2,False)['edges']['A','B']
    assert result['n_support_unsampled']==1 and result['n_support_evaluable']==1
    assert result['n_support_replaced']==1 and result['support_jaccard_mean']==0
    assert result['recovery']==1 and result['retention_mean']==0


def fixture():
    episode = lambda p:'visit_'+p
    base = pd.DataFrame(dict(patient_id=list('123456789'),clinical_episode_id=[episode(i) for i in '123456789'],
                             marker=[1.,2.,np.nan,4.,5.,6.,7.,8.,9.]))
    patients = []
    for p in '1234567890':
        patients.append(dict(scenario_id='R0',patient_id=p,clinical_episode_id=episode(p) if p!='0' else None,
            n_nodes=sum(p in group for group in NODES.values()),n_edges=int(p in '34'),n_imputed=int(p=='3'),
            eps=1,lens_1=1,lens_2=1,local_dbscan_neighbors=2,coverage_reason='covered',distance_to_covered=1.,
            member_stable=False,member_unstable=True,member_isolated=p in '678',
            category='not_eligible' if p=='0' else 'uncovered' if p=='9' else 'isolated_only' if p in '678' else 'connected'))
    common = dict(scenario_id='R0',edge_id='A|B',node_a='A',node_b='B')
    tables = dict(patients=pd.DataFrame(patients),membership=pd.DataFrame([
        dict(scenario_id='R0',patient_id=p,clinical_episode_id=episode(p),node_id=k,retained=True)
        for k,group in NODES.items() for p in group]),
        comparison=pd.DataFrame([dict(scenario_id='R0',n_nodes=3,n_edges=1,analysis_role='historical',draw=0,
            representation='R0',panel='HISTORICAL',imputation='I0',source_columns='["marker"]')]),
        nodes=pd.DataFrame([dict(scenario_id='R0',method=m,node_id=k,n_patients=len(group),degree=int(k!='C'),
            status='unstable',n_recovered=0,n_evaluable=2,n_requested=2) for k,group in NODES.items() for m in METHODS]),
        edges=pd.DataFrame([dict(**common,method=m,n_shared=2,jaccard=.4,n_recovered=0,n_evaluable=2,
            n_requested=2,status='unstable') for m in METHODS]),
        support=pd.DataFrame([dict(**common,patient_id=p,clinical_episode_id=episode(p),
            lower_a='[]',upper_a='[]',lower_b='[]',upper_b='[]',dbscan_a='core',dbscan_b='border',
            neighbors_including_self_a=4,neighbors_including_self_b=3,nearest_other_member_a=.2,
            nearest_other_member_b=.1) for p in '34']))
    return dict(topology=tables,baseline_raw=base,baseline_selection=pd.DataFrame(patients),
        clinical_registry=pd.DataFrame([dict(feature='marker',source_column='marker',kind='continuous')]),
        feature_sets=pd.DataFrame([dict(feature='marker',source_column='marker')]))


def test_no_reference_still_profiles_observed_members_and_window(tmp_path):
    frames = fixture()
    selected = {'follow':pd.DataFrame({'patient_id':['3','4'],'value':[50.,60.]})}
    descriptor = dict(reference_status='NO_STABLE_REFERENCE',scenario_ids=['R0'])
    validate_topology(frames['topology'],descriptor,frames['baseline_raw'],frames['baseline_selection'])
    previews,_ = characterize(tmp_path,frames,selected,{},descriptor,.5,2)
    edges = pd.read_csv(tmp_path/'03_edge_clinical_profiles.csv')
    assert set(edges.group)=={'A_only','shared','B_only'}
    shared = edges[edges.group=='shared'].set_index('role')
    assert shared.loc['N1','n_observed']==1 and shared.loc['N1','estimate']==4
    assert shared.loc['N2','estimate']==55 and shared.loc['N2','view']=='day0_to_6_calendar_months'
    assert len(pd.read_parquet(tmp_path/'03_patient_edge_support_summary.parquet'))==10
    data = payload(frames['topology'],previews,frames['baseline_raw'])
    assert 'visit_' not in json.dumps(data)
    assert set(data['scenes']['R0']['edges']['A|B']['p'])=={'P0004','P0005'}
    empty = edge_groups(set('12'),set('123'))['A_only']
    assert profile_engine(frames,selected,{})[0](frozenset(empty))[0][-1]=='EMPTY_GROUP'


@pytest.mark.parametrize('corruption',['outside','duplicate','intersection','missing_mode'])
def test_reject_inconsistent_edge(corruption):
    frames = fixture()
    t = frames['topology']
    if corruption=='outside':
        t['support'].loc[0,'patient_id']='external'
    if corruption=='duplicate':
        t['support']=pd.concat([t['support']]*2)
    if corruption=='intersection':
        t['support'].loc[0,['patient_id','clinical_episode_id']]=['1','visit_1']
    if corruption=='missing_mode':
        t['edges']=t['edges'].head(1)
    with pytest.raises(ValueError):
        validate_topology(t,dict(scenario_ids=['R0']),frames['baseline_raw'],frames['baseline_selection'])


def test_node_inventory_fails_closed(tmp_path):
    hashes = {}
    for name in NODE_FILES.values():
        (tmp_path/name).write_text('fixture')
        hashes[name] = digest(tmp_path/name)
    descriptor = dict(schema_version='graph02.mapper.nodes.v1',object_type='node',scenario_ids=['R0'],
        projection_authorized=False,reference_status='PENDING_REVIEW',approved_reference=None,sha256_by_artifact=hashes)
    validate_node_inventory(tmp_path,descriptor)
    for change in (dict(projection_authorized=True),dict(approved_reference='R0'),
                   dict(sha256_by_artifact={**hashes,'../outside.csv':'x'})):
        with pytest.raises(ValueError):
            validate_node_inventory(tmp_path,{**descriptor,**change})
    (tmp_path/NODE_FILES['membership']).write_text('modified')
    with pytest.raises(ValueError,match='SHA_MISMATCH'):
        validate_node_inventory(tmp_path,descriptor)


def test_strict_episode_scores_reject_future_measurements_and_illegal_values():
    from src._internal.studies.graph.stage03.s03_topology import clinical_snapshot
    baseline = fixture()['baseline_raw'].assign(clinical_anchor_date='2020-01-01')
    master = baseline.assign(esspri__total=[1,20,4,4,5,6,7,8,9],pop__status='Pop1',
                             esspri__total__measurement_date=['2020-01-02']+['2020-01-01']*8)
    later = master.assign(clinical_episode_id='later',esspri__total=0.)
    result = clinical_snapshot(pd.concat([master,later]),baseline,{'pop_column':'pop__status'})
    assert 'pop__status' not in result
    assert result.esspri__total.iloc[:2].isna().all()
    assert result.esspri__total.iloc[2]==4


def test_multiple_overlapping_nodes_count_patient_once_per_draw():
    nodes = {**NODES,'D':set('136')}
    edges = {('A','B'),('A','D'),('B','D'),('C','D')}
    rec = Recovery(nodes,edges,SETTINGS)
    rec.observe(dict(replicate_id=0,seed=42,sample_sha256='draw'),set('12345678'),nodes,edges)
    assert rec.patient['3']['covered']==rec.patient['3']['recovered']==rec.patient['3']['co_member']==1
    assert sum(key[-1]=='3' for key in rec.support)==3
    assert rec.finish(1,1,False)['nodes']['D']['status']=='insufficient_support'


def test_edge_assignment_does_not_optimize_nerve():
    recovery = Recovery(NODES,EDGES,SETTINGS)
    candidates = {'u':set('1234'),'v':set('345'),'w':set('3456')}
    recovery.observe(dict(replicate_id=0,seed=42,sample_sha256='draw'),set('12345678'),
                     candidates,{('u','w')})
    row = recovery.edge['A','B'][0]
    assert row['candidate_b']=='v' and row['reason']=='edge_absent'


def test_node_release_empty_graph_still_accounts_for_every_patient(tmp_path):
    frames = fixture()
    t = frames['topology']
    for name in ('nodes','edges','membership','support'):
        t[name] = t[name].iloc[:0]
    t['patients'].loc[t['patients'].category!='not_eligible','category']='uncovered'
    for name in ('patients','comparison'):
        t[name][['n_nodes','n_edges']]=0
    t['patients'][['member_unstable','member_isolated']]=False
    descriptor = dict(reference_status='NO_STABLE_REFERENCE',scenario_ids=['R0'])
    validate_topology(t,descriptor,frames['baseline_raw'],frames['baseline_selection'])
    characterize(tmp_path,frames,{}, {},descriptor,.5,5)
    groups = pd.read_csv(tmp_path/'03_patient_topology_profiles.csv').set_index('group')
    assert groups.at['uncovered','n_patients']==9
    assert groups.at['not_eligible','reason']=='NO_SELECTED_BASELINE'
    assert pd.read_csv(tmp_path/'03_graph_topology_status.csv').iloc[0].edges=='NOT_ESTIMABLE'


def test_mapper_report_uses_local_assets_and_private_aliases(tmp_path):
    from src._internal.studies.graph.stage02.s02_node_report import report
    frames = fixture()['topology']
    frames['comparison']['n_features'] = 1
    summary = report('02', {'stage':tmp_path}, frames, {'reference_status':'NO_STABLE_REFERENCE'})
    target = tmp_path / summary['report']
    html = target.read_text()
    assert 'visit_' not in html and '<script src=' not in html
    assert "connect-src 'none'" in html and 'P0004' in html
    assert target.stat().st_mode & 0o077 == 0
    assert summary['n_edges'] == 1 and summary['n_nodes'] == 3
    for ext in ('png', 'pdf'):
        assert (tmp_path / ('02_graph_mapper_atlas.' + ext)).stat().st_size > 0

@pytest.mark.parametrize('method',['repeated_subsampling','classic_bootstrap'])
def test_parallel_node_resampling_matches_serial(method, tmp_path):
    from copy import deepcopy
    import networkx as nx
    from src._internal.studies.graph.stage02.s02_representations import Space
    from src._internal.studies.graph.stage02.s02_resampling import resample
    from src._internal.studies.graph.stage02.s02_parallel import resolve_workers, reset_worker_usage, worker_usage

    if resolve_workers(2) < 2:
        pytest.skip('Two allocated CPU cores required')
    ids = np.asarray([f'fixture_{i}' for i in range(12)])
    settings = dict(patient_fraction=.8, match_jaccard=.5, stable_threshold=.8,
                    minimum_success_fraction=.95, minimum_match_patients=3,
                    minimum_evaluable_replicates=2)
    def fit(draw):
        values = np.asarray(draw, dtype=float)[:,None]
        lens = np.column_stack((values[:,0], values[:,0] % 3))
        distance = np.abs(values-values.T)
        return Space(pd.DataFrame(values),lens,lens,distance,pd.DataFrame(),'fixture',['x'])
    def map_space(space):
        a = set(np.flatnonzero(space.raw.iloc[:,0].to_numpy() < 8).tolist())
        b = set(np.flatnonzero(space.raw.iloc[:,0].to_numpy() >= 4).tolist())
        graph = nx.Graph()
        graph.add_nodes_from(('A','B'))
        if a & b:
            graph.add_edge('A','B')
        return dict(community_sets=[a|b],supported=[True],hard=np.zeros(len(space.raw)),
                    ties=np.zeros(len(space.raw),dtype=bool),nodes={'A':a,'B':b},nerve=graph)
    topology = dict(ids=ids,nodes={'A':set(ids[:8]),'B':set(ids[4:])},
                    edges=[('A','B')],results={})
    first, second = deepcopy(topology),deepcopy(topology)
    def execute(workers, scene):
        return resample([set(range(12))],12,fit,map_space,{**settings,'workers':workers},
            seed=123,identifier='fixture',method=method,replicates=6,
            cache_dir=tmp_path/str(workers),topology=scene)
    reset_worker_usage()
    serial, parallel = execute(1,first),execute(2,second)
    assert worker_usage()[0] > 0
    assert serial.keys()==parallel.keys()
    for key, value in serial.items():
        if isinstance(value,np.ndarray):
            np.testing.assert_array_equal(value,parallel[key])
        elif isinstance(value,list):
            pd.testing.assert_frame_equal(pd.DataFrame(value),pd.DataFrame(parallel[key]))
        else:
            assert value==parallel[key]
    for key,value in first['results'][method].items():
        other = second['results'][method][key]
        if isinstance(value,list):
            pd.testing.assert_frame_equal(pd.DataFrame(value),pd.DataFrame(other))
        else:
            pd.testing.assert_frame_equal(pd.DataFrame.from_dict(value,orient='index'),
                                          pd.DataFrame.from_dict(other,orient='index'))


def test_parallel_worker_limits(monkeypatch):
    from src._internal.studies.graph.stage02 import s02_parallel as module
    monkeypatch.setattr(module.os, 'sched_getaffinity', lambda _: set(range(6)))
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','4')
    assert module.resolve_workers(auto=True)==4
    assert module.resolve_workers(8)==4
    assert module.resolve_workers(2)==2
    monkeypatch.delenv('SLURM_CPUS_PER_TASK')
    assert module.resolve_workers(auto=True)==1
    assert module.resolve_workers(8)==6
    with pytest.raises(ValueError,match='WORKERS_MUST_BE_POSITIVE'):
        module.resolve_workers(0)
