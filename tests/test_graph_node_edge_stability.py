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
    assert shared.loc['PENDING_REVIEW','estimate']==55 and shared.loc['PENDING_REVIEW','view']=='day0_to_6_calendar_months'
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


def test_graph03_explicit_scenario_policy_and_source_roles():
    from src._internal.studies.graph.stage03.s03_topology_context import scenario_inventory,comparison_plan,clinical_roles
    def scenario(sid,role='values',rep='R0',imp='I0',panel='NATIVE',draw=0,sources=('x',),**params):
        return dict(scenario_id=sid,representation=rep,imputation=imp,panel=panel,draw=draw,
                    analysis_role=role,source_columns=json.dumps(sources),parameters=json.dumps(params))
    inventory=scenario_inventory(pd.DataFrame([
        scenario('native'),scenario('common',panel='COMMON'),
        scenario('r1',rep='R1'),scenario('imputer',imp='I4'),
        scenario('draw1',imp='I4',draw=1),
        scenario('zero',role='fusion',sources=('x','y'),mask='B1',weight=0.),
        scenario('fusion',role='fusion',sources=('x','y'),mask='B2',weight=.5),
        scenario('fusion02',role='fusion',sources=('x','y'),mask='B2',weight=.2),
        scenario('mask',role='mask_only',imp='MASK',sources=('x','y'),mask='B2',weight=1.),
        scenario('N2b/control',role='observation_control',rep='N2b/control',imp='MASK',panel='SENSITIVITY',sources=()),
    ]))
    by_id=inventory.set_index('scenario_id')
    assert by_id.at['zero','experiment_family']=='clinical_values_pcoa'
    assert not by_id.at['draw1','detailed_profile'] and not by_id.at['fusion02','detailed_profile']
    assert by_id.at['fusion','detailed_profile'] and by_id.at['N2b/control','detailed_profile']
    plan=comparison_plan(inventory)
    pairs=set(plan[['scenario_id','reference_scenario','comparison_type']].itertuples(index=False,name=None))
    assert ('native','common','NATIVE_VS_COMMON') in pairs
    assert ('r1','native','REPRESENTATION_VS_R0') in pairs
    assert ('fusion','zero','FUSION_VS_VALUES_PCOA') in pairs
    assert ('fusion','mask','FUSION_VS_MASK') in pairs
    assert ('N2b/control','native','CONTROL_VS_R0_VALUES') in pairs
    assert not plan.scenario_id.isin(['draw1','fusion02']).any()
    sources=['x','y','derived','z','anchor']
    paths={k:{k} for k in sources}
    paths['derived'].add('x')
    cfg={'anchors':[{'source_column':'anchor'}]}
    def roles(sid):
        row=inventory.loc[inventory.scenario_id.eq(sid)].iloc[0].to_dict()
        return clinical_roles(row,inventory,sources,paths,cfg)
    r=roles('fusion')
    assert r['x']['tier']=='N1_DEFINING' and r['x']['observation_linked']
    assert r['derived']['tier']=='N2_RELATED'
    assert r['y']['tier']=='OBSERVATION_LINKED' and not r['y']['value_defining']
    assert r['z']['tier']=='PENDING_REVIEW'
    assert r['anchor']['tier']=='N3_CANDIDATE' and not r['anchor']['inferential_eligible']
    assert roles('mask')['x']['tier']=='OBSERVATION_LINKED'
    assert roles('N2b/control')['anchor']['tier']=='PENDING_REVIEW'


def test_graph03_preserves_split_merge_and_unmatched():
    from src._internal.studies.graph.stage03.s03_topology import membership_matches
    refs={'a':set('1234'),'b':set('789'),'c':set('xy')}
    targets={'u':set('12'),'v':set('34'),'w':set('789'),'z':set('ef')}
    result=membership_matches(refs,targets,.5)
    assert {(a,b,state) for a,b,_,_,_,state in result}=={
        ('a','u','SPLIT'),('a','v','SPLIT'),('b','w','UNIQUE'),
        ('c',None,'UNMATCHED_REFERENCE'),(None,'z','UNMATCHED_TARGET')}
    result=membership_matches({'a':set('12'),'b':set('34')},{'u':set('1234')},.5)
    assert all(row[-1]=='MERGE' for row in result)


def test_graph03_topology_status_and_recurrence():
    from src._internal.studies.graph.stage03.s03_topology_context import object_status,scenario_inventory,recurrence,patient_groups
    f=fixture()['topology']
    nodes=f['nodes'].copy()
    nodes.loc[nodes.node_id.eq('A'),'status']='stable'
    nodes.loc[nodes.node_id.eq('B'),'status']='insufficient_support'
    result=object_status(nodes)
    assert result['R0','A']['stability_class']=='ROBUST'
    assert result['R0','B']['stability_class']=='INCONCLUSIVE'
    assert result['R0','C']['stability_class']=='UNSTABLE'
    edges=f['edges'].assign(status='stable',robust=True,support_evaluable_both=False)
    assert object_status(edges,edge=True)['R0','A|B']['edge_evidence']=='ROBUST_SUPPORT_LIMITED'
    comparison=pd.concat([f['comparison'],f['comparison'].assign(scenario_id='mask',
        analysis_role='mask_only',imputation='MASK',panel='NATIVE',parameters='{"mask":"B1","weight":1}')])
    patients=pd.concat([f['patients'],f['patients'].assign(scenario_id='mask')])
    patients.loc[(patients.scenario_id=='mask')&(patients.patient_id=='9'),'category']='connected'
    patients.loc[(patients.scenario_id=='R0')&(patients.patient_id=='3'),'member_stable']=True
    r=recurrence(patients,scenario_inventory(comparison))
    assert r.loc[r.patient_id.eq('9'),'scenarios_processed'].tolist()==[1,1]
    assert r.loc[r.patient_id.eq('9'),'persistent_uncovered'].tolist()==[True,False]
    groups=patient_groups(r)
    assert '3' in groups['R0']['mixed_stability'] and '3' not in groups['R0']['unstable_only']


def test_graph03_observation_denominators_keep_unknown():
    from src._internal.studies.graph.stage03.s03_topology_observation import observation_engine,OBS_FIELDS
    frames=dict(clinical_registry=pd.DataFrame([dict(source_column='x',clinical_domain='GLANDULAR')]),
        observation_mask=pd.DataFrame(dict(patient_id=['1','2','3','4'],feature=['x']*4,
            observed=[True,False,False,False],applicability=['APPLICABLE','UNKNOWN','NOT_APPLICABLE','APPLICABLE'],
            missing_reason=['OBSERVED','INDETERMINATE','NOT_APPLICABLE','PROTOCOL_DESIGN'],
            collection_opportunity=pd.array([True,None,None,False],dtype='boolean'))))
    records=observation_engine(frames)(frozenset('1234'))
    row=dict(zip(['domain',*OBS_FIELDS,'observed_fraction'],records[-1]))
    assert row['domain']=='ALL' and row['n_eligible_cells']==2 and row['n_observed_cells']==1
    assert row['n_missing_eligible_cells']==1 and row['observed_fraction']==.5
    assert row['n_opportunity_unknown']==2 and row['n_opportunity_no']==1
    assert row['n_not_applicable']==1 and row['n_design_or_visit_excluded']==1


def test_graph03_verified_followup_only():
    from types import SimpleNamespace
    from src._internal.studies.graph.stage03.s03_topology_observation import longitudinal_profiles
    base=pd.DataFrame(dict(patient_id=['1','2'],clinical_baseline_date=['2020-01-01']*2))
    visits=pd.DataFrame(dict(patient_id=['1','1','2','2'],value=[2.,4.,3.,6.],
        visit_date=pd.to_datetime(['2020-02-01','2020-09-01','2020-02-01','2020-09-01'],utc=True),
        visit_calendar_day=pd.to_datetime(['2020-02-01','2020-09-01','2020-02-01','2020-09-01']).date,
        time_years=[.08,.67,.08,.67]))
    out=longitudinal_profiles([('scenario','node','members',{'1','2'})],base,
        {'essdai__total':SimpleNamespace(reason='',observations=visits),
         'esspri__total':SimpleNamespace(reason='UNVERIFIED_FOLLOWUP_MEASUREMENT_DATE',observations=visits)},
        {'minimum_group_patients':2,'longitudinal_endpoints':[]})
    a=out.loc[out.endpoint.eq('essdai__total')].set_index('window')
    assert a.at['LONGITUDINAL_POST_INDEX','n_patients_2plus']==2
    assert a.at['LONGITUDINAL_POST_INDEX','median_change_first_to_last']==2.5
    assert a.at['LONGITUDINAL_POST_CHARACTERIZATION_WINDOW','n_verified_visits']==2
    assert pd.isna(a.at['LONGITUDINAL_POST_CHARACTERIZATION_WINDOW','median_change_first_to_last'])
    blocked=out.loc[out.endpoint.eq('esspri__total')]
    assert blocked.status.eq('NOT_ESTIMABLE').all() and blocked.n_observed_patients.isna().all()


def test_graph03_consolidated_report_and_parallel_profiles(tmp_path):
    from src._internal.studies.graph.stage03.s03_topology import FILES
    from src._internal.studies.graph.stage03.s03_topology_report import report as clinical_report
    from src._internal.studies.graph.stage02.s02_parallel import resolve_workers
    frames=fixture()
    frames['baseline_raw']['marker_text']=[
        'positive','positive','negative','negative','positive',
        'positive','negative','negative','rare_label']
    frames['clinical_registry']=pd.concat([frames['clinical_registry'],
        pd.DataFrame([dict(feature='marker_text',source_column='marker_text',
                           kind='categorical')])],ignore_index=True)
    frames['topology']['comparison']=frames['topology']['comparison'].assign(
        n_features=1,coverage=8/9,stable_coverage=0.,n_stable_nodes=0)
    descriptor=dict(reference_status='NO_STABLE_REFERENCE',scenario_ids=['R0'],profile='screen')
    serial=tmp_path/'serial';serial.mkdir()
    selected={'follow':pd.DataFrame({'patient_id':['3','4'],'value':[50.,60.]})}
    previews,plots=characterize(serial,frames,selected,{},descriptor,.5,2)
    if resolve_workers(2)>=2:
        parallel=tmp_path/'parallel';parallel.mkdir()
        characterize(parallel,frames,selected,{},descriptor,.5,2,workers=2)
        for name in FILES.values():
            if name.endswith('.csv'):
                assert (serial/name).read_bytes()==(parallel/name).read_bytes(),name
            else:
                pd.testing.assert_frame_equal(pd.read_parquet(serial/name),pd.read_parquet(parallel/name))
    summary=clinical_report({'stage':serial},frames['topology'],descriptor,previews,plots,frames['baseline_raw'],2)
    html=(serial/summary['report']).read_text()
    assert 'Clinical characterization' in html and 'connect-src \'none\'' in html
    assert '<script src=' not in html
    # Only the restricted Graph03 report exposes original analytic keys.
    data=json.loads(html.split('const data=',1)[1].split(';\nconst $=',1)[0])
    assert 'clinical_relevance' in data and 'renderClinicalEvidence' in html
    assert data['comparison_feature_catalog']['R0']['marker_text']['levels']==['negative','positive']
    categories=data['node_feature_profiles']['R0']['marker_text']
    assert {(r[2],r[3]) for r in categories if r[0]=='A'}=={
        ('negative',.5),('positive',.5)}
    assert all(r[0]!='__uncovered__' for rows in
               data['node_feature_profiles']['R0'].values() for r in rows)
    assert all(control in html for control in (
        'id="multiSelect"','id="prevNode"','id="nextNode"',
        'id="prevScene"','id="nextScene"','id="featureUncovered"',
        'id="trajectoryUncovered"','id="nodeFeatureTable"'))
    assert (serial/FILES['clinical_relevance']).is_file()
    assert data['patient_ids']['P0004']=='3'
    assert data['episode_ids']['E0003']=='visit_3'
    assert set(data['scenes']['R0']['layout'])==set(data['scenes']['R0']['nodes'])
    assert 'pointerdown' in html and 'renderOverview' in html and 'scrollZoom:true' in html
    assert summary['identity_display']=='canonical_analytic_ids_local_only'
    assert summary['detailed_scenarios']==summary['scenarios']==1
    assert summary['shareable_export_allowed'] is False
    assert (serial/summary['report']).stat().st_mode & 0o077==0


def test_graph03_canonical_profile_paths(monkeypatch,tmp_path):
    from src._internal.studies.graph.stage03 import s03_release_reader as reader
    monkeypatch.setattr(reader,'output_root',lambda cfg,stage:tmp_path)
    for profile in ('screen','full'):
        assert reader.canonical_release({},profile)==tmp_path/'reconstruction'/'clinical'/profile/'release'/reader.MANIFEST
    with pytest.raises(ValueError,match='INVALID_GRAPH03_INPUT_PROFILE'):
        reader.canonical_release({},'latest')


def test_graph03_episode_followup_preserves_endpoints_and_separates_time_bases():
    from src._internal.studies.graph.stage03.s03_episode_followup import (
        endpoint_source,episode_observations,episode_profiles,BASIS)
    from src._internal.studies.graph.stage03.s03_episode_audit import resolve_endpoint_episodes
    from src._internal.studies.graph.stage03.s03_topology_observation import longitudinal_profiles
    dates=['2020-01-01','2020-02-01','2020-02-01','2020-04-01','2020-08-01','2020-09-01','2020-10-01']
    master=pd.DataFrame(dict(patient_id=['a']*7,clinical_episode_id=list('abcdefg'),
        clinical_anchor_date=dates,clinical_baseline_date=['2020-01-01']*7,
        clinical_visit=[True,True,True,True,True,False,True],
        is_clinical_baseline=[True,False,False,False,False,False,False],
        essdai__total=[3,4,5,6,9,100,124],
        esspri__total=[2,3,4,5,7,8,11],irrelevant=[1]*7))
    baseline=master.iloc[[0]][['patient_id','clinical_episode_id','clinical_anchor_date','clinical_baseline_date']]
    cfg={'date_column':'clinical_anchor_date','baseline_flag':'is_clinical_baseline',
         'longitudinal_endpoints':['pro__sf36_pcs'],'minimum_group_patients':1,
         'minimum_visits_per_patient':2,'temporal_resolution':{'endpoint_policies':{}}}
    source=endpoint_source(master,cfg)
    assert {'essdai__total','esspri__total'}<=set(source)
    assert 'irrelevant' not in source
    data,audit=episode_observations(source,baseline,cfg)
    a=audit.set_index('endpoint')
    assert a.at['essdai__total','episode_status']=='DESCRIPTIVE'
    assert a.at['essdai__total','n_episode_same_day_excluded']==2
    assert set(data.loc[data.endpoint.eq('essdai__total'),'clinical_episode_id'])=={'a','d','e'}
    assert a.at['essdai__total','n_episode_followup_visits']==2
    res=resolve_endpoint_episodes(source,baseline,'essdai__total',cfg)
    assert res.reason=='UNVERIFIED_FOLLOWUP_MEASUREMENT_DATE'
    groups=[('R0','node','members',{'a'})]
    strict=longitudinal_profiles(groups,baseline,{'essdai__total':res},cfg)
    assert strict.loc[strict.endpoint.eq('essdai__total'),'status'].eq('NOT_ESTIMABLE').all()
    out=episode_profiles(groups,data,cfg,audit)
    assert out.time_basis.eq(BASIS).all() and out.n_verified_visits.isna().all()
    e=out.loc[out.endpoint.eq('essdai__total')].set_index('window')
    assert e.at['EPISODE_POST_INDEX','n_episode_visits']==2
    assert e.at['EPISODE_POST_INDEX','median_change_first_to_last']==3
    assert e.at['EPISODE_POST_CHARACTERIZATION_WINDOW','n_episode_visits']==1
    assert pd.isna(e.at['EPISODE_POST_CHARACTERIZATION_WINDOW','median_change_first_to_last'])
    assert out.loc[out.endpoint.eq('pro__sf36_pcs'),'n_episode_visits'].isna().all()


def test_graph03_episode_followup_uses_selected_index_not_original_baseline():
    from src._internal.studies.graph.stage03.s03_episode_followup import episode_observations
    master=pd.DataFrame(dict(patient_id=['a']*3,clinical_episode_id=['original','selected','later'],
        clinical_anchor_date=['2020-01-01','2020-02-01','2020-08-01'],
        clinical_visit=[True]*3,is_clinical_baseline=[True,False,False],
        essdai__total=[1,2,3]))
    baseline=master.iloc[[1]][['patient_id','clinical_episode_id','clinical_anchor_date']]
    data,_=episode_observations(master,baseline,{'longitudinal_endpoints':[]})
    assert set(data.clinical_episode_id)=={'selected','later'}
    assert data.loc[data.clinical_episode_id.eq('selected'),'day_from_index'].iloc[0]==0
    assert data.loc[data.clinical_episode_id.eq('later'),'window'].iloc[0]=='EPISODE_DAY1_TO_6M'


def test_clinical_relevance_unique_pairs_and_missingness():
    from src._internal.studies.graph.stage03.s03_clinical_relevance import pair_summary
    values=np.array([1.,2.,10.,11.,np.nan,100.])
    linked=np.zeros((6,6),dtype=bool)
    for ids in ([0,1],[0,1],[2,3],[1,4]):
        linked[np.ix_(ids,ids)]=True
    covered=np.array([True,True,True,True,True,False])
    structural=np.zeros(6,dtype=bool)
    row=pair_summary(values,structural,linked,covered,2)
    assert row['n_observed']==4 and row['n_covered']==5
    assert row['n_linked_pairs']==2 and row['n_unlinked_pairs']==4
    assert row['linked_difference']==1 and row['unlinked_difference']==9
    assert row['relative_similarity']==pytest.approx(.8)
    assert pair_summary(values,structural,linked,covered,5)['status']=='NOT_ESTIMABLE'
    row=pair_summary(np.ones(6),structural,linked,covered,2)
    assert row['reason']=='NO_CLINICAL_VARIATION'


def test_clinical_relevance_categorical_small_cell():
    from src._internal.studies.graph.stage03.s03_clinical_relevance import pair_summary
    linked=np.eye(6,dtype=bool)
    linked[:3,:3]=True
    linked[3:,3:]=True
    row=pair_summary(np.array([1.,0.,0.,0.,0.,0.]),np.zeros(6,dtype=bool),
                     linked,np.ones(6,dtype=bool),2,categorical=True)
    assert row['reason']=='SMALL_CATEGORY_OR_COMPLEMENT'
