"""Public synthetic acceptance and failure-injection tests for the frozen study."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
import numpy as np
import pandas as pd
import pytest
import yaml
from src.studies.graph import _pipeline as pipe
from src._internal.studies.graph.stage02 import s02_legacy as legacy
from src._internal.studies.graph.stage02.s02_contracts import resolve_sources,validate_release,MANIFEST,CURRENT_SCHEMA
from src._internal.studies.graph.stage02.s02_pipeline import run as run02
from src._internal.studies.graph.stage02.s02_feature_registry import clinical_registry,eligible_domain_map
from src._internal.studies.graph.stage02.s02_representations import gower_distance,hierarchical_mfa,famd_matrix
from src._internal.studies.graph.stage02.s02_resampling import match_sets,draw_indices,collapse_bootstrap,resample
from src._internal.studies.graph.stage02.s02_representations import Space
from src._internal.studies.graph.stage02.s02_perturbations import permute_observed
from src._internal.studies.graph.stage02.s02_decision_rules import release_decision
from src._internal.studies.graph.stage03.s03_construct_validation import feature_roles,assert_independent
from src._internal.studies.graph.stage03.s03_release_reader import read_release
from src._internal.studies.graph.stage03.s03_longitudinal import post_index_data
from src._internal.studies.graph.stage03.s03_pipeline import run as run03
from src.studies.graph.run_graph_study import run as run_study

GRAPH=Path(__file__).parents[1]/'src/studies/graph'


@pytest.fixture
def configuration(tmp_path, monkeypatch):
    """Invented Effective rows and lightweight frozen-release integration tests."""
    from src._internal.studies.graph.stage02 import s02_reconstruction_run

    def release_inventory(study, directory, historical, *args):
        # The reconstruction fixture tests exercise the full experiment matrix.
        study.historical = historical
        study.preflight()
        return study.write(directory)

    monkeypatch.setattr(s02_reconstruction_run.ReconstructionStudy,'run',release_inventory)
    rng=np.random.default_rng(919); n=36
    master=pd.DataFrame({'patient_id':[f'synthetic_{i}' for i in range(n)],
        'clinical_episode_id':[f'baseline_{i}' for i in range(n)],'clinical_anchor_date':pd.Timestamp('2020-01-01'),
        'clinical_baseline_date':pd.Timestamp('2020-01-01'),
        'clinical_visit_number':1,'clinical_visit':True,'is_clinical_baseline':True,
        'pop__status':['Pop1','Pop2','Pop3']*(n//3),'essdai__total':rng.uniform(0,10,n),'esspri__total':rng.uniform(0,10,n),
        'pro__sf36_pcs':rng.normal(45,6,n),'pro__sf36_mcs':rng.normal(45,6,n),
        'lab__albumin__value':rng.normal(4,.4,n),'lab__hemoglobin__value':rng.normal(12,2,n),
        'demo__protocol':['a','b']*(n//2),'demo__age_at_baseline':rng.uniform(30,70,n),'demo__sex':['female','male']*(n//2)})
    # Distinct irregular visits, before and after index; topology always baseline-only.
    follow=master.copy(); follow['clinical_episode_id']='follow_'+follow.clinical_episode_id
    follow['clinical_anchor_date']=pd.Timestamp('2021-02-01'); follow['is_clinical_baseline']=False; follow['clinical_visit_number']=2
    source=tmp_path/'source.parquet'; pd.concat([master,follow],ignore_index=True).to_parquet(source,index=False)
    pipeline=yaml.safe_load(pipe.DEFAULT_CONFIG.read_text())
    for name,relative in list(pipeline['includes'].items()):
        p=(GRAPH/'configs'/relative).resolve()
        data=yaml.safe_load(p.read_text())
        if name in {'canonical','sensitivity'}:
            data['mapper'].update(n_cubes=2,perc_overlap=.5,min_samples=2,minimum_node_support=2)
            data['community_detection']['minimum_patients']=2
        if name=='experiments':
            for key in ['final_subsampling_replicates','secondary_subsampling_replicates','bootstrap_replicates','preflight_replicates','negative_control_replicates','comparator_replicates']:
                data[key]=2
            data['minimum_mapper_coverage']=0.
            data['minimum_success_fraction']=.5
            data['mapper_grid']['n_cubes']=[2,3]
            data['mapper_grid']['perc_overlap']=[.4,.5]
            data['minimum_stratum_patients']=8
            data['comparator_k']=[2,3]
        if name=='missingness_methods':
            data['resampling'].update(main_subsampling_replicates_per_variant=2,iterative_bootstrap_replicates=2,parameter_sensitivity_subsampling_replicates=2)
            data['iterative_regularized'].update(masked_validation_repeats=2)
            factorial = data['factorial_missingness_v3']
            factorial['resampling'].update(main_subsamples=2, main_bootstrap=2, parameter_subsamples=2)
            factorial['validation'].update(repeats=2, tuning_repeats=1, patient_ci_replicates=49)
            factorial['uncertainty'].update(draws=2)
        if name=='validation':
            from tests.test_graph03_episode_resolution import synthetic_policy
            data=synthetic_policy(data,['clinical_episode_id'])
            data['minimum_group_patients']=2; data['effect_ci_replicates']=20
        out=tmp_path/f'{name}.yaml'; out.write_text(yaml.safe_dump(data)); pipeline['includes'][name]=str(out)
    pipeline['paths'].update(integrated=str(source),lab_group_map=str(legacy.DEFAULT_LAB_GROUP_MAP))
    for stage in ['02','03','study']: pipeline['paths']['output_'+stage]=str(tmp_path/('output_'+stage))
    path=tmp_path/'pipeline.yaml'; path.write_text(yaml.safe_dump(pipeline))
    return pipe.load_pipeline(path)


def test_default_full_protocol_and_no_required_flags():
    cfg=pipe.load_pipeline()
    assert cfg['analysis']=={'mode':'exploratory','feature_policy':'phenotype_independent','reference_scenario':'S3'}
    assert cfg['experiments']['final_subsampling_replicates']==200
    assert cfg['experiments']['bootstrap_replicates']==100
    assert cfg['experiments']['secondary_subsampling_replicates']==60
    assert set(cfg['experiments']['legacy_scenarios'])==set(legacy.SCENARIOS)
    assert cfg['experiments']['mapper_grid']['n_cubes']==[6,8,10]
    assert cfg['experiments']['mapper_grid']['perc_overlap']==[.3,.4,.5]
    from src.studies.graph._baseline_preparation import CLINICAL_DOMAINS
    assert {name for name, domain in cfg['clinical_domains']['domains'].items() if domain['primary']} == CLINICAL_DOMAINS
    for name in ['run_graph_study.py','02_graph_representation_sensitivity.py','03_graph_community_characterization.py']:
        source=(GRAPH/name).read_text()
        assert 'required=True' not in source



def test_graph02_default_uses_canonical_effective_and_reconstruction(configuration,monkeypatch):
    from src._internal.studies.graph.stage02 import s02_reconstruction_run
    import common

    cfg = configuration
    source = Path(cfg['paths']['integrated'])
    canonical = pipe.load_pipeline()
    assert pipe.config_path(canonical['_path'],canonical['paths']['integrated']) == common.EFFECTIVE_LONGITUDINAL_PARQUET
    requested = []
    load = s02_reconstruction_run.load_protocol

    def protocol(*args, **kwargs):
        requested.append(kwargs['profile'])
        return load(*args, **kwargs)

    monkeypatch.setattr(s02_reconstruction_run,'load_protocol',protocol)
    result = run02(cfg,preflight_only=True)
    assert requested == ['full']
    assert result['execution_status'] == 'PREFLIGHT_ONLY'
    assert set(resolve_sources(cfg)) == {'integrated'}
    assert not list(source.parent.glob('profile'))
    summary = json.loads((result['run_dir']/'02_graph_preflight.json').read_text())
    assert summary['effective_sha256'] == pipe.digest(source)
    assert summary['baseline_selection']['n_eligible'] == 36


def test_zero_argument_full_study_and_standalone_entries(configuration,monkeypatch,tmp_path):
    from src._internal.studies.graph.stage03 import s03_n3_exploratory, s03_n3_validation

    def unexpected_inference(*args, **kwargs):
        pytest.fail('Active Graph workflow must not start N3 inference')

    monkeypatch.setattr(s03_n3_exploratory, 'run_exploratory_auto', unexpected_inference)
    monkeypatch.setattr(s03_n3_exploratory, '_model', unexpected_inference)
    monkeypatch.setattr(s03_n3_validation, 'n3_incremental_models', unexpected_inference)
    config_path = Path(configuration['_path'])
    pipeline = pipe.read_yaml(config_path)
    tables = tmp_path / 'outputs/tables/studies/graph'
    figures = tmp_path / 'outputs/figures/studies/graph'
    for stage, name in [('02', '02_graph_representation_sensitivity'),
                        ('03', '03_graph_community_characterization'), ('study', 'run_graph_study')]:
        pipeline['paths']['output_' + stage] = str(tables / name)
    config_path.write_text(yaml.safe_dump(pipeline))
    cfg = pipe.load_pipeline(config_path)
    monkeypatch.setattr(pipe,'DEFAULT_CONFIG',Path(cfg['_path']))
    roots = [pipe.output_root(cfg, key) for key in ('02', '03', 'study')]
    historic = tables / '03_graph_n3_baseline_0_to_6m'
    historic.mkdir(parents=True)
    sentinel = historic / '03e_summary.json'
    sentinel.write_text('historical artifact')
    figure02, figure03 = (figures / root.name for root in roots[:2])
    roots[0].mkdir(parents=True)
    (roots[0] / '02_graph_topologies.png').write_text('old misplaced plot')
    figure02.mkdir(parents=True)
    legacy_plot = figure02 / '02_graph_stable_core_overlap.png'
    legacy_plot.write_text('legacy plot')
    executables = ['run_graph_study.py', '02_graph_representation_sensitivity.py', '03_graph_community_characterization.py']
    for executable in executables:
        monkeypatch.setattr(sys,'argv',[str(GRAPH/executable)])
        runpy.run_path(str(GRAPH/executable),run_name='__main__')
    checked_roots = [*roots, figure02, figure03]
    original_names = [{p.name for p in root.iterdir()} for root in checked_roots]
    monkeypatch.setattr(sys, 'argv', [str(GRAPH / executables[0])])
    runpy.run_path(str(GRAPH / executables[0]), run_name='__main__')
    assert original_names == [{p.name for p in root.iterdir()} for root in checked_roots]
    assert all(not any(p.is_dir() for p in root.iterdir()) for root in roots)
    assert all(not list(root.glob('*.png')) and not list(root.glob('*.pdf')) for root in roots)
    assert legacy_plot.read_text() == 'legacy plot'
    manifest,path=validate_release(roots[0] / MANIFEST)
    assert manifest['schema_version'] == CURRENT_SCHEMA and 'sha256_by_artifact' not in manifest
    assert manifest['finalized'] and manifest['primary_reference_id']=='R0'
    assert manifest['study_mode']=='exploratory'
    assert manifest['release_status'] in {'NO_STABLE_STRUCTURE','PARTIAL_OR_EXPLORATORY'}
    registry=pd.read_csv(path.parent/'02_graph_experiment_registry.csv')
    for identifier in ['S0','S1','S2','S3','S4','R0','R1','R2','R3','R4','D1','D2','D3','D4']:
        assert identifier in set(registry.experiment_id)
    # With optional UMAP installed, the frozen implementation records each seed,
    # while an unavailable dependency records the aggregate D5 blocker.
    if 'D5' in set(registry.experiment_id):
        assert registry.loc[registry.experiment_id.eq('D5'),'status'].eq('NOT_ESTIMABLE').all()
    else:
        assert {f'D5/seed_{seed}' for seed in cfg['experiments']['umap_seeds']}<=set(registry.experiment_id)
    assert registry.loc[registry.experiment_id.eq('R2'),'status'].iloc[0]=='COMPLETE'
    assert manifest['representations']['R2']['evidence_level']=='EXPLORATORY_PROVISIONAL'
    assert manifest['clinical_mapping']['review_status']=='pending_clinical_review'
    assert manifest['clinical_mapping']['selected_unmapped_count']==0
    assert manifest['coverage']['n_total']==36
    for identifier in ['N2a/missingness_only','N2b/administrative_only','N2c/missingness_plus_admin','N2d/domain_missingness_only','N5/mask_row_permutation','N6/administrative_stratified_permutation']:
        assert identifier in set(registry.experiment_id)
    assert set(registry.loc[registry.kind.eq('domain_ablation'),'experiment_id']) == {
        'A1/SYMPTOMS_QOL','A1/SYSTEMIC_LABS'}
    assert registry.loc[registry.kind.eq('mapper_grid')].shape[0]==4
    methods=pd.read_csv(path.parent/'02_graph_resampling_replications.csv')
    assert set(methods.method)=={'repeated_subsampling','classic_bootstrap'}
    assert methods.loc[methods.method.eq('repeated_subsampling')].n_draws.eq(methods.loc[methods.method.eq('repeated_subsampling')].n_unique_patients).all()
    assert len(list(figure02.glob('*.pdf'))) >= 4
    assert {p.stem for p in figure02.glob('*.png') if p != legacy_plot} == {p.stem for p in figure02.glob('*.pdf')}
    figure_inventory=pd.read_csv(path.parent/'02_graph_figure_inventory.csv')
    assert set(figure_inventory.status)<= {'COMPLETE','NOT_ESTIMABLE'}
    assert all((path.parent/r.artifact).is_file() for r in figure_inventory.query("status=='COMPLETE'").itertuples())
    assert not pd.read_csv(path.parent / '02_graph_privacy_inventory.csv').shareable_export_allowed.any()
    assert manifest['reconstruction_v2']['graph03_defining'] is False
    assert set(manifest['source_inputs']) == {'integrated'}
    assert set(manifest['baseline_artifacts']) == {
        '02_baseline_selection.csv','02_graph_baseline_raw.csv','02_feature_manifest.csv'}
    membership = pd.read_csv(path.parent/'02_graph_patient_membership.csv')
    assert not membership.representation_id.str.contains('-').any()
    study = roots[2]
    assert {p.name for p in study.iterdir()} == {'graph_study_results_summary.md'}
    report = (study / 'graph_study_results_summary.md').read_text()
    assert all(name in report for name in (MANIFEST, '03_graph_results_summary.json'))
    assert [row.split('|')[1].strip() for row in report.splitlines() if row.startswith('| Graph')] == ['Graph02', 'Graph03']
    assert '03e' not in report and 'N3' not in report
    assert set(historic.iterdir()) == {sentinel}
    assert sentinel.read_text() == 'historical artifact'
    qc = json.loads((roots[1] / '03_graph_baseline_window_qc.json').read_text())
    assert qc['graph02_sha256_before'] == qc['graph02_sha256_after']
    assert qc['graph02_frozen_unchanged'] and qc['n_estimated_primary_pairs'] == 0
    snapshot = pd.read_csv(roots[1] / '03_graph_community_baseline_table.csv')
    assert snapshot.snapshot_basis.eq('FROZEN_GRAPH02_BASELINE_SNAPSHOT').all()
    for run in [roots[1]]:
        roles=pd.read_csv(run/'03_graph_clinical_feature_roles.csv')
        anchors=pd.read_csv(run/'03_graph_independent_anchor_validation.csv')
        assert anchors.empty
        summary=json.loads((run/'03_graph_results_summary.json').read_text())
        assert Path(summary['graph02_directory']) == roots[0]
        assert summary['n3_inference_status'] == 'ARCHIVED'
        n3=summary['n3_validation']
        assert n3['n_reviewed_independent_sources']==0 and n3['n_models_complete']==0
        inventory=pd.read_csv(run/'03_graph_n3_source_inventory.csv')
        assert not inventory.duplicated(['representation_id','source_column']).any()
        assert inventory.groupby('representation_id').size().nunique()==1
        assert 'patient_id' not in inventory
        for name in ['source_inventory','candidate_screen','lineage_review_queue','review_status','endpoint_support',
                     'descriptive_profiles','incremental_eligibility','incremental_models','model_comparison']:
            filename=f'03_graph_n3_{name}.csv'
            assert len(pd.read_csv(run/filename).columns)>1
            assert (run / filename).is_file()
        qc=json.loads((run/'03_graph_n3_validation_qc.json').read_text())
        assert qc['graph02_unchanged'] and qc['no_refit'] and qc['no_unapproved_estimates']
        assert pd.read_csv(run/'03_graph_n3_model_comparison.csv').empty
        assert list(figure03.glob('*.pdf'))
        figure_qc = json.loads((run / '03_graph_figure_qc.json').read_text())
        artifacts = set(pd.read_csv(run / '03_graph_artifact_inventory.csv').artifact)
        for item in figure_qc['figures']:
            assert set(item['artifacts'].values()) <= artifacts
            for relative in item['artifacts'].values():
                artifact = (run / relative).resolve()
                assert artifact.parent == figure03 and artifact.is_file()


@pytest.mark.parametrize(('status02', 'status03', 'expected'), [
    ('COMPLETE', 'COMPLETE', 'COMPLETE'),
    ('COMPLETE', 'COMPLETE_WITH_LIMITATIONS', 'COMPLETE_WITH_LIMITATIONS'),
    ('PARTIAL', 'COMPLETE_WITH_LIMITATIONS', 'PARTIAL'),
    ('FAILED', None, 'GRAPH02_RESULT_UNAVAILABLE'),
    ('COMPLETE', 'FAILED', 'GRAPH03_RESULT_UNAVAILABLE'),
    ('PREFLIGHT_ONLY', None, 'PREFLIGHT_ONLY'),
])
def test_study_stage_status_and_preflight(tmp_path, monkeypatch, status02, status03, expected):
    from src._internal.studies.graph.stage02 import s02_pipeline
    from src._internal.studies.graph.stage03 import s03_pipeline

    cfg = pipe.load_pipeline()
    cfg['paths'].update({f'output_{stage}': str(tmp_path / stage) for stage in ('02', '03', 'study')})
    release = tmp_path / '02' / MANIFEST
    summary = tmp_path / 'study' / 'graph_study_results_summary.md'
    summary.parent.mkdir()
    summary.write_text('previous report')
    preflight = expected == 'PREFLIGHT_ONLY'
    calls = []

    def run_graph02(config, *, preflight_only):
        assert config is cfg and preflight_only == preflight
        calls.append('02')
        return {'execution_status': status02, 'manifest': None if preflight else release}

    def run_graph03(config, *, graph02_release):
        assert config is cfg and graph02_release == release
        calls.append('03')
        return {'execution_status': status03, 'manifest': tmp_path / '03' / '03_graph_results_summary.json'}

    monkeypatch.setattr(s02_pipeline, 'run', run_graph02)
    monkeypatch.setattr(s03_pipeline, 'run', run_graph03)
    if expected.endswith('_UNAVAILABLE'):
        with pytest.raises(RuntimeError, match=expected):
            run_study(cfg)
        failure = json.loads(summary.with_name('graph_study_failure.json').read_text())
        assert failure['execution_status'] == 'FAILED' and failure['reason'] == expected
        assert summary.read_text() == 'previous report'
    else:
        result = run_study(cfg, preflight_only=preflight)
        assert result['execution_status'] == expected
        if preflight:
            assert summary.read_text() == 'previous report'
        else:
            assert f'**{expected}**' in summary.read_text()
    assert calls == (['02'] if status03 is None else ['02', '03'])


def test_failed_run_preserves_current_graph_results(configuration, monkeypatch):
    result = run02(configuration)
    root = result['run_dir']
    original = result['manifest'].read_bytes()
    monkeypatch.setattr(legacy,'fit_embedding',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Graph03 must not refit')))
    graph03 = run03(configuration)
    summary = graph03['manifest'].read_bytes()
    artifact = root / '02_graph_patient_membership.csv'
    members = pd.read_csv(artifact)
    members.loc[0, 'patient_id'] = 'outside_baseline'
    members.to_csv(artifact, index=False)
    with pytest.raises(ValueError, match='SHA_MISMATCH'):
        run03(configuration)
    assert graph03['manifest'].read_bytes() == summary
    assert (graph03['run_dir'] / '03_graph_failure.json').is_file()
    with pytest.raises(AssertionError):
        run02(configuration)
    assert result['manifest'].read_bytes() == original
    assert (root / '02_graph_failure.json').is_file()


def test_effective_is_the_required_clinical_input(configuration, tmp_path):
    cfg = configuration
    sources = resolve_sources(cfg)
    cfg['paths']['source_manifest'] = str(tmp_path/'obsolete-pin.json')
    cfg['paths']['pharma_candidates'] = str(tmp_path/'absent_profile.csv')
    assert resolve_sources(cfg) == sources
    path = sources['integrated']
    path.unlink()
    with pytest.raises(FileNotFoundError,match='Effective Parquet is required'):
        resolve_sources(cfg)


def test_gower_properties_and_missingness():
    frame=pd.DataFrame({'continuous':[0.,5.,10.],'category':['a','b','a'],'binary':[0,1,0]})
    d=gower_distance(frame,{'continuous':'numeric','category':'nominal','binary':'numeric'})
    assert np.allclose(d,d.T) and np.allclose(np.diag(d),0)
    assert ((d>=0)&(d<=1)).all()
    assert d[0,2]==pytest.approx(1/3)
    frame.loc[0,'continuous']=np.nan
    assert np.isfinite(gower_distance(frame,{'continuous':'numeric','category':'nominal','binary':'numeric'})).all()
    with pytest.raises(ValueError,match='NO_SHARED'):
        gower_distance(pd.DataFrame({'a':[1.,np.nan],'b':[np.nan,2.]}))


def approved_registry():
    return pd.DataFrame({'feature':['a','b','constant'],'source_column':['a','b','constant'],
        'clinical_domain':['D01','D02','D03'],'subdomain':['x','y','z'],'family':['EXT']*3,
        'technical_family':['EXT']*3,'mapping_eligibility':['ELIGIBLE']*3,
        'temporal_validity':['baseline']*3,'temporality':['baseline']*3})


def test_clinical_mfa_zero_blocks_and_strict_mapping():
    raw=pd.DataFrame({'a':[1.,2.,3.,4.],'b':[4.,1.,3.,2.],'constant':[1.]*4})
    registry=approved_registry(); x,audit,features=hierarchical_mfa(raw,registry)
    assert np.isfinite(x).all() and x.shape==(4,2)
    assert audit.loc[audit.block.eq('D03'),'status'].iloc[0]=='zero_variance_excluded'
    for mutation in ['UNMAPPED','NOT_APPROVED']:
        bad=registry.copy(); bad.loc[0,'mapping_eligibility']=mutation
        with pytest.raises(ValueError,match='UNAPPROVED_OR_UNMAPPED'): hierarchical_mfa(raw,bad)
    bad=registry.copy(); bad.loc[0,'temporal_validity']='future'
    with pytest.raises(ValueError,match='TEMPORAL'): hierarchical_mfa(raw,bad)
    with pytest.raises(ValueError,match='Incomplete or duplicate'): hierarchical_mfa(raw,pd.concat([registry,registry.iloc[:1]]))


def test_matching_one_to_one_splits_merges_and_label_permutation():
    reference=[{1,2},{3,4}]; candidate=[{3,4},{1,2}]
    matches,_=match_sets(reference,candidate)
    assert {(r['reference'],r['candidate'],r['jaccard']) for r in matches}=={(0,1,1.),(1,0,1.)}
    split,_=match_sets([{1,2,3,4}],[{1,2},{3,4}])
    assert len(split)==1 and split[0]['split_candidates']==2


def test_draws_and_bootstrap_unique_patient_mapping():
    first=draw_indices(20,.8,123,'repeated_subsampling')
    assert len(first)==len(set(first))==16
    assert np.array_equal(first,draw_indices(20,.8,123,'repeated_subsampling'))
    draw=np.array([0,0,2,2,3]); x=np.arange(10).reshape(5,2)
    space=Space(pd.DataFrame(x),x,x,np.zeros((5,5)),pd.DataFrame(),'synthetic',['a','b'])
    unique,indices=collapse_bootstrap(space,draw)
    assert indices.tolist()==[0,2,3] and len(unique.raw)==3


def test_null_preserves_marginals_and_masks():
    raw=pd.DataFrame({'a':[1.,np.nan,2.,3.,4.],'b':[2.,3.,4.,5.,np.nan]})
    null=permute_observed(raw,44)
    pd.testing.assert_frame_equal(null.isna(),raw.isna())
    for c in raw: assert sorted(null[c].dropna())==sorted(raw[c].dropna())


def test_circularity_includes_derived_proxies():
    features=pd.DataFrame({'representation_id':['R0','R2'],'source_column':['esspri__fatigue','pro__sf36_pcs'],
                           'feature':['esspri__fatigue','pro__sf36_pcs'],'included':[True,True]})
    baseline=pd.DataFrame({'patient_id':['synthetic_a'],'esspri__total':[5.],'esspri__fatigue':[4.],'pro__sf36_pcs':[35.]})
    cfg = pipe.load_pipeline()['validation']
    cfg['anchors'] = [dict(source_column='esspri__total',type='numeric',derived_from=['esspri__fatigue'])]
    roles = feature_roles(features,baseline,cfg,['R0','R2'])
    assert roles.query("representation_id=='R0' and source_column=='esspri__total'").validation_role.iloc[0]=='derived_from_defining'
    assert roles.query("representation_id=='R2' and source_column=='esspri__total'").validation_role.iloc[0]=='independent_baseline_anchor'
    with pytest.raises(ValueError,match='Circular'): assert_independent(roles.query("validation_role=='derived_from_defining'"))


def test_longitudinal_uses_strict_actual_post_index_dates():
    from tests.test_graph03_episode_resolution import synthetic_policy
    cfg = pipe.load_pipeline()['validation']
    cfg['longitudinal_endpoints'] = ['pro__profad_total']
    cfg = synthetic_policy(cfg)
    baseline=pd.DataFrame({'patient_id':['a'],'clinical_anchor_date':['2020-01-01']})
    master=pd.DataFrame({'patient_id':['a']*4,'clinical_anchor_date':['2019-12-31','2020-01-01','2020-02-01','2021-07-01'],
        'is_clinical_baseline':[False,True,False,False],'pro__profad_total':[6.,5.,1.,2.]})
    members=pd.DataFrame({'patient_id':['a'],'community_id':['0']})
    data=post_index_data(master,baseline,members,'pro__profad_total',cfg)
    assert data.value.tolist()==[1.,2.] and data.time_years.gt(0).all()
    assert data.time_years.iloc[1]>1


@pytest.mark.parametrize('primary_qc,stable,mode,limitations,expected',[
    (False,1,'exploratory',[],'QC_FAILED'),(True,0,'exploratory',[],'NO_STABLE_STRUCTURE'),
    (True,1,'exploratory',[],'PARTIAL_OR_EXPLORATORY'),(True,1,'clinical_release',[],'VALIDATED_TOPOLOGICAL_STRUCTURE')])
def test_release_status_rules(primary_qc,stable,mode,limitations,expected):
    status,_=release_decision(primary_built=True,primary_qc=primary_qc,stable_count=stable,mode=mode,limitations=limitations,artifact_risk=False)
    assert status==expected


def test_unmapped_effective_labs_receive_r1_groups_and_r2_remains_provisional(configuration,tmp_path):
    cfg=configuration
    map_path=tmp_path/'empty_s4.csv'
    pd.DataFrame(columns=['lab','s4_group','s4_subgroup','mapping_status']).to_csv(map_path,index=False)
    cfg['paths']['lab_group_map']=str(map_path)
    result=run02(cfg)
    manifest,_=validate_release(result['manifest'])
    assert 'R2' in manifest['eligible_representation_ids']
    registry=pd.read_csv(result['run_dir']/'02_graph_experiment_registry.csv')
    assert registry.query("experiment_id=='S4'").status.iloc[0]=='COMPLETE'
    assert manifest['representations']['R2']['evidence_level']=='EXPLORATORY_PROVISIONAL'
    assert registry.query("experiment_id=='R2'").status.iloc[0]=='COMPLETE'
    weights=pd.read_csv(result['run_dir']/'02_graph_domain_weight_audit.csv')
    assert set(weights.query("representation_id=='R2'").level)=={'SUBDOMAIN','DOMAIN'}
    assert registry.query("experiment_id=='R4'").status.iloc[0]=='COMPLETE'  # Nominal sex is one source variable.
    read_release(cfg,result['manifest'])


def clinical_frames(n=90):
    rng=np.random.default_rng(932)
    community=np.tile(np.repeat(np.arange(3),10),3); pop=np.repeat(['Pop1','Pop2','Pop3'],30)
    baseline=pd.DataFrame({'patient_id':[f'oracle_synthetic_{i}' for i in range(n)],'clinical_anchor_date':pd.Timestamp('2020-01-01'),
        'pop__status':pop,'essdai__total':2*community+rng.normal(size=n),
        'esspri__total':community+rng.normal(size=n)})
    membership=pd.DataFrame({'patient_id':baseline.patient_id,'representation_id':'R0','community_id':community,
        'hard_assignment':True,'mapper_covered':True,'membership_tie':False,'supported':True,'structural_stability_status':'stable'})
    manifest={'eligible_representation_ids':['R0'],'release_status':'PARTIAL_OR_EXPLORATORY'}
    from tests.test_graph03_episode_resolution import synthetic_policy
    config = pipe.load_pipeline()['validation']
    config.update(longitudinal_endpoints=['essdai__total','esspri__total'], confounders=[],
        compare_populations=True, effect_ci_replicates=30)
    config['anchors'] = [dict(source_column=name,type='numeric',unit='synthetic_units')
                         for name in config['longitudinal_endpoints']]
    config = synthetic_policy(config)
    features=pd.DataFrame({'representation_id':['R0'],'source_column':['pro__sf36_pcs'],'feature':['pro__sf36_pcs'],'included':[True]})
    from tests.test_graph_characterization_tiers import approve_synthetic
    for source in ['essdai__total','esspri__total']: approve_synthetic(config,source,'R0')
    roles=feature_roles(features,baseline,config,['R0'])
    return baseline,membership,manifest,config,roles


def test_estimable_anchors_incremental_and_discovery_sensitivity():
    from src._internal.studies.graph.stage03.s03_profiles import profile_tables
    from src._internal.studies.graph.stage03.s03_incremental_value import incremental_models
    from src._internal.studies.graph.stage03.s03_uncertainty import discovery_sensitivity
    baseline,membership,manifest,config,roles=clinical_frames()
    tables=profile_tables(baseline,membership,roles,manifest,config,331)
    anchors=tables['anchors']; assert set(anchors.status)=={'COMPLETE'}
    assert anchors.effect.between(-1,1).all() and anchors.ci_low.le(anchors.ci_high).all()
    assert anchors.q_value.between(0,1).all()
    increment=incremental_models(baseline,membership,roles,manifest,config)
    assert increment.status.eq('COMPLETE').all() and increment.delta_r2.gt(.1).all()
    refits=pd.concat([pd.DataFrame({'representation_id':'R0','replicate_id':r,'patient_id':baseline.patient_id,
        'reference_community_id':membership.community_id,'matching_jaccard':1.}) for r in range(3)],ignore_index=True)
    result=discovery_sensitivity(refits,baseline,roles,anchors,pipe.load_pipeline()['experiments'],config)
    assert result.status.eq('COMPLETE').all() and result.n_estimable_refits.eq(3).all()
    assert result.effect_p025.le(result.effect_p975).all()


def test_estimable_real_time_mixed_model():
    from src._internal.studies.graph.stage03.s03_longitudinal import longitudinal
    baseline,membership,manifest,config,roles=clinical_frames(); config['longitudinal_endpoints']=['essdai__total']
    rng=np.random.default_rng(822); rows=[]; intercept=rng.normal(size=len(baseline))
    for i,p in enumerate(baseline.patient_id):
        community=int(membership.community_id.iloc[i])
        for t in [.4,.9,1.8]:
            rows.append({'patient_id':p,'clinical_anchor_date':pd.Timestamp('2020-01-01')+pd.Timedelta(days=t*365.25+i%15),
                'is_clinical_baseline':False,'essdai__total':3+intercept[i]+(.5+.4*community)*t+rng.normal(0,.2)})
    eligibility,models,trajectories=longitudinal(pd.DataFrame(rows),baseline,membership,manifest,config)
    assert eligibility.status.eq('COMPLETE').all()
    assert models.status.eq('COMPLETE').all() and models.estimate.gt(0).all()
    assert models.ci_low.le(models.ci_high).all()
    assert trajectories.n_patients.le(len(baseline)).all()


def test_empty_mapper_is_a_negative_scientific_result(configuration,monkeypatch):
    from src._internal.studies.graph.stage02 import s02_pipeline
    original=s02_pipeline.analyze
    def empty(space,config,**kwargs):
        mapped=original(space,config,**kwargs)
        n=len(space.raw)
        mapped.update(nodes={},communities=[],community_sets=[],covered=np.zeros(n,dtype=bool),
            hard=np.full(n,np.nan),probabilities=np.empty((n,0)),ties=np.zeros(n,dtype=bool),supported=np.zeros(0,dtype=bool))
        return mapped
    monkeypatch.setattr(s02_pipeline,'analyze',empty)
    cfg=configuration; cfg['execution']['resume']=False
    cfg['experiments']['minimum_mapper_coverage']=.5
    result=run02(cfg)
    manifest,_=validate_release(result['manifest'])
    assert manifest['release_status']=='NO_STABLE_STRUCTURE'
    assert manifest['n_covered']==0
    run03(cfg,graph02_release=result['manifest'])


def test_artifact_paths_and_missing_current_release(tmp_path):
    from src._internal.studies.graph.stage02.s02_contracts import safe_artifact
    pipe.write_json(tmp_path / 'latest_completed_02.json', {'schema_version': 'unsupported'})
    with pytest.raises(FileNotFoundError, match=MANIFEST):
        validate_release(tmp_path / MANIFEST)
    for path in ['../escape.csv', '/tmp/escape.csv']:
        with pytest.raises(ValueError, match='remain inside'):
            safe_artifact(tmp_path, path)


def test_fixed_contract_error_is_not_resampling_instability():
    def bad_fit(draw):
        raise legacy.LAB.LabContractError('CONTRACT_MISMATCH','synthetic fixed error')
    with pytest.raises(legacy.LAB.LabContractError):
        resample([{0,1,2}],5,bad_fit,lambda x:x,pipe.load_pipeline()['experiments'],seed=1,identifier='R0',replicates=2)


def test_exact_measurement_dates_reject_future_baseline_results():
    from src._internal.studies.graph.stage02.s02_feature_registry import verify_observed_baseline_dates
    baseline=pd.DataFrame({'clinical_anchor_date':['2020-01-01'],'lab__albumin__value':[4.],
                           'lab__albumin__measurement_date':['2020-01-02']})
    manifest=pd.DataFrame({'source_column':['lab__albumin__value'],'included':[True]})
    with pytest.raises(ValueError,match='FUTURE_MEASUREMENT'): verify_observed_baseline_dates(baseline,manifest)
    baseline['lab__albumin__measurement_date']='2019-12-31'
    verify_observed_baseline_dates(baseline,manifest)


def test_domain_unit_review_and_reserved_anchor_role():
    registry=approved_registry(); registry['unit']='SYNTHETIC_UNIT'; registry['role']='discovery_candidate'
    registry.loc[0,'unit']='requires_source_review'
    with pytest.raises(ValueError,match='UNIT_REVIEW'): eligible_domain_map(registry,['a','b'])
    registry.loc[0,'unit']='SYNTHETIC_UNIT'; registry.loc[0,'role']='independent_baseline_anchor'
    eligible=eligible_domain_map(registry,['a','b'])
    assert list(eligible.index)==['b']


def test_all_observation_controls_execute_on_missing_synthetic_panel(configuration,tmp_path):
    from tests.test_graph_clinical_domain_mapping_v2 import SOURCES
    cfg=configuration; source=Path(cfg['paths']['integrated']); master=pd.read_parquet(source)
    rng=np.random.default_rng(772)
    for column in SOURCES:
        master[column]=rng.uniform(.5,6,size=len(master))
        absent=rng.choice(36,5,replace=False)
        master.loc[absent,column]=np.nan
    master.to_parquet(source,index=False)
    cfg['experiments'].update(observation_permutations=19,observation_cv_repeats=2)
    result=run02(cfg); manifest,path=validate_release(result['manifest'])
    registry=pd.read_csv(path.parent/'02_graph_experiment_registry.csv')
    for identifier in ['N2a/missingness_only','N2b/administrative_only','N2c/missingness_plus_admin','N2d/domain_missingness_only']:
        row=registry.loc[registry.experiment_id.eq(identifier)].iloc[0]
        assert row.status=='COMPLETE',row.reason
    assert manifest['clinical_mapping']['selected_unmapped_count']==0
    assert manifest['coverage']['reason_audit_complete']
    for name in ['missingness_domain_heatmap','missingness_coverage','missingness_topologies']:
        assert (path.parent/f'02_graph_{name}.png').is_file()
    masks=pd.read_csv(path.parent/'02_graph_patient_observation_masks.csv')
    assert set(masks.patient_id)==set(master.loc[master.is_clinical_baseline,'patient_id'])
    sources=pd.read_csv(path.parent/'02_graph_missingness_source_manifest.csv')
    assert sources.loc[sources.included_in_mask,'clinical_domain'].ne('D09').all()
    artifact = path.parent / '02_graph_missingness_summary.csv'
    artifact.write_text(artifact.read_text() + '\n')
    validate_release(path)


def test_frozen_baseline_and_reconstruction_hashes_are_verified(configuration):
    cfg = configuration
    for key in ('run_mapper_grid','run_domain_and_family_ablations','run_negative_controls',
                'run_structural_comparators','run_lens_distance_sensitivity','run_observation_diagnostics'):
        cfg['experiments'][key] = False
    result = run02(cfg)
    manifest,path,frames = read_release(cfg,result['manifest'])
    assert manifest['primary_reference_id']=='R0'
    assert manifest['reconstruction_v2']['graph03_defining'] is False
    assert set(frames['baseline_raw'].patient_id) == set(frames['baseline_selection'].patient_id)
    selection = path.parent/'02_baseline_selection.csv'
    selection.write_text(selection.read_text()+'\n')
    with pytest.raises(ValueError,match='BASELINE_ARTIFACT_SHA_MISMATCH'):
        read_release(cfg,path)


def test_publication_rolls_back_replacements_and_prunes_only_owned_files(tmp_path, monkeypatch):
    stage = tmp_path / 'stage'
    for folder in (stage / 'runs' / 'old', stage / 'figures'):
        folder.mkdir(parents=True)
    historical = stage / 'runs' / 'old' / '02_graph_a.csv'
    historical.write_text('historical')
    obsolete = stage / 'figures' / '02_graph_old.png'
    obsolete.write_text('old figure')
    figures = tmp_path / 'published_figures'
    figures.mkdir()
    plot = figures / '02_graph_a.png'
    plot.write_text('previous plot')
    unrelated = stage / 'other.csv'
    unrelated.write_text('unrelated')
    first = stage / '02_graph_a.csv'
    first.write_text('old')
    completion = stage / '02_graph_summary.json'
    completion.write_text('old status')
    failure = ('stage', '02_graph_failure.json')

    def publish():
        with pipe.stage_outputs({'stage': stage, 'figures': figures}, lambda _, name: name.startswith('02_graph_'),
                                failure=failure, completion=completion, obsolete_dirs=('figures',)) as staging:
            (staging['stage'] / first.name).write_text('new')
            (staging['stage'] / completion.name).write_text('complete')
            (staging['figures'] / plot.name).write_text('new plot')

    replace = pipe.os.replace

    def fail_completion(source, target):
        if target == completion:
            raise OSError('synthetic publication failure')
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(pipe.os, 'replace', fail_completion)
        with pytest.raises(OSError, match='synthetic publication failure'):
            publish()
    assert first.read_text() == 'old' and completion.read_text() == 'old status'
    assert obsolete.read_text() == 'old figure'
    assert plot.read_text() == 'previous plot'
    assert (stage / failure[1]).is_file()
    publish()
    assert first.read_text() == 'new' and completion.read_text() == 'complete'
    assert plot.read_text() == 'new plot'
    assert not obsolete.exists() and not (stage / failure[1]).exists()
    assert unrelated.read_text() == 'unrelated' and historical.read_text() == 'historical'
    assert set(tmp_path.iterdir()) == {stage, figures}


def test_graph03_outcome_nullable_exclusion_masks_fail_closed():
    """StringDtype/BooleanDtype masks must work on NumPy 1.x and preserve exclusions."""
    import pandas as pd
    from src._internal.studies.graph.stage03 import s03_n3_exploratory_source as source

    n = 6
    rows = pd.DataFrame({
        'canonical_analyte': source.LAB_SOURCES[source.RF_VALUE],
        'patient_id': [f'fixture_{i}' for i in range(n)],
        'source_episode_id': [f'episode_{i}' for i in range(n)],
        'order_identifier': [f'order_{i}' for i in range(n)],
        'observation_identifier': [f'observation_{i}' for i in range(n)],
        'order_name_original': 'fixture_order',
        'cluster_name_original': 'fixture_cluster',
        'observation_name_original': 'fixture_test',
        'assay': 'fixture_assay',
        'unit': 'IU/mL',
        'identity_status': source.EXACT,
        'date_evidence': 'RAW_AND_EDA_AGREE',
        'provenance': source.ORIGINAL,
        'collection_calendar_day': pd.Timestamp('2020-01-01'),
        'baseline_offset_days': 0,
        'result_raw': '12',
        'result_text': '12',
        'result_numeric_exact': 12.,
        'result_operator': '=',
        'result_numeric_bound': pd.NA,
        'reported_interpretation': pd.NA,
        'result_status': pd.NA,
        'stratum': pd.Series([
            source.PRIMARY, source.UNRESOLVED, pd.NA,
            source.PRIMARY, source.PRIMARY, source.PRIMARY,
        ], dtype='string'),
        'mapping_candidate': pd.Series(
            [True, True, True, pd.NA, False, True], dtype='boolean'),
        'eda_result_valid': pd.Series(
            [True, True, True, True, True, pd.NA], dtype='boolean'),
    })
    result = source._outcome(rows, source.RF_VALUE, {'rf_numeric_units': ['IU/mL']})
    assert result.inventory.first_reason.tolist() == [
        '', 'DATE_MISSING', 'DATE_MISSING', 'ANALYTE_MAPPING_UNVERIFIED',
        'ANALYTE_MAPPING_UNVERIFIED', 'INVALID_RESULT',
    ]
    assert result.selected.patient_id.tolist() == ['fixture_0']

def test_reconstruction_split_figure_publication(configuration, monkeypatch, tmp_path):
    """Exercise the real writer with mirrored table/figure roots, including staging."""
    from src._internal.studies.graph.stage02.s02_reconstruction_run import ReconstructionStudy
    from src._internal.studies.graph.stage02.s02_contracts import safe_artifact, validate_reconstruction_figures

    def reconstruction(study, directory, historical, controls, experiments, figures, prefix, grid):
        study.historical = historical
        study.preflight()
        return study.write(directory, figures, prefix)

    def figures(study, folder):
        paths = [folder / ('02_graph_reconstruction_fixture.' + suffix) for suffix in ('png', 'pdf')]
        for path in paths:
            path.write_bytes(b'synthetic figure fixture')
        return paths

    monkeypatch.setattr(ReconstructionStudy, 'run', reconstruction)
    monkeypatch.setattr(ReconstructionStudy, 'figures', figures)
    root = tmp_path / 'outputs/tables/studies/graph/02_graph_representation_sensitivity/reconstruction/clinical/screen/release'
    result = run02(configuration, root=root)
    manifest, path = validate_release(result['manifest'])
    assert path.parent == root
    sidecar = json.loads((root / manifest['reconstruction_v2']['manifest']).read_text())
    names = {'02_graph_reconstruction_fixture.png', '02_graph_reconstruction_fixture.pdf'}
    assert set(sidecar['sha256_by_figure']) == names
    assert not names.intersection(sidecar['sha256_by_artifact'])
    assert all('..' not in Path(name).parts for name in sidecar['sha256_by_artifact'])
    figure_root = pipe.stage_destinations(root)['figures']
    assert all((figure_root / name).is_file() for name in names)
    with pytest.raises(ValueError, match='Artifact path must remain inside'):
        safe_artifact(root, '../outside.csv')
    with pytest.raises(ValueError, match='INVALID_GRAPH02_FIGURE_PATH'):
        validate_reconstruction_figures(root, {'sha256_by_figure': {'../outside.png': 'x'}})
    figure = figure_root / '02_graph_reconstruction_fixture.png'
    figure.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='GRAPH02_RECONSTRUCTION_FIGURE_SHA_MISMATCH'):
        validate_release(path)
