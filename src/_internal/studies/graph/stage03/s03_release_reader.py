"""Read only verified frozen artifacts. No discovery/modeling imports."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.studies.graph._pipeline import digest, output_root
from ..stage02.s02_contracts import CURRENT_SCHEMA, MANIFEST, artifact_paths, validate_release, safe_artifact


RESULTS = '03_graph_results_summary.json'
RESULTS_SCHEMA = 'graph03_current_v1'


def canonical_release(cfg, profile='full'):
    if profile not in {'screen','full'}:
        raise ValueError('INVALID_GRAPH03_INPUT_PROFILE')
    return output_root(cfg,'02') / 'reconstruction' / 'clinical' / profile / 'release' / MANIFEST


def read_release(cfg,path=None):
    # Programmatic historical callers retain their existing explicit contract.
    manifest,path=validate_release(path or output_root(cfg,'02') / MANIFEST)
    historical = manifest.get('schema_version') != CURRENT_SCHEMA
    from src.studies.graph._baseline_preparation import BASELINE_DEFINITION, FORBIDDEN

    current_effective = manifest.get('baseline_definition_id') == BASELINE_DEFINITION
    if not current_effective and path is not None and path.parent == output_root(cfg, '02'):
        raise ValueError('GRAPH02_EFFECTIVE_RELEASE_REQUIRED')
    if current_effective:
        source = manifest['source_inputs']['integrated']
        if digest(Path(source['path'])) != source['sha256']:
            raise ValueError('EFFECTIVE_SHA256_DIFFERS_FROM_GRAPH02')
        required = {'02_baseline_selection.csv','02_graph_baseline_raw.csv','02_feature_manifest.csv'}
        hashes = manifest.get('baseline_artifacts', {})
        if set(hashes) != required:
            raise ValueError('INCOMPLETE_GRAPH02_BASELINE_ARTIFACTS')
        for artifact, expected in hashes.items():
            if digest(safe_artifact(path.parent,artifact)) != expected:
                raise ValueError('GRAPH02_BASELINE_ARTIFACT_SHA_MISMATCH: '+artifact)
    if historical and path.parent == output_root(cfg, '02'):
        raise ValueError('Graph03 requires a current Graph02 result in the configured directory')
    artifacts = artifact_paths(manifest)
    if manifest['feature_policy']!=cfg['analysis']['feature_policy'] or manifest['study_mode']!=cfg['analysis']['mode']:
        raise ValueError('Graph02 release policy/mode differs from the requested pipeline')
    if historical and manifest['data_sha256']!=manifest['source_inputs']['integrated']['sha256']:
        raise ValueError('Frozen clinical source hash disagrees with release')
    sensitivity_paths={entry.get('artifact') for entry in manifest.get('sensitivity_artifacts',[])}
    main_roles={'baseline_raw','membership','nodes','edges','feature_sets','feature_roles',
                'clinical_registry','mapping_audit','refit_membership','alignment','stability',
                'experiment_registry','community_dictionary','comparison_denominators',
                'missingness_controls','coverage_reasons'}
    clinical_roles={'baseline_raw','membership','nodes','feature_sets','refit_membership'}
    if any(relative in sensitivity_paths for role,relative in artifacts.items() if role in clinical_roles):
        raise ValueError('Sensitivity artifacts cannot enter primary clinical release inputs')
    identifiers = {'patient_id': 'string'}
    if not historical:
        identifiers.update(clinical_episode_id='string', clinical_baseline_episode_id='string')
    frames = {role: pd.read_csv(safe_artifact(path.parent, relative), dtype=identifiers)
              for role, relative in artifacts.items() if role in main_roles and relative.endswith('.csv')}
    frames['method_context_inputs'],frames['method_context_qc']=read_sensitivity_artifacts(manifest,path)
    baseline=frames['baseline_raw']; membership=frames['membership']
    if any('-' in identifier for identifier in manifest['eligible_representation_ids']):
        raise ValueError('Sensitivity methods cannot define Graph03 clinical membership')
    if baseline.patient_id.isna().any() or baseline.patient_id.duplicated().any() or len(baseline)!=manifest['n_patients']:
        raise ValueError('Frozen baseline IDs do not match release population')
    if current_effective:
        selection = pd.read_csv(path.parent/'02_baseline_selection.csv', dtype={
            'patient_id':'string','selected_baseline_episode_id':'string','original_baseline_episode_id':'string'})
        if (selection.patient_id.isna().any() or selection.patient_id.duplicated().any()
                or not selection.eligible.isin([True,False]).all()
                or len(selection) != manifest['baseline_selection']['n_source_patients']):
            raise ValueError('INVALID_FROZEN_BASELINE_SELECTION')
        chosen = selection.loc[selection.eligible].set_index('patient_id').sort_index()
        published = baseline.set_index('patient_id').sort_index()
        if (not chosen.index.equals(published.index)
                or not chosen.selected_baseline_episode_id.eq(published.clinical_episode_id).all()
                or not pd.to_datetime(chosen.selected_baseline_date).eq(pd.to_datetime(published.clinical_anchor_date)).all()):
            raise ValueError('FROZEN_BASELINE_SELECTION_MISMATCH')
        features = frames['feature_sets']
        if features.loc[features.included, 'source_column'].map(lambda name: bool(FORBIDDEN.search(name))).any():
            raise ValueError('OUT_OF_SCOPE_GRAPH02_FEATURE')
        frames['baseline_selection'] = selection
    required={'patient_id','representation_id','community_id','mapper_covered','hard_assignment','membership_tie',
              'supported','structural_stability_status','membership_score','membership_score_type','community_membership'}
    if not required<=set(membership): raise ValueError('Frozen membership schema incomplete')
    for c in ['mapper_covered','hard_assignment','membership_tie','supported','community_membership']:
        if membership[c].isna().any() or not membership[c].isin([True,False]).all():
            raise ValueError('Membership flags require explicit booleans')
    if membership.duplicated(['patient_id','representation_id','community_id']).any():
        raise ValueError('Duplicate frozen patient-community rows')
    ids=set(baseline.patient_id)
    if membership.patient_id.isna().any() or not set(membership.patient_id) <= ids:
        raise ValueError('Frozen membership patient IDs differ from baseline')
    for identifier in manifest['eligible_representation_ids']:
        part=membership.loc[membership.representation_id.eq(identifier)]
        if set(part.patient_id)!=ids: raise ValueError('Frozen membership patient IDs differ from baseline')
        if part.loc[part.hard_assignment].patient_id.duplicated().any():
            raise ValueError('Multiple hard communities for the same patient')
        if (part.hard_assignment & (~part.mapper_covered | part.membership_tie | ~part.community_membership)).any():
            raise ValueError('Inconsistent frozen hard membership')
    primary=membership.loc[membership.representation_id.eq(manifest['primary_reference_id'])].drop_duplicates('patient_id')
    if int(primary.mapper_covered.sum())!=manifest['n_covered']:
        raise ValueError('Frozen primary coverage differs from manifest')
    if not set(frames['nodes'].patient_id.dropna())<=ids:
        raise ValueError('Frozen Mapper nodes contain IDs outside baseline')
    finite_scores=membership.membership_score.dropna()
    if not finite_scores.between(0,1).all():
        raise ValueError('Invalid descriptive membership score')
    if historical and digest(safe_artifact(path.parent,artifacts['feature_sets']))!=manifest['features_sha256']:
        raise ValueError('Frozen feature SHA differs from manifest')
    for role,entry in manifest['source_inputs'].items() if historical else ():
        if digest(Path(entry['path']))!=entry['sha256']:
            raise ValueError('Clinical source has changed since frozen Graph02 release: '+role)
    if 'node_release' in manifest:
        for entry in manifest['node_release'].get('companions',{}).values():
            if digest(entry['path'])!=entry['sha256']:
                raise ValueError('STEP10_COMPANION_MISMATCH')
        mask = pd.read_parquet(safe_artifact(path.parent,'02_observation_mask.parquet'))
        mask['patient_id'] = mask.patient_id.astype('string')
        required = {'patient_id','feature','observed','applicability','collection_opportunity','missing_reason'}
        if not required<=set(mask) or mask.duplicated(['patient_id','feature']).any():
            raise ValueError('INVALID_FROZEN_OBSERVATION_MASK')
        if set(mask.patient_id)!=ids or len(mask)!=len(ids)*mask.feature.nunique():
            raise ValueError('INCOMPLETE_FROZEN_OBSERVATION_MASK')
        if (not mask.observed.isin([True,False]).all()
                or not mask.applicability.isin(['APPLICABLE','NOT_APPLICABLE','UNKNOWN']).all()
                or not (mask.collection_opportunity.isna() | mask.collection_opportunity.isin([True,False])).all()
                or not mask.observed.eq(mask.missing_reason.eq('OBSERVED')).all()
                or not mask.applicability.eq('NOT_APPLICABLE').eq(mask.missing_reason.eq('NOT_APPLICABLE')).all()):
            raise ValueError('INVALID_FROZEN_OBSERVATION_EVIDENCE')
        frames['observation_mask'] = mask
        frames['not_applicable'] = mask.loc[mask.applicability.eq('NOT_APPLICABLE')].groupby('feature').patient_id.agg(set).to_dict()
        frames['topology'] = read_topology(path.parent,manifest['node_release'],baseline,frames['baseline_selection'])
    return manifest,path,frames


def hard_members(membership,identifier, *, stable_only=False):
    valid=(membership.representation_id.eq(identifier) & membership.hard_assignment & membership.mapper_covered
           & ~membership.membership_tie & membership.supported & membership.community_id.notna())
    if stable_only: valid &= membership.structural_stability_status.eq('stable')
    frame=membership.loc[valid,['patient_id','community_id','structural_stability_status']].copy()
    if frame.patient_id.duplicated().any(): raise ValueError('Nonunique eligible patient membership')
    frame['community_id']=frame.community_id.astype(int).astype(str)
    return frame


# Exact allowlist: never load sensitivity patient membership, pairwise support,
# coassignment, refits, or distance components into clinical/publication tables.
AGGREGATE_SENSITIVITY_TABLES = {
    name: f'02_graph_missingness_{name}.csv' for name in (
        'method_registry', 'cross_method_comparisons', 'method_coverage',
        'method_stability', 'distance_support_summary', 'sparse_graph_registry',
        'sparse_graph_support_summary', 'sparse_graph_stability',
        'sparse_graph_comparisons', 'focal_fix_qc', 'audit_all_representations',
        'imputation_by_type')}


def read_sensitivity_artifacts(manifest, path):
    """Read only explicitly listed aggregate diagnostics."""
    path=Path(path)
    suite=manifest.get('missingness_sensitivity')
    qc={'status':'NOT_AVAILABLE_IN_RELEASE','sources':[],
        'graph02_directory':str(path.parent),
        'estimator_version':'UNKNOWN','analysis_policy':'aggregate_only_non_defining_no_refit',
        'study_mode':manifest['study_mode'],'feature_policy':manifest['feature_policy'],
        'eligible_representation_ids':manifest['eligible_representation_ids']}
    historical = manifest.get('schema_version') != CURRENT_SCHEMA
    if historical:
        qc.update(graph02_run_id=manifest['run_id'], graph02_release_sha256=digest(path))
    if not suite or not suite.get('enabled',False): return {},qc
    if suite.get('graph03_defining') is not False:
        raise ValueError('Sensitivity lacks explicit non-defining guarantee')
    qc['estimator_version']=suite.get('estimator_version','UNKNOWN')
    entries=manifest.get('sensitivity_artifacts',[])
    tables={}
    for role,filename in AGGREGATE_SENSITIVITY_TABLES.items():
        matches=[entry for entry in entries if entry.get('artifact')==filename]
        if not matches: continue
        if len(matches)!=1: raise ValueError('Ambiguous sensitivity aggregate inventory')
        entry=matches[0]
        if entry.get('graph03_defining') is not False or entry.get('analysis_role')!='sensitivity':
            raise ValueError('Sensitivity artifact lacks explicit non-defining guarantee')
        source=safe_artifact(path.parent,entry['artifact'])
        if historical and (digest(source)!=entry.get('sha256') or entry.get('sha256')!=manifest['sha256_by_artifact'].get(entry['artifact'])):
            raise ValueError('Sensitivity aggregate SHA mismatch')
        try: frame=pd.read_csv(source)
        except pd.errors.EmptyDataError: frame=pd.DataFrame()
        private_fields=('patient_id','patient_index','patient_membership','subject_id','participant_id',
                        'coassignment','pairwise_support_internal','distance_components_internal')
        if any(token in str(column).lower() for column in frame for token in private_fields):
            raise ValueError('Patient-level data in sensitivity aggregate')
        tables[role]=frame
        qc['sources'].append({'artifact':entry['artifact'],
            **({'sha256': entry['sha256']} if historical else {}),
            'estimator_version':entry.get('estimator_version',qc['estimator_version']),
            'graph03_defining':False})
    qc['status']='AVAILABLE' if tables else 'NOT_AVAILABLE_IN_RELEASE'
    qc['missing_aggregate_tables']=[name for name in AGGREGATE_SENSITIVITY_TABLES if name not in tables]
    return tables,qc


def read_topology(directory, descriptor, baseline, selection):
    """Only the dedicated frozen full-data inventory can supply Mapper membership."""
    from ..stage02.s02_contracts import NODE_FILES
    tables = {}
    for key in ('patients','comparison','nodes','edges','support','membership'):
        path = safe_artifact(directory,NODE_FILES[key])
        tables[key] = (pd.read_parquet(path) if path.suffix=='.parquet'
                       else pd.read_csv(path,dtype={'scenario_id':str}))
    validate_topology(tables,descriptor,baseline,selection)
    return tables


def validate_topology(tables, descriptor, baseline, selection):
    modes = {'repeated_subsampling','classic_bootstrap'}
    scenarios = set(descriptor['scenario_ids'])
    universe = set(selection.patient_id)
    episodes = dict(zip(baseline.patient_id,baseline.clinical_episode_id))
    keys = dict(patients=['patient_id'],comparison=[],membership=['node_id','patient_id'],
                support=['edge_id','patient_id'],nodes=['node_id','method'],edges=['edge_id','method'])
    for name, fields in keys.items():
        frame = tables[name]
        columns = ['scenario_id',*fields]
        if (frame[columns].isna().any().any() or frame.duplicated(columns).any()
                or not set(frame.scenario_id)<=scenarios):
            raise ValueError('INVALID_OR_DUPLICATE_TOPOLOGY_KEYS')
        if 'patient_id' in fields:
            if name=='patients':
                excluded = frame.category.eq('not_eligible')
                if (not set(frame.loc[excluded,'patient_id'])<=universe-set(episodes)
                        or not set(frame.category)<={'connected','isolated_only','uncovered','not_eligible','not_estimable'}):
                    raise ValueError('INVALID_TOPOLOGY_EXCLUSION')
                frame = frame.loc[~excluded]
            if not set(frame.patient_id)<=episodes.keys() or not frame.patient_id.map(episodes).eq(frame.clinical_episode_id).all():
                raise ValueError('TOPOLOGY_OUTSIDE_FROZEN_COHORT')
    comparison = tables['comparison'].set_index('scenario_id')
    if set(comparison.index)!=scenarios or len(scenarios)!=len(descriptor['scenario_ids']):
        raise ValueError('INCOMPLETE_TOPOLOGY_REGISTRY')
    patients = tables['patients']
    if len(patients)!=len(scenarios)*len(universe):
        raise ValueError('INCOMPLETE_TOPOLOGY_POPULATION')
    members = tables['membership']
    if not members.retained.isin([True,False]).all():
        raise ValueError('INVALID_RETENTION_FLAG')
    groups = members.loc[members.retained.eq(True)].groupby(['scenario_id','node_id']).patient_id.agg(set).to_dict()
    nodes = tables['nodes']
    if set(zip(nodes.scenario_id,nodes.node_id,nodes.method)) != {(*key,m) for key in groups for m in modes}:
        raise ValueError('INCOMPLETE_NODE_STABILITY')
    support = tables['support']
    shared = support.groupby(['scenario_id','edge_id','node_a','node_b']).patient_id.agg(set).to_dict()
    edges = tables['edges']
    if set(zip(edges.scenario_id,edges.edge_id,edges.node_a,edges.node_b,edges.method)) != {
            (*key,m) for key in shared for m in modes}:
        raise ValueError('INCOMPLETE_EDGE_STABILITY')
    from collections import Counter
    degree, node_count, connected, edge_count = Counter(),Counter(),set(),Counter()
    for (sid,eid,a,b),patients_shared in shared.items():
        if (a>=b or eid!=a+'|'+b or patients_shared!=groups.get((sid,a),set()) & groups.get((sid,b),set())):
            raise ValueError('EDGE_SUPPORT_INTERSECTION_MISMATCH')
        degree.update([(sid,a),(sid,b)])
        edge_count.update((sid,p) for p in patients_shared)
    for row in edges.itertuples():
        if row.n_shared!=len(shared[row.scenario_id,row.edge_id,row.node_a,row.node_b]):
            raise ValueError('EDGE_SUPPORT_COUNT_MISMATCH')
    for key,group in groups.items():
        node_count.update((key[0],p) for p in group)
        if degree[key]:
            connected.update((key[0],p) for p in group)
    for row in nodes.itertuples():
        key = row.scenario_id,row.node_id
        if row.degree!=degree[key] or row.n_patients!=len(groups[key]):
            raise ValueError('NODE_DEGREE_OR_SUPPORT_MISMATCH')
    for row in patients.itertuples():
        key = row.scenario_id,row.patient_id
        expected = ('connected' if key in connected else 'isolated_only' if node_count[key] else
                    'uncovered' if row.patient_id in episodes else 'not_eligible')
        if expected!=row.category or row.n_nodes!=node_count[key] or row.n_edges!=edge_count[key]:
            raise ValueError('TOPOLOGY_PARTITION_MISMATCH')
    # Reconcile published dual-mode flags before interpreting them clinically.
    for frame,key in ((nodes,'node_id'),(edges,'edge_id')):
        if 'robust' in frame:
            if not frame.robust.isin([True,False]).all():
                raise ValueError('INVALID_TOPOLOGY_ROBUST_FLAG')
            for _,part in frame.groupby(['scenario_id',key],sort=False):
                if part.robust.nunique()!=1 or (part.robust.iloc[0] and not part.status.eq('stable').all()):
                    raise ValueError('INCONSISTENT_TOPOLOGY_ROBUST_FLAG')
    for name, rows in [('n_nodes',nodes),('n_edges',edges)]:
        if not comparison[name].eq(rows.groupby('scenario_id').size().reindex(comparison.index,fill_value=0)/2).all():
            raise ValueError('INCOMPLETE_TOPOLOGY_COUNTS')
