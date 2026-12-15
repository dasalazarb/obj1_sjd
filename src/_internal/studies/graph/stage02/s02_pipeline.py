"""Full Graph02 execution: prespecified experiments, QC, and immutable release."""
from copy import deepcopy
from functools import partial
from os.path import relpath
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, pairwise_distances
from src.studies.graph._pipeline import (monitor_graph, load_pipeline, config_path, output_root, scoped_output, stage_destinations, reporting_destinations, stage_outputs,
                         staged_artifact_paths, save_table, write_json, utc_now, base_parser, digest)
from . import s02_legacy as legacy
from .s02_contracts import CURRENT_SCHEMA, MANIFEST, resolve_sources, validate_release
from .s02_feature_registry import clinical_registry, construct_weights, domain_coverage, eligible_domain_map, mapping_counts, CLINICAL
from .s02_representations import build_space, Space, hierarchical_mfa
from .s02_mapper_engine import analyze, frozen_membership
from .s02_topology import Topology, FILES
from .s02_resampling import resample, match_sets
from .s02_perturbations import permute_observed, mask_control
from .s02_comparators import comparators
from .s02_decision_rules import release_decision
from .s02_reporting import figures, save_figure
from .s02_missingness import compare_coverage, run_observation_diagnostics, administrative_frame, administrative_strata
from .s02_reporting import diagnostic_figures, results_summary, privacy_inventory


def prepare_inputs(cfg):
    from src.studies.graph._baseline_preparation import read_preparation

    sources = resolve_sources(cfg)
    source_hash = digest(sources['integrated'])
    preparation = read_preparation(
        sources['integrated'], config_path(cfg['_path'], cfg['paths']['lab_group_map']),
        cfg['sensitivity'].get('feature_metadata'))
    config = deepcopy(cfg['sensitivity'])
    config['analysis_mode'] = cfg['analysis']['mode']
    config['feature_policy'] = cfg['analysis']['feature_policy']
    if config['analysis_mode']=='clinical_release':
        raise ValueError('EFFECTIVE_CLINICAL_RELEASE_APPROVAL_NOT_ESTABLISHED')
    if digest(sources['integrated']) != source_hash:
        raise ValueError('EFFECTIVE_CHANGED_DURING_PREPARATION')
    return preparation, config, sources, source_hash


@monitor_graph('02')
def run(cfg, *, root=None, preflight_only=False):
    from .s02_reconstruction_run import OWNED, load_protocol

    cfg = dict(cfg)
    profiled = '_reconstruction' in cfg
    if not profiled:
        cfg['_reconstruction'] = load_protocol(profile='full', stage='preflight' if preflight_only else 'release')
        # Explicit HPC override for the existing no-argument Full entrypoint.
        import os
        from .s02_parallel import resolve_workers
        cfg['_reconstruction'].workers = resolve_workers(os.environ.get('GRAPH02_WORKERS'))
    root = scoped_output(cfg, Path(root).resolve()) if root else output_root(cfg, '02')
    if preflight_only and not profiled:
        root /= 'preflight'
    destinations = reporting_destinations(root, not preflight_only)
    figure_prefix = Path(relpath(destinations.get('figures', root), root))

    def owned(kind, name):
        if kind == 'figures' and name in {
            '02_graph_representation_sensitivity_mapper.png',
            '02_graph_representation_sensitivity_stability.png',
            '02_graph_stable_core_overlap.png',
        }:
            return False
        return name.startswith('02_graph_') or name in {'latest_completed_02.json', '02_baseline_selection.csv'} or name in OWNED or name in FILES.values()

    with stage_outputs(destinations, owned, failure=('stage', '02_graph_failure.json'),
                       completion=root/'02_release_manifest.json', diagnostic=preflight_only,
                       obsolete_dirs=('figures','logs')) as staging:
        from threadpoolctl import threadpool_limits
        from contextlib import nullcontext
        workers = cfg['_reconstruction'].workers
        print(f'Graph02 execution workers={workers}; threads_per_parallel_worker=1', flush=True)
        with (threadpool_limits(limits=1) if workers > 1 else nullcontext()):
            status = _execute(cfg, staging['stage'], preflight_only,
                              staging.get('figures', staging['stage']), figure_prefix, staging)
    manifest = root / MANIFEST if not preflight_only and (root / MANIFEST).is_file() else None
    node_status = json.loads(manifest.read_text()).get('node_release',{}).get('reference_status') if manifest else None
    print(f'Graph02 {status}; results: {root}')
    return {'run_dir': root, 'manifest': manifest, 'execution_status': status, 'node_reference_status': node_status}


def _execute(cfg, run_dir, preflight_only, figure_dir, figure_prefix, staging):
    from src.studies.graph._baseline_preparation import BASELINE_DEFINITION, FORBIDDEN
    from .s02_reconstruction_data import typed_panel, complete_i0

    import common
    preparation, config, sources, input_hash = prepare_inputs(cfg)
    sidecar = common.step10_sidecar_base(sources['integrated'])
    companions = {role:sidecar.with_name(name) for role,name in
                  [('context','10_integrated_longitudinal_context.parquet'),('registry','10_variable_registry.csv')]}
    companion_hashes = {role:dict(path=str(path),sha256=digest(path)) for role,path in companions.items() if path.is_file()}
    master, baseline = preparation.master, preparation.baseline
    baseline = baseline.drop(columns=[c for c in baseline if FORBIDDEN.search(c)])
    manifest, values = preparation.manifest, preparation.values
    governance = {'clinical_validation':'not_established'}
    baseline_summary = preparation.summary()
    save_table(run_dir/'02_baseline_selection.csv', preparation.selection)
    snapshot_columns = ['patient_id','clinical_episode_id','clinical_baseline_episode_id',
        'clinical_anchor_date','clinical_baseline_date','clinical_visit_number','is_clinical_baseline','graph_baseline_selected',
        'demo__protocol', *preparation.typed, *cfg['validation']['longitudinal_endpoints']]
    snapshot = baseline.loc[:, [c for c in dict.fromkeys(snapshot_columns) if c in baseline]]
    save_table(run_dir/'02_graph_baseline_raw.csv', snapshot)
    protocol = cfg['_reconstruction']
    settings = {**cfg['experiments'], 'workers':protocol.workers}
    seed = config['random_seed'] = protocol.seed
    n = len(baseline)
    families={row.feature:legacy.family_name(row.family) for row in manifest.loc[manifest.included].itertuples()}
    try:
        primary,_,_=legacy.select_features(values,families,'S3',config,manifest)
    except ValueError as exc:
        if 'fewer than two features after selection' not in str(exc):
            raise
        primary = ()
    registry=clinical_registry(manifest,cfg['clinical_domains'],primary)
    write_json(run_dir/'02_graph_preflight.json',{'status':'PASS','n_patients':n,'n_features':len(values),
        'analysis_mode':cfg['analysis']['mode'],'feature_policy':cfg['analysis']['feature_policy'],
        'effective_sha256':input_hash, 'baseline_selection':baseline_summary, **governance})
    save_table(run_dir/'02_graph_clinical_domain_registry.csv',registry)
    mapping_error=None
    try:
        lab_frame=legacy.load_lab_group_map(config_path(cfg['_path'],cfg['paths']['lab_group_map']))
        lab_groups=legacy.lab_group_lookup(lab_frame)
    except (OSError,ValueError) as exc:
        mapping_error=str(exc); lab_groups={}
        lab_frame=pd.DataFrame(columns=['lab','s4_group','s4_subgroup','mapping_status'])
    selected_labs = manifest.loc[manifest.family.eq('lab') & manifest.included]
    feature_to_lab = {r.feature:legacy.canonical_lab_name(r.lab) for r in selected_labs.itertuples()}
    new_groups = {feature_to_lab[r.feature]: r.lab_group for r in selected_labs.itertuples()}
    lab_frame = lab_frame.loc[~lab_frame.lab.isin(new_groups)]
    lab_frame = pd.concat([lab_frame, pd.DataFrame([
        dict(lab=lab, s4_group=group, s4_subgroup=group, mapping_status='MAPPED')
        for lab,group in sorted(new_groups.items())])], ignore_index=True)
    lab_groups.update(new_groups)
    from .s02_reconstruction_run import ReconstructionStudy, attach_evidence
    if not protocol.source_hashes:
        protocol.source_hashes.update(integrated=input_hash,
            lab_group_map=digest(config_path(cfg['_path'],cfg['paths']['lab_group_map'])))
    reconstruction = ReconstructionStudy(protocol,values,baseline,master,registry,manifest,families,
        config,lab_frame,lab_groups,feature_to_lab,sources,cfg['_config_sha256'],preparation)
    if preflight_only:
        reconstruction.preflight()
        reconstruction.write(run_dir)
        return 'PREFLIGHT_ONLY'
    if protocol.stage=='diagnostics':
        reconstruction.preflight()
        from .s02_pre_full_diagnostics import run_diagnostics
        run_diagnostics(reconstruction)
        if digest(sources['integrated']) != input_hash:
            raise ValueError('EFFECTIVE_CHANGED_DURING_GRAPH02_DIAGNOSTICS')
        reconstruction.write(run_dir)
        return 'PARTIAL_OR_EXPLORATORY'
    if not protocol.includes('release'):
        reconstruction.run(run_dir, {}, [], [], figure_dir, figure_prefix, settings['mapper_grid'])
        return 'PARTIAL_OR_EXPLORATORY'

    topology = reconstruction.topology = Topology(baseline,preparation.selection,registry,settings,protocol.profile)
    experiments=[]; results={}; selection=[]; feature_sets=[]; weights=[]; coverage=[]
    attempts=[]; stability=[]; matches=[]; refit_membership=[]; legacy_members=[]; member_rows=[]; negative=[]; comparator_rows=[]
    nodes=[]; edges=[]; dictionary=[]; pair_rows=[]; logs=[]; qc_by_id={}
    stable_ids={}; memberships={}

    def record(identifier,kind,status='COMPLETE',reason='',**more):
        row={'experiment_id':identifier,'kind':kind,'status':status,'reason':reason,'n_patients':n,**more}
        experiments.append(row)
        logs.append({'event':'experiment_completed','time_utc':utc_now(),**row})
        return row

    refit_evidence = reconstruction.evidence

    def select_and_fit(identifier,draw=None,exclude=None,custom_values=None,effective_config=None):
        effective_config=effective_config or config
        scenario={'R0':'S3','R1':'S4','R2':'S3','R3':'S3','R4':'S3'}.get(identifier,identifier)
        source=custom_values if custom_values is not None else values
        sample_baseline=baseline
        if draw is not None:
            source={name:s.iloc[draw].reset_index(drop=True) for name,s in source.items()}
            sample_baseline=baseline.iloc[draw].reset_index(drop=True)
        if exclude: source={name:s for name,s in source.items() if name not in exclude}
        if identifier=='R2':
            gate='clinically_approved' if cfg['analysis']['mode']=='clinical_release' else 'exploratory_technical_eligible'
            allowed=set(registry.loc[registry[gate],'feature'])
            source={name:s for name,s in source.items() if name in allowed}
        chosen,cov,red=legacy.select_features(source,families,scenario,effective_config,manifest)
        raw=pd.DataFrame(chosen,index=sample_baseline.index)
        if len(raw.columns)<2: raise ValueError('INSUFFICIENT_SELECTED_FEATURES')
        if scenario=='S4':
            if mapping_error: raise ValueError('S4_MAPPING_NOT_AVAILABLE')
            legacy.validate_s4_mapping(source,families,lab_frame,feature_to_lab,set(chosen),require_all=True)
        # The frozen reference and its refits use I0 on typed constructs.
        fit_baseline = sample_baseline.assign(patient_id=sample_baseline.index.astype(str))
        bundle = typed_panel(raw, registry, fit_baseline, list(raw))
        if refit_evidence is not None:
            identities = pd.DataFrame({'patient_id':sample_baseline.patient_id,
                                       'refit_row':fit_baseline.patient_id})
            evidence = identities.merge(refit_evidence, on='patient_id', how='inner')
            evidence = evidence.drop(columns='patient_id').rename(columns={'refit_row':'patient_id'})
            bundle = attach_evidence(bundle, evidence)
        completed, encoded = complete_i0(bundle, list(raw))
        space=build_space(identifier,encoded.reset_index(drop=True),families,effective_config,registry,manifest,
                          completed.reset_index(drop=True),lab_groups,feature_to_lab,retain_transform=identifier in ('R0','S3') and draw is None)
        space.n_imputed = (completed.notna() & ~bundle.observed).sum(axis=1).to_numpy()
        space.raw = raw[space.features]
        return space,cov,red

    def refit(identifier,**kwargs):
        return lambda draw:select_and_fit(identifier,draw,**kwargs)[0]

    def evaluate_resampling(identifier,space,mapped, *, method='repeated_subsampling',budget=None,
                            preliminary=False,effective_config=None,fit=None,experiment_id=None):
        effective_config=effective_config or config
        result=resample(mapped['community_sets'],n,fit or refit(identifier,effective_config=effective_config),
            partial(analyze,config=effective_config),settings,seed=seed,identifier=experiment_id or identifier,
            method=method,replicates=budget,preliminary=preliminary,
            topology=topology.scenarios.get(experiment_id or identifier))
        attempts.extend(result['attempts']); stability.extend(result['stability']); matches.extend(result['alignments'])
        for row in result['assignments']:
            patient=baseline.patient_id.iloc[row.pop('patient_index')]
            refit_membership.append({**row,'patient_id':patient})
        if not preliminary and method=='repeated_subsampling':
            for a in range(n):
                for b in range(a+1,n):
                    denom=int(result['pair_denom'][a,b])
                    pair_rows.append({'representation_id':identifier,'patient_a':baseline.patient_id.iloc[a],
                        'patient_b':baseline.patient_id.iloc[b],'n_evaluable':denom,'n_coassigned':int(result['pair_same'][a,b]),
                        'coassignment_fraction':result['pair_same'][a,b]/denom if denom else np.nan})
        record((experiment_id or identifier)+'/'+method,'resampling','COMPLETE' if result['qc_pass'] else 'FAILED',
               '' if result['qc_pass'] else 'INSUFFICIENT_SUCCESSFUL_REFITS',n_requested=result['n_requested'],n_success=result['n_success'],phase='preliminary' if preliminary else 'final')
        return result

    identifiers=[*settings['legacy_scenarios'],*settings['representations']]
    for identifier in identifiers:
        try:
            if identifier=='R0' and 'S3' in results:
                space=results['S3']['space']; cov=results['S3']['coverage']; red=results['S3']['redundancy']
            elif identifier=='R1' and 'S4' in results:
                space=results['S4']['space']; cov=results['S4']['coverage']; red=results['S4']['redundancy']
            else:
                space,cov,red=select_and_fit(identifier)
            mapped=analyze(space,config,audit=True)
            results[identifier]={'space':space,'mapped':mapped,'coverage':cov,'redundancy':red}
            coverage.extend(domain_coverage(space.raw,registry,identifier))
            weights.extend({'representation_id':identifier,**r} for r in space.weights.to_dict('records'))
            selected=set(space.features)
            for r in manifest.itertuples():
                feature_sets.append({'scenario':identifier,'representation_id':identifier,'feature':r.feature,
                    'source_column':r.source_column,'family':r.family,'included':r.feature in selected,
                    'role':'defining' if r.feature in selected else 'not_in_embedding',
                    'semantic_feature_id':r.source_column,'encoding':r.encoding})
            audit=manifest.copy(); audit['scenario']=identifier; audit['included_pca']=audit.feature.isin(selected)
            audit['coverage_pass']=audit.feature.map(cov.set_index('feature').included_after_coverage_filter).eq(True)
            audit['redundancy_pass']=~audit.feature.isin(red.feature_removed)
            selection.append(audit)
            evidence='APPROVED' if identifier=='R2' and registry.loc[registry.feature.isin(space.features),'clinically_approved'].all() else 'EXPLORATORY_PROVISIONAL' if identifier=='R2' else 'TECHNICAL_REFERENCE_OR_SENSITIVITY'
            record(identifier,'representation',method=space.method,n_features=len(space.raw.columns),evidence_level=evidence,
                **mapping_counts(registry,space.features),
                mapper_coverage=float(mapped['covered'].mean()),n_nodes=len(mapped['nodes']),n_communities=len(mapped['community_sets']))
            # R0 and R1 reuse identical full fits, not duplicate stability estimates.
            if identifier in {'S3','S4'}: continue
            topology.capture(identifier,space,mapped,representation=identifier,method='I0',panel='HISTORICAL',
                             kind='historical',imputed=space.n_imputed)
            primary_budget=identifier in settings['final_representation_ids'] and (
                protocol or identifier!='R3' or (mapped['covered'].mean()>=settings['minimum_mapper_coverage'] and len(mapped['communities'])>0))
            budget=int(settings['final_subsampling_replicates'] if primary_budget else settings['secondary_subsampling_replicates'])
            topology.scenarios[identifier]['meta'].update(
                resampling_comparison_group='PRIMARY_PAIRED' if primary_budget else 'SECONDARY_EXPLORATORY',
                planned_subsampling_replicates=budget,
                planned_bootstrap_replicates=(int(settings['bootstrap_replicates'] if primary_budget else min(settings['bootstrap_replicates'],settings['secondary_bootstrap_replicates']))
                                              if settings['run_separate_classic_bootstrap_sensitivity'] else 0))
            boot=evaluate_resampling(identifier,space,mapped,budget=budget)
            qc_by_id[identifier]=boot['qc_pass']
            statuses={row['community_id']:'stable' if row['stable'] else 'provisional' if boot['qc_pass'] else 'QC_FAILED' for row in boot['stability']}
            member_rows.extend(frozen_membership(identifier,baseline,mapped,statuses))
            for c,group in enumerate(mapped['community_sets']):
                dictionary.append({'representation_id':identifier,'community_id':c,'n_patients_node_union':len(group),
                    'supported':bool(mapped['supported'][c]),'structural_stability_status':statuses.get(c,'not_evaluated'),
                    'object_type':'community','branch_algorithm':None})
            legacy_frame=legacy.patient_membership(identifier,baseline,mapped,include_population=False)
            memberships[identifier]=legacy_frame
            legacy_members.append(legacy_frame)
            for node,patients in mapped['nodes'].items():
                component=next(i for i,s in enumerate(mapped['components']) if node in s)
                community=next(i for i,s in enumerate(mapped['communities']) if node in s)
                for i in sorted(patients):
                    nodes.append({'representation_id':identifier,'node_id':node,'patient_id':baseline.patient_id.iloc[i],
                        'node_support':len(patients),'connected_component':component,'community_id':community})
            for a,b,attr in mapped['nerve'].edges(data=True):
                edges.append({'representation_id':identifier,'source_node':a,'target_node':b,'weight':attr.get('weight',np.nan),'weight_type':'patient_jaccard'})
            if settings['run_separate_classic_bootstrap_sensitivity']:
                evaluate_resampling(identifier,space,mapped,method='classic_bootstrap',budget=int(settings['bootstrap_replicates'] if primary_budget else min(settings['bootstrap_replicates'],settings['secondary_bootstrap_replicates'])))
        except (ValueError,np.linalg.LinAlgError) as exc:
            record(identifier,'representation','NOT_ESTIMABLE',str(exc))
    if 'R0' not in results:
        raise RuntimeError('GRAPH02_PRIMARY_CONSTRUCTION_FAILED')

    # S3/R0 and S4/R1 are exact aliases; retain historical identifiers and schemas.
    for old,new in [('S3','R0'),('S4','R1')]:
        if new in memberships:
            frame=memberships[new].copy(); frame['scenario']=old; legacy_members.append(frame); memberships[old]=frame
            for row in list(member_rows):
                if row['representation_id']==new: member_rows.append({**row,'representation_id':old})
    reference=results['R0']; base_space=reference['space']; base_map=reference['mapped']

    comparisons=[]; perturbations={}
    def perturbation(identifier,space,mapped=None,kind='perturbation',fit=None):
        mapped=mapped or analyze(space,config,audit=True)
        if kind not in ('negative_control','legacy_mixed_observation_admin_control'):
            actual = results['R3']['space'] if identifier=='D4' else space
            control = kind.startswith('observation_')
            topology.capture(identifier, actual, mapped,representation=identifier,method='MASK' if control else 'I0',
                panel='SENSITIVITY',kind=kind,imputed=getattr(actual,'n_imputed',None),
                sources=[] if control else None)
        comparison=compare_coverage(base_map,mapped,int(settings.get('minimum_comparison_patients',10)))
        comparison['comparison_status']=comparison.pop('status'); comparison['comparison_reason']=comparison.pop('reason')
        row=record(identifier,kind,mapper_coverage=float(mapped['covered'].mean()),
                   n_nodes=len(mapped['nodes']),fragmentation=len(mapped['components'])/max(1,len(mapped['nodes'])),
                   n_communities=len(mapped['community_sets']),**comparison)
        comparisons.append(row); perturbations[identifier]={'space':space,'mapped':mapped}
        if fit is not None and settings['run_resampling']:
            paired_control = kind=='observation_control' and identifier.split('/')[0] in {'N2a','N2b','N2c','N2d'}
            budget = int(settings['final_subsampling_replicates'] if paired_control else settings['secondary_subsampling_replicates'])
            if identifier in topology.scenarios:
                meta = topology.scenarios[identifier]['meta']
                meta.update(resampling_comparison_group='PRIMARY_PAIRED' if paired_control else 'SECONDARY_EXPLORATORY',
                            planned_subsampling_replicates=budget,
                            planned_bootstrap_replicates=int(settings['bootstrap_replicates']) if paired_control else 0)
            evaluate_resampling(identifier,space,mapped,fit=fit,budget=budget)
            if paired_control:
                evaluate_resampling(identifier,space,mapped,fit=fit,method='classic_bootstrap',budget=int(settings['bootstrap_replicates']))
        return row

    if settings['run_lens_distance_sensitivity']:
        completed_reference = base_space.legacy_rep.raw
        reference_weights = construct_weights(registry,completed_reference.columns)
        perturbation('D1',base_space,base_map,'lens_distance')
        for identifier in ('D2','D3','D4','D5','D6'):
            try:
                if identifier=='D2':
                    meta=eligible_domain_map(registry,list(base_space.raw),purpose=cfg['analysis']['mode'])
                    scores=[]
                    for _,part in meta.groupby('clinical_domain'):
                        block=completed_reference[part.index]
                        scores.append(block.sub(block.mean()).div(block.std().replace(0,np.nan)).mean(axis=1).fillna(0).to_numpy())
                    if len(scores)<2: raise ValueError('DOMAIN_LENS_REQUIRES_TWO_ELIGIBLE_DOMAINS')
                    mapped=analyze(base_space,config,audit=True,lens=np.column_stack(scores)[:,:2])
                elif identifier=='D3':
                    full,_,_=legacy.prepare_matrix(completed_reference,families,True,weights=reference_weights)
                    mapped=analyze(base_space,config,audit=True,distance=pairwise_distances(full))
                elif identifier=='D4':
                    if 'R3' not in results: raise ValueError('GOWER_NOT_ESTIMABLE')
                    mapped=results['R3']['mapped']
                elif identifier=='D5':
                    try: import umap
                    except ImportError as exc: raise ValueError('OPTIONAL_UMAP_DEPENDENCY_UNAVAILABLE') from exc
                    for lens_seed in settings['umap_seeds']:
                        lens=umap.UMAP(n_components=2,random_state=int(lens_seed)).fit_transform(base_space.cluster)
                        perturbation(f'D5/seed_{lens_seed}',base_space,analyze(base_space,config,audit=True,lens=lens),'lens_distance')
                    continue
                else:
                    for dimension in settings['pca_dimensions']:
                        matrix,_,_=legacy.prepare_matrix(completed_reference,families,True,weights=reference_weights)
                        dim=min(int(dimension),len(matrix)-1,matrix.shape[1])
                        x=PCA(n_components=dim,random_state=seed).fit_transform(matrix)
                        space=Space(base_space.raw,x[:,:2],x,pairwise_distances(x),pd.DataFrame(),'PCA_fixed',list(base_space.raw))
                        perturbation(f'D6/components_{dimension}',space,kind='lens_distance')
                    continue
                perturbation(identifier,base_space,mapped,'lens_distance')
            except (ValueError,np.linalg.LinAlgError) as exc:
                record(identifier,'lens_distance','NOT_ESTIMABLE',str(exc))
    if settings['run_mapper_grid']:
        grid=settings['mapper_grid']
        for representation in grid['representations']:
            for cubes in grid['n_cubes']:
                for overlap in grid['perc_overlap']:
                    identifier=f'T/{representation}/c{cubes}/o{overlap}'
                    if representation not in results:
                        record(identifier,'mapper_grid','NOT_ESTIMABLE','REPRESENTATION_UNAVAILABLE'); continue
                    effective=deepcopy(config); effective['mapper'].update(n_cubes=int(cubes),perc_overlap=float(overlap))
                    space=results[representation]['space']
                    try:
                        mapped=analyze(space,effective,audit=True)
                        row=perturbation(identifier,space,mapped,'mapper_grid')
                        boot=evaluate_resampling(representation,space,mapped,budget=int(settings['preflight_replicates']),
                            preliminary=True,effective_config=effective,experiment_id=identifier)
                        row['preliminary_qc']='PASS' if boot['qc_pass'] else 'QC_FAILED'
                        row['eligible_for_final']='prespecified_reference_only' # no outcome-driven selection
                    except (ValueError,np.linalg.LinAlgError) as exc:
                        record(identifier,'mapper_grid','NOT_ESTIMABLE',str(exc))
        for i,local in enumerate(settings['local_sensitivity']):
            effective=deepcopy(config); effective['mapper'].update(local)
            try: perturbation(f'T/local_{i}',base_space,analyze(base_space,effective,audit=True),'mapper_local')
            except ValueError as exc: record(f'T/local_{i}','mapper_local','NOT_ESTIMABLE',str(exc))
    if settings['run_domain_and_family_ablations']:
        demography = set(registry.loc[registry.clinical_domain.eq('DEMOGRAPHY'),'feature'])
        for family in legacy.FAMILY_ORDER:
            excluded={c for c in values if families[c]==family and c not in demography}
            try:
                if not excluded: raise ValueError('FAMILY_ABSENT')
                space,_,_=select_and_fit('R0',exclude=excluded)
                perturbation(f'A2/{family}',space,kind='family_ablation',fit=refit('R0',exclude=excluded))
            except (ValueError,np.linalg.LinAlgError) as exc: record(f'A2/{family}','family_ablation','NOT_ESTIMABLE',str(exc))
        for domain in sorted(set(registry.clinical_domain) & CLINICAL - {'DEMOGRAPHY'}):
            excluded=set(registry.loc[registry.clinical_domain.eq(domain),'feature'])
            try:
                if not excluded: raise ValueError('DOMAIN_ABSENT_OR_UNMAPPED')
                if domain not in CLINICAL: continue
                eligible_domain_map(registry,sorted(excluded),purpose=cfg['analysis']['mode'])
                space,_,_=select_and_fit('R0',exclude=excluded)
                perturbation(f'A1/{domain}',space,kind='domain_ablation',fit=refit('R0',exclude=excluded))
            except (ValueError,np.linalg.LinAlgError) as exc: record(f'A1/{domain}','domain_ablation','NOT_ESTIMABLE',str(exc))
        constructs = {
            'unstimulated_whole_saliva':registry.source_column.eq('ext__salivary_flow_unstimulated'),
            'ocular_schirmer':registry.source_column.eq('ext__ocular_schirmer_min'),
            'SF36_INSTRUMENT':registry.subdomain.eq('SF36'),
        }
        for construct, selected in constructs.items():
            excluded = set(registry.loc[selected,'feature'])
            try:
                if not excluded.intersection(base_space.features): raise ValueError('CONSTRUCT_ABSENT_FROM_REFERENCE')
                space,_,_=select_and_fit('R0',exclude=excluded)
                perturbation('A6/'+construct,space,kind='construct_ablation',fit=refit('R0',exclude=excluded))
            except (ValueError,np.linalg.LinAlgError) as exc: record('A6/'+construct,'construct_ablation','NOT_ESTIMABLE',str(exc))
        try:
            valid_units=set(manifest.loc[manifest.unit_review_status.isin(['valid','harmonized','approved']),'feature'])
            reduced={c:v for c,v in values.items() if c in valid_units and v.notna().all()}
            space,_,_=select_and_fit('R0',custom_values=reduced)
            perturbation('A3/unit_valid_complete_panel',space,kind='panel_ablation')
        except (ValueError,np.linalg.LinAlgError) as exc: record('A3/unit_valid_complete_panel','panel_ablation','NOT_ESTIMABLE',str(exc))
        diagnostic=set(registry.loc[registry.subdomain.eq('DIAGNOSTIC_CLASSIFICATION'),'feature'])
        if diagnostic:
            try: perturbation('A4/diagnostic_features',select_and_fit('R0',exclude=diagnostic)[0],kind='diagnostic_ablation')
            except ValueError as exc: record('A4/diagnostic_features','diagnostic_ablation','NOT_ESTIMABLE',str(exc))
        else: record('A4/diagnostic_features','diagnostic_ablation','NOT_ESTIMABLE','NO_APPROVED_DIAGNOSTIC_FEATURE_ROLE_MAP')
    observation_validation = {**cfg['validation'], 'confounders':['demo__protocol']}
    if settings['run_negative_controls']:
        for r in range(int(settings['negative_control_replicates'])):
            identifier=f'N1/permutation_{r}'
            try:
                # Permute exact source variables jointly across their encoded levels.
                raw=pd.DataFrame(values); rng=np.random.default_rng(seed+r)
                for source,part in manifest.loc[manifest.feature.isin(raw)].groupby('source_column'):
                    cols=part.feature.tolist(); observed=raw[cols].notna().all(axis=1)
                    raw.loc[observed,cols]=raw.loc[observed,cols].to_numpy()[rng.permutation(int(observed.sum()))]
                space,_,_=select_and_fit('R0',custom_values={c:raw[c] for c in raw})
                negative.append(perturbation(identifier,space,kind='negative_control'))
            except ValueError as exc: negative.append(record(identifier,'negative_control','NOT_ESTIMABLE',str(exc)))
        try:
            date=cfg['validation']['date_column']
            if date in baseline:
                baseline['graph__era']=pd.to_datetime(baseline[date],errors='coerce').dt.year//5*5
            raw=mask_control(base_space.raw,baseline,[*observation_validation['confounders'],'graph__era'])
            if len(raw.columns)<2: raise ValueError('NO_VARIABLE_OBSERVATION_PROCESS')
            rep=legacy.fit_embedding(raw,{c:'CLINICAL' for c in raw},'S2',config)
            space=Space(raw,rep.embedding[:,:2],rep.embedding,pairwise_distances(rep.embedding),pd.DataFrame(),'missingness_admin',list(raw),rep)
            negative.append(perturbation('N2/missingness_protocol_era',space,kind='legacy_mixed_observation_admin_control'))
        except ValueError as exc: negative.append(record('N2/missingness_protocol_era','negative_control','NOT_ESTIMABLE',str(exc)))
        date=cfg['validation']['date_column']
        admin,_,admin_sources=administrative_frame(baseline,observation_validation['confounders'],date)
        for item in admin_sources.loc[admin_sources.status.eq('NOT_ESTIMABLE')].to_dict('records'):
            negative.append(record('N3/'+item['requested'],'administrative_stratum','NOT_ESTIMABLE',item['reason']))
        for column in admin:
            strata=administrative_strata(admin[column],column,int(settings['minimum_stratum_patients']))
            for level,idx in strata.groupby(strata,dropna=True).groups.items():
                # Logs use a level index, never a patient identifier or raw protocol value.
                identifier=f'N3/{column}/stratum_{len(negative)}'
                if len(idx)<int(settings['minimum_stratum_patients']):
                    negative.append(record(identifier,'administrative_stratum','NOT_ESTIMABLE','INSUFFICIENT_STRATUM_PATIENTS',n_stratum=len(idx))); continue
                try:
                    positions=np.array(list(idx),int); space=refit('R0')(positions); mapped=analyze(space,config)
                    negative.append(record(identifier,'administrative_stratum',n_stratum=len(idx),
                        mapper_coverage=float(mapped['covered'].mean()),mean_pairwise_distance=float(space.distance[np.triu_indices(len(idx),1)].mean())))
                except ValueError as exc: negative.append(record(identifier,'administrative_stratum','NOT_ESTIMABLE',str(exc)))
        record('N4/selection_knowledge_date','administrative_control','NOT_ESTIMABLE','NO_APPROVED_BASELINE_SELECTION_KNOWLEDGE_DATE_CONTRAST')
    observation=run_observation_diagnostics(base_space.raw,registry,baseline,base_map,config,settings,
        observation_validation,run_dir,perturbation,record,refit('R0'),legacy_fusion=False)
    for identifier,item in results.items():
        if identifier=='R0': continue
        comparison=compare_coverage(base_map,item['mapped'],int(settings.get('minimum_comparison_patients',10)))
        comparisons.append({'experiment_id':identifier,**comparison})
    save_table(run_dir/'02_graph_comparison_denominators.csv',comparisons)
    save_table(run_dir/'02_graph_domain_ablation_summary.csv',[r for r in experiments if r['experiment_id'].startswith(('A1/','A2/','A6/'))])
    registry['included_R2']=registry.feature.isin(results['R2']['space'].features if 'R2' in results else [])
    registry.loc[registry.exploratory_technical_eligible & ~registry.included_R2,'exclusion_reason']='NOT_SELECTED_IN_R2_REFIT_OR_REPRESENTATION_NOT_ESTIMABLE'
    save_table(run_dir/'02_graph_clinical_feature_mapping_audit.csv',registry)
    unmapped=registry.loc[registry.selected_in_primary & registry.clinical_domain.eq('UNMAPPED')].copy()
    save_table(run_dir/'02_graph_unmapped_selected_features.csv',unmapped)
    save_table(run_dir/'02_graph_domain_contributions.csv',[r for r in weights if r['representation_id']=='R2'])
    save_table(run_dir/'02_graph_clinical_domain_map_summary.csv',[
        dict(clinical_domain=domain,n_original_sources=part.source_column.nunique(),n_encoded_features=len(part),
            n_unique_constructs=part.derivation_group.nunique(),n_approved_sources=part.loc[part.clinically_approved,'source_column'].nunique(),
            n_technical_eligible_sources=part.loc[part.exploratory_technical_eligible,'source_column'].nunique(),
            n_selected_R0=int(part.selected_in_primary.sum()),n_selected_R2=int(part.included_R2.sum()))
        for domain,part in registry.groupby('clinical_domain')])
    if settings['run_structural_comparators']:
        comparator_rows=comparators(base_space,base_map,settings,seed,refit('R0'))
        for row in comparator_rows: record(f'C/{row["method"]}/k{row["k"]}','structural_comparator',**{k:v for k,v in row.items() if k not in {'method','k','n_patients'}})
    # Global one-to-one alignment on a common, explicitly frozen patient universe.
    alignments=[]
    for identifier,item in results.items():
        if identifier=='R0': continue
        matched,scores=match_sets(base_map['community_sets'],item['mapped']['community_sets'])
        alignments.extend({'reference_representation_id':'R0','representation_id':identifier,**row,'n_patients_common':n} for row in matched)
    # Additive sensitivity suite uses frozen full-reference panels and its own
    # refits/artifacts. Historical memberships, summaries and budgets stay intact.
    reconstruction_release = reconstruction.run(
        run_dir,results,negative,experiments,figure_dir,figure_prefix,settings['mapper_grid'])
    missingness_study = {'enabled':False,'analysis_role':'sensitivity','graph03_defining':False,
                         'estimator_version':'graph02.reconstruction.v2','schema_version':'graph02.reconstruction.v2',
                         'statuses':{},'artifacts':[]}
    primary_rows=[r for r in stability if r['representation_id']=='R0' and r['method']=='repeated_subsampling' and r['phase']=='final']
    stable_count=sum(r['stable'] and base_map['supported'][r['community_id']] for r in primary_rows)
    primary_qc=qc_by_id.get('R0',False)
    limitations=sorted({r['reason'] for r in experiments if r['status']=='NOT_ESTIMABLE'})
    limitations.extend('FAILED_EXPERIMENT/'+r['experiment_id'] for r in experiments if r['status']=='FAILED')
    if len(unmapped): limitations.append('SELECTED_UNMAPPED_FEATURES/'+str(len(unmapped)))
    if 'R2' in results and not registry.loc[registry.included_R2,'clinically_approved'].all(): limitations.append('R2_EXPLORATORY_PROVISIONAL_PENDING_CLINICAL_APPROVAL')
    if registry.loc[registry.included_R2,'technical_exceptions'].ne('').any(): limitations.append('R2_TECHNICAL_EXCEPTIONS_RECORDED_IN_MAPPING_AUDIT')
    if not observation['reason_audit_complete']: limitations.append('UNRESOLVED_COVERAGE_REASONS')
    if float(base_map['covered'].mean())<float(settings['minimum_mapper_coverage']):
        limitations.append('LOW_PRIMARY_MAPPER_COVERAGE')
    fragmentation=len(base_map['components'])/max(1,len(base_map['nodes']))
    if fragmentation>float(settings['maximum_fragmentation']):
        limitations.append('HIGH_PRIMARY_FRAGMENTATION')
    null_metrics=[r for r in negative if r.get('status')=='COMPLETE' and 'n_communities' in r]
    artifact_risk=any(r.get('ari_primary',0)>=.8 or (r['experiment_id'].startswith('N1') and r.get('n_communities',0)>=len(base_map['community_sets']) and r.get('mapper_coverage',0)>=float(base_map['covered'].mean())) for r in null_metrics)
    release_status,reasons=release_decision(primary_built=True,primary_qc=primary_qc,stable_count=stable_count,
        mode=cfg['analysis']['mode'],limitations=limitations,artifact_risk=artifact_risk)
    if release_status=='QC_FAILED':
        from .s02_reconstruction_run import MANIFEST as RECONSTRUCTION_MANIFEST
        reconstruction_release.update(release_status='PARTIAL_OR_EXPLORATORY',reference_status='QC_FAILED',
                                      reference_reasons=reasons)
        write_json(run_dir / RECONSTRUCTION_MANIFEST,reconstruction_release)
        # No partial primary refit may displace the last valid transaction.
        raise RuntimeError('GRAPH02_PRIMARY_REFIT_QC_FAILED')
    eligible=[i for i in ['R0','R2','R1','R3','R4'] if i in results and qc_by_id.get(i,False)]
    execution_status='PARTIAL' if any(r['status']=='FAILED' for r in experiments) else 'COMPLETE_WITH_LIMITATIONS' if limitations else 'COMPLETE'
    save_table(run_dir/'02_graph_feature_sets.csv',feature_sets)
    role_rows=[]
    for row in feature_sets:
        role_rows.append({**row,'validation_role':'defining' if row['included'] else 'unavailable',
            'feature_policy':cfg['analysis']['feature_policy']})
    save_table(run_dir/'02_graph_feature_role_manifest.csv',role_rows)
    save_table(run_dir/'02_graph_feature_selection_audit.csv',pd.concat(selection,ignore_index=True))
    save_table(run_dir/'02_graph_domain_weight_audit.csv',weights)
    save_table(run_dir/'02_graph_domain_coverage.csv',coverage)
    save_table(run_dir/'02_graph_patient_membership.csv',member_rows)
    save_table(run_dir/'02_graph_mapper_nodes.csv',nodes,['representation_id','node_id','patient_id','node_support','connected_component','community_id'])
    save_table(run_dir/'02_graph_mapper_edges.csv',edges,['representation_id','source_node','target_node','weight','weight_type'])
    save_table(run_dir/'02_graph_community_dictionary.csv',dictionary,['representation_id','community_id','n_patients_node_union','supported','structural_stability_status','object_type','branch_algorithm'])
    save_table(run_dir/'02_graph_resampling_replications.csv',attempts)
    stable_frame=save_table(run_dir/'02_graph_community_stability.csv',stability,['representation_id','community_id','method','phase','n_requested','n_success','n_evaluable','stability','ci_low','ci_high','qc_status','stable'])
    save_table(run_dir/'02_graph_resampling_matching.csv',matches)
    save_table(run_dir/'02_graph_refit_membership.csv',refit_membership,['representation_id','replicate_id','seed','patient_id','candidate_community_id','reference_community_id','matching_jaccard'])
    save_table(run_dir/'02_graph_coassignment.csv',pair_rows)
    save_table(run_dir/'02_graph_cross_representation_alignment.csv',alignments)
    save_table(run_dir/'02_graph_negative_controls.csv',negative)
    save_table(run_dir/'02_graph_method_comparators.csv',comparator_rows)
    node_release,node_frames = topology.write(run_dir,reconstruction.tables['benchmark'],
        cfg['missingness_methods']['factorial_missingness_v3']['validation'])
    from .s02_node_report import report
    node_release['report'] = report('02', staging, node_frames, node_release)
    node_release['companions'] = companion_hashes
    comparison = node_frames['comparison']
    registry_rows = pd.DataFrame(experiments).merge(comparison.drop(columns=['n_nodes','n_features','method'],errors='ignore'),
        how='outer',on='experiment_id',validate='many_to_one',suffixes=('','_node'))
    registry_rows.loc[registry_rows.scenario_id.notna() & registry_rows.status.isna(),'status'] = 'COMPLETE'
    registry_rows['kind'] = registry_rows.kind.fillna(registry_rows.analysis_role)
    save_table(run_dir/'02_graph_experiment_registry.csv',registry_rows)
    legacy_observation=[]
    for i,p in enumerate(baseline.patient_id):
        for family in legacy.FAMILY_ORDER:
            cols=[c for c in base_space.raw if families[c]==family]
            legacy_observation.append({'patient_id':p,'representation_id':'R0','family':family,'n_features':len(cols),
                'n_observed':int(base_space.raw.iloc[i][cols].notna().sum()),'mapper_covered':bool(base_map['covered'][i])})
    for row in preparation.selection.loc[~preparation.selection.eligible].itertuples():
        legacy_observation.append(dict(representation_id='R0', patient_id=row.patient_id,
                             status='NOT_ELIGIBLE_CLINICAL_SUPPORT', reason=row.reason))
    save_table(run_dir/'02_graph_coverage_and_missingness.csv',legacy_observation)
    decision=[{'gate':'primary_refit_qc','passed':primary_qc},{'gate':'primary_coverage','passed':base_map['covered'].mean()>=settings['minimum_mapper_coverage']},
        {'gate':'stable_supported_communities','passed':stable_count>0},{'gate':'administrative_artifact_caution','passed':not artifact_risk}]
    save_table(run_dir/'02_graph_decision_table.csv',decision)
    # Preserve historical names alongside the normalized release tables.
    summary=[]
    for identifier,item in results.items():
        row={'scenario':identifier,'n_baseline_patients':n,'n_final_features':len(item['space'].raw.columns),
             'mapper_coverage':float(item['mapped']['covered'].mean()),'n_communities':len(item['mapped']['community_sets']),
             'n_missing_before_imputation':int(item['space'].raw.isna().to_numpy().sum()),
             'analysis_mode':cfg['analysis']['mode'],'feature_policy':cfg['analysis']['feature_policy']}
        summary.append(row)
        if item['space'].legacy_rep is not None:
            save_table(run_dir/f'02_graph_{identifier}_pca_variance.csv',legacy.pca_table(item['space'].legacy_rep))
    save_table(run_dir/'02_graph_representation_sensitivity_summary.csv',summary)
    save_table(run_dir/'02_graph_scenario_patient_membership.csv',pd.concat(legacy_members,ignore_index=True))
    save_table(run_dir/'02_graph_scenario_feature_sets.csv',feature_sets)
    old_stability=stable_frame.loc[(stable_frame.method=='repeated_subsampling') & stable_frame.phase.eq('final')].copy()
    old_stability['scenario']=old_stability.representation_id; old_stability['community']=old_stability.community_id
    old_stability['bootstrap_stability']=old_stability.stability; old_stability['stability_status']=np.where(old_stability.stable,'stable','provisional')
    alias=[]
    for old,new in [('S3','R0'),('S4','R1')]:
        part=old_stability.loc[old_stability.scenario.eq(new)].copy(); part['scenario']=old; alias.append(part)
    save_table(run_dir/'02_graph_scenario_community_stability.csv',pd.concat([old_stability,*alias],ignore_index=True))
    if 'S4' in results: save_table(run_dir/'02_graph_S4_balance_weights.csv',results['S4']['space'].weights)
    qc={'release_status':release_status,'primary_qc':'PASS','execution_status':execution_status,
        'n_stable_supported_communities':int(stable_count),'artifact_risk':artifact_risk,'qc_reasons':reasons,
        'limitations':limitations,'clinical_validation':governance['clinical_validation']}
    write_json(run_dir/'02_graph_release_qc.json',qc)
    embedding_rows=[]; distance_rows=[]
    for identifier,item in results.items():
        space=item['space']
        for i,patient in enumerate(baseline.patient_id):
            row={'representation_id':identifier,'patient_id':patient,'lens_1':float(space.lens[i,0]),
                 'lens_2':float(space.lens[i,1]),'method':space.method}
            if not space.method.startswith('Gower'):
                row.update({f'component_{j+1}':float(value) for j,value in enumerate(space.cluster[i])})
            embedding_rows.append(row)
        for a in range(n):
            for b in range(a+1,n):
                distance_rows.append({'representation_id':identifier,'patient_a':baseline.patient_id.iloc[a],
                    'patient_b':baseline.patient_id.iloc[b],'distance':float(space.distance[a,b]),'method':space.method})
    save_table(run_dir/'02_graph_patient_embedding.csv',embedding_rows)
    save_table(run_dir/'02_graph_patient_distances.csv',distance_rows)
    figures({k:v for k,v in results.items() if k.startswith('R')},stable_frame,figure_dir,registry,coverage,alignments)
    with (run_dir/'02_graph_events.jsonl').open('w') as stream:
        for row in logs: stream.write(json.dumps(row,default=str)+'\n')
    figure_inventory=diagnostic_figures(observation,comparisons,experiments,figure_dir,registry,int(settings.get('minimum_publication_cell',5)))
    inventoried={r['artifact'] for r in figure_inventory}
    figure_inventory.extend(dict(artifact=p.name,status='COMPLETE',reason='') for p in sorted(figure_dir.iterdir()) if p.suffix in {'.png', '.pdf'} and p.name not in inventoried)
    for row in figure_inventory:
        row['artifact'] = (figure_prefix / row['artifact']).as_posix()
        if 'source' in row:
            row['source'] = (figure_prefix / row['source']).as_posix()
    save_table(run_dir/'02_graph_figure_inventory.csv',figure_inventory)
    results_summary(run_dir/'02_graph_results_summary.md',results,perturbations,experiments,comparisons,registry,observation,stable_frame,qc)
    save_table(run_dir/'02_graph_privacy_inventory.csv',
               privacy_inventory(staged_artifact_paths(run_dir, figure_dir, figure_prefix)))
    manifest_release={'schema_version':CURRENT_SCHEMA,'node_release':node_release,'finalized':True,
        'study_mode':cfg['analysis']['mode'],'feature_policy':cfg['analysis']['feature_policy'],
        'baseline_definition_id':BASELINE_DEFINITION,
        'baseline_selection':baseline_summary,
        'baseline_artifacts':{name:digest(run_dir/name) for name in
            ('02_baseline_selection.csv','02_graph_baseline_raw.csv','02_feature_manifest.csv')},
        'config_sha256':cfg['_config_sha256'],
        'mapper_coverage_source':int(base_map['covered'].sum())/baseline_summary['n_source_patients'],
        'mapper_coverage_eligible':float(base_map['covered'].mean()),
        'n_patients':n,'n_features':len(base_space.raw.columns),'n_covered':int(base_map['covered'].sum()),
        'method_list':sorted({item['space'].method for item in results.values()}),'primary_reference_id':'R0',
        'eligible_representation_ids':eligible,'release_status':release_status,'execution_status':execution_status,
        'qc_reasons':reasons,
        'clinical_mapping':{'mapping_release_id':cfg['clinical_domains'].get('mapping_release_id'),
            'review_status':cfg['clinical_domains']['mapping_review_status'],
            'technical_exploratory_status':'not_estimable' if 'R2' not in results else 'eligible' if not len(unmapped) and registry.loc[registry.selected_in_primary & registry.clinical_domain.isin(CLINICAL),'exploratory_technical_eligible'].all() else 'partial',
            'selected_unmapped_count':len(unmapped)},
        'representations':{'R2':next((dict(status=r['status'],evidence_level=r.get('evidence_level','NOT_ESTIMABLE'),reason=r['reason']) for r in experiments if r['experiment_id']=='R2'),{'status':'NOT_ESTIMABLE','evidence_level':'NOT_ESTIMABLE'})},
        'missingness':{'masks_source':'baseline_R0_raw_selected_features','legacy_N2_mixed':True,
            'standalone_controls':['N2a','N2b','N2c','N2d'],'diagnostic_complete':all(any(r['experiment_id'].startswith(i+'/') for r in experiments) for i in ['N2a','N2b','N2c','N2d','M1'])},
        'coverage':{'n_total':n,'n_covered_R0':int(base_map['covered'].sum()),'n_uncovered_R0':int((~base_map['covered']).sum()),'reason_audit_complete':bool(observation['reason_audit_complete'])},
        'missingness_sensitivity':{k:v for k,v in missingness_study.items() if k!='experiments'},
        'sensitivity_artifacts':[dict(artifact=rel,analysis_role='sensitivity',
            graph03_defining=False,estimator_version=missingness_study['estimator_version'],
            schema_version=missingness_study['schema_version'],references=['R0','R2'],panel_policy='frozen_reference_sources_and_patients',
            estimability=missingness_study['statuses']) for rel in missingness_study.get('artifacts',[])],
        'source_inputs':{'integrated': {'path': str(sources['integrated']), 'sha256': input_hash}},
        'protocol_id':settings['protocol_id'],'random_seed':seed,'clinical_validation':governance['clinical_validation']}
    from .s02_reconstruction_run import MANIFEST as RECONSTRUCTION_MANIFEST
    from .s02_contracts import CURRENT_ARTIFACTS
    manifest_release['reconstruction_v2'] = dict(
        manifest=RECONSTRUCTION_MANIFEST,
        sha256=digest(run_dir / RECONSTRUCTION_MANIFEST),
        release_status=reconstruction_release['release_status'],
        scientific_status=reconstruction_release['scientific_status'],
        graph03_defining=False,
        sha256_by_current_artifact={relative:digest(run_dir/relative) for relative in CURRENT_ARTIFACTS.values()},
    )
    if any(digest(entry['path'])!=entry['sha256'] for entry in companion_hashes.values()):
        raise ValueError('STEP10_COMPANION_CHANGED')
    if digest(sources['integrated']) != input_hash:
        raise ValueError('EFFECTIVE_CHANGED_DURING_GRAPH02')
    manifest_path = run_dir / MANIFEST
    write_json(manifest_path, manifest_release)
    validate_release(manifest_path, figure_directory=figure_dir)
    return execution_status


def main(argv=None):
    parser=base_parser(__doc__)
    from .s02_reconstruction_cli import add_arguments, run_profile
    add_arguments(parser)
    args=parser.parse_args(argv)
    cfg = load_pipeline(args.pipeline_config)
    if args.profile or args.config or args.synthetic or args.input or args.resume or args.seed is not None or args.stage!='release':
        return run_profile(cfg,args)
    return run(cfg,root=args.output_dir,preflight_only=args.preflight_only or args.dry_run)
