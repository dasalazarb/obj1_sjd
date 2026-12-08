#!/usr/bin/env python3
"""Focused structural Screen v2.4, separate from historical release."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from importlib import import_module
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.studies.graph._pipeline import digest, git_commit, write_json
from src._internal.studies.graph.stage02.s02_focused_geometry import fit_geometry, geometry_diagnostics, r2_registry
from src._internal.studies.graph.stage02.s02_focused_decision import (
    permute_observed, summarize, null_maximum, null_gate, i3_matching, cross_match, selection)
from src._internal.studies.graph.stage02.s02_mapper_engine import analyze
from src._internal.studies.graph.stage02.s02_observed_scaling import ObservedR0, APPROVED_POLICY
from src._internal.studies.graph.stage02.s02_reconstruction_data import child_seed, fingerprint
from src._internal.studies.graph.stage02.s02_resampling import draw_indices

entry = import_module('src.studies.graph.02_graph_observed_scaling')
CONFIG = Path(__file__).with_name('configs')/'focused_structural_screen_v2_4.json'
OUTPUT = ROOT/'outputs/graph02_focused_structural_screen_v2_4'
REPS = ('R0','R2','R3')
SEED = 20261130


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def verified_manifest(directory):
    m = read_json(directory/'run_manifest.json')
    for name, checksum in m['artifact_sha256'].items():
        path = directory/name
        require(path.resolve().is_relative_to(directory.resolve()) and path.is_file() and digest(path)==checksum,
                'MANIFEST_ARTIFACT_MISMATCH:'+name)
    return m


def write_table(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def clean(value):
    """JSON-safe scalars; no NaN masquerading as a statistic."""
    if isinstance(value, dict):
        return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [clean(x) for x in value]
    if isinstance(value,np.generic):
        return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):
        return None
    return value


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, clean(value), atomic=True)


def cached(path, identity, fn):
    if path.is_file():
        envelope = read_json(path)
        require(envelope['identity']==identity and envelope['checksum']==fingerprint(envelope['payload']),
                'CHECKPOINT_INTEGRITY_FAILURE')
        return envelope['payload']
    result = clean(fn())
    atomic(path, dict(identity=identity, checksum=fingerprint(result), payload=result))
    return result


def preflight(release, original, prior_c, prior_d):
    review = entry.load_review(entry.DEFAULT_REVIEW)
    require(review['domain_gate']['approved'], 'INVESTIGATOR_GATE_NOT_APPROVED')
    replay = entry.diagnosis.frozen_replay(release)
    _, rev = entry.diagnosis.summarize_replay(replay, original_dir=original)
    model, domains = entry.prepare_reference(replay, review)
    panel = model.panel
    require(len(panel.bundle.values)==159 and len(panel.encoded)==103
            and len(panel.bundle.metadata)==103 and panel.bundle.metadata.construct.is_unique
            and panel.bundle.metadata.kind.ne('nominal').all() and len(model.reviews)==19
            and model.scaler.policy==APPROVED_POLICY, 'COMMON_IDENTITY_MISMATCH')
    old_c, old_d = verified_manifest(prior_c), verified_manifest(prior_d)
    for old in (old_c,old_d):
        require(old['source_release_sha256']==digest(release/entry.support.MANIFEST)
                and old['review_sha256']==digest(entry.DEFAULT_REVIEW)
                and old['training_id']==model.scaler.training_id and old['status']=='PASS',
                'R0_PRIOR_REFERENCE_CONTRACT_MISMATCH')
    prior = read_json(prior_c/'representation_qc.json')
    captured = {}
    qc,tables = entry.evaluate_reference(model, domains, review['domain_gate'], capture=captured)
    require(qc['status']=='PASS' and qc['n_components']==prior['n_components']
            and np.isclose(qc['max_construct_share'],prior['max_construct_share'],rtol=1e-8,atol=1e-10)
            and np.isclose(qc['explained_fraction'],prior['explained_fraction'],rtol=1e-8,atol=1e-10),
            'R0_REPRODUCTION_QC_MISMATCH')
    before = pd.read_csv(prior_c/'feature_contribution.csv')
    after = tables['feature_contribution.csv']
    a,b = [t.loc[t.level.eq('encoded')].set_index('name').share.sort_index() for t in (before,after)]
    require(a.index.equals(b.index) and np.allclose(a,b,rtol=1e-8,atol=1e-10),'R0_CONTRIBUTION_REPLAY_MISMATCH')
    mapped = analyze(captured['space'],panel.config)
    prior_membership = pd.read_csv(prior_d/'community_membership_internal.csv',dtype={'patient_id':str})
    groups = prior_membership.loc[prior_membership.community_membership.eq(True)].groupby('community_id').patient_id
    historical = sorted(sorted(set(g)) for _,g in groups)
    current = sorted(sorted(str(panel.bundle.values.index[i]) for i in s) for s in mapped['community_sets'])
    require(historical==current,'R0_TOPOLOGY_REPLAY_MISMATCH')
    eligible = ['R0','R3']
    excluded = {}
    try:
        r2_registry(panel)
        eligible.insert(1,'R2')
    except (ValueError,KeyError,TypeError) as exc:
        excluded['R2']='NOT_ESTIMABLE_COMMON_PANEL:'+str(exc)
    return model, eligible, excluded, captured['space'], mapped


def attempt(model, rep, method, seed, draw=0, *, reference=None, positions=None, details=False):
    result = dict(status='FAILED', reason='', regions=[], geometry={}, coverage={}, qc={}, tables={})
    try:
        space,qc,tables = fit_geometry(model,rep,method,seed,draw)
        result['qc']=qc
        if qc['status']!='PASS':
            result.update(status='QC_BLOCKED',reason=';'.join(qc['reasons']))
            return result
        mapped = analyze(space,model.panel.config,audit=details)
        result['status']='PASS'
        result['regions']=[sorted(s) for i,s in enumerate(mapped['community_sets']) if mapped['supported'][i]]
        result['coverage']=dict(n_patients=len(space.raw), n_covered=int(mapped['covered'].sum()),
            n_supported=len(result['regions']), n_communities=len(mapped['community_sets']),
            n_nodes=len(mapped['nodes']), n_edges=mapped['nerve'].number_of_edges(), n_ties=int(mapped['ties'].sum()))
        if details:
            result['tables']={k:v.to_dict('records') for k,v in tables.items()
                              if k in ('feature_contribution.csv','domain_contribution_by_pc.csv','block_weights.csv','gower_contribution.csv')}
            if 'coverage_audit' in mapped:
                result['coverage']['reason_counts']=pd.DataFrame(mapped['coverage_audit']).coverage_reason.value_counts().to_dict()
        # Diagnostics do not change structural status.
        try:
            result['geometry']=geometry_diagnostics(space,model.panel.config,reference,positions)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            result['geometry']={'diagnostic_error':type(exc).__name__}
        return result
    except (ValueError,RuntimeError,ArithmeticError,KeyError,np.linalg.LinAlgError) as exc:
        result.update(status='NOT_ESTIMABLE',reason=type(exc).__name__+':'+str(exc).split(':')[0])
        return result


def sample_plan(n, count, phase):
    return [draw_indices(n,.8,child_seed(SEED,'focused_v2_4',phase,i),'repeated_subsampling').tolist()
            for i in range(count)]


def study(model, rep, perm, positions, folder, identity, *, real=False, reference_distance=None):
    """Checkpoint per fit; one fixed panel/seed schedule shared across reps and nulls."""
    n = len(model.panel.bundle.values)
    label = 'real' if perm==0 else 'null_%02d'%perm
    prefix = folder/label/rep
    reference_seed = child_seed(SEED,APPROVED_POLICY,rep,'I0','NATIVE',0) if rep=='R0' else child_seed(SEED,'focused_v2_4',rep,'I0')
    anchor = cached(prefix/'anchor.json',fingerprint(identity,label,rep,'anchor'),
                    lambda: attempt(model,rep,'I0',reference_seed,details=real))
    if anchor['status']!='PASS':
        return dict(valid=False, anchor=anchor, attempts=[], stability=[])
    # For the real run only, refit the same anchor deterministically to compute distance diagnostics.
    if real and reference_distance is None:
        space,qc,_=fit_geometry(model,rep,'I0',reference_seed)
        require(qc['status']=='PASS','REFERENCE_DIAGNOSTIC_REFIT_FAILED')
        reference_distance=space.distance
    references=[set(s) for s in anchor['regions']]
    attempts=[]
    for i,pos in enumerate(positions):
        def compute():
            try:
                trained=model.training_subset(model.panel.bundle.values.index[pos])
                row=attempt(trained,rep,'I0',child_seed(SEED,'focused_v2_4','subsample',i),
                            reference=reference_distance if real else None,positions=pos)
            except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
                row=dict(status='NOT_ESTIMABLE',reason=type(exc).__name__,regions=[],qc={},geometry={},coverage={})
            row.update(positions=pos,replicate=i)
            # Mapper returns positions local to the subset.
            row['regions']=[[pos[j] for j in group] for group in row['regions']]
            return row
        attempts.append(cached(prefix/('sample_%03d.json'%i),fingerprint(identity,label,rep,i,pos),compute))
    rows=summarize(references,attempts,len(positions))
    valid=sum(a['status']=='PASS' for a in attempts)/len(positions)>=.95
    return dict(valid=valid,anchor=anchor,attempts=attempts,stability=rows)


def screen(model, eligible, excluded, directory, identity, *, smoke=False, r0_distance=None):
    n=len(model.panel.bundle.values)
    count=2 if smoke else 25
    n_null=1 if smoke else 20
    positions=sample_plan(n,count,'screen')
    atomic(directory/'internal_checkpoints'/'sample_plan.json',positions)
    cache=directory/'internal_checkpoints'
    real={r:study(model,r,0,positions,cache,identity,real=True,reference_distance=r0_distance if r=='R0' else None)
          for r in eligible}
    maxima=[]; null_rows=[]; null_region_rows=[]
    for b in range(1,n_null+1):
        permuted=permute_observed(model.panel.bundle,child_seed(SEED,'focused_v2_4','null',b))
        pm=ObservedR0(replace(model.panel,bundle=permuted),model.reviews)
        per={r:study(pm,r,b,positions,cache,identity) for r in eligible}
        maximum=null_maximum(per,eligible)
        maxima.append(dict(permutation=b,**maximum))
        for r,run in per.items():
            null_rows.append(dict(permutation=b,representation=r,valid=run['valid'],stage='anchor',status=run['anchor']['status'],
                                  reason=run['anchor']['reason']))
            for a in run['attempts']:
                null_rows.append(dict(permutation=b,representation=r,replicate=a['replicate'],stage='subsample',
                                      status=a['status'],reason=a['reason']))
            null_region_rows.extend(dict(permutation=b,representation=r,**row) for row in run['stability'])
        print('NULL',b,'/',n_null,maximum['maximum'],flush=True)
    rows=[];i3_attempts=[];i3_matches=[];cross=[]
    regions={r:[set(s) for s in run['anchor']['regions']] for r,run in real.items()}
    passed={r:[] for r in eligible}
    complete=not excluded and all(run['valid'] for run in real.values()) and all(m['valid'] for m in maxima)
    for r,run in real.items():
        candidates=[]
        for row in run['stability']:
            N,p=null_gate(row['stability'],maxima) if row['S'] and not smoke else (False,None)
            record=dict(representation=r,**row,N=N,p_mc=p,I3=False,n_i3_hits=0,REGION_PASS=False)
            rows.append(record)
            if N:
                candidates.append(record)
        if not candidates:
            continue
        hits=defaultdict(int); valid=0
        for draw in range(3):
            seed=child_seed(SEED,'focused_v2_4',r,'I3',draw)
            a=cached(cache/'i3'/r/('draw_%d.json'%draw),fingerprint(identity,r,'I3',draw),
                     lambda:attempt(model,r,'I3',seed,draw))
            i3_attempts.append(dict(representation=r,draw=draw,seed=seed,status=a['status'],reason=a['reason']))
            if a['status']=='PASS':
                valid+=1
                matches=i3_matching(regions[r],[set(s) for s in a['regions']])
                for m in matches:
                    hits[m['community_id']]+=int(m['jaccard']>=.50)
                    i3_matches.append(dict(representation=r,draw=draw,**m))
        if valid<2:
            complete=False
        for row in candidates:
            row.update(n_i3_hits=hits[row['community_id']],I3=valid>=2 and hits[row['community_id']]>=2)
            row['REGION_PASS']=row['I3']
            if row['REGION_PASS']:
                passed[r].append(row['community_id'])
    cross=cross_match(passed,regions)
    decision=selection(rows,cross,complete and not smoke)
    if smoke:
        decision.update(status='SMOKE_ONLY',full_required=False,next_stage='REVIEW_SMOKE')
    decision['eligible_representations']=eligible
    decision['excluded_representations']=excluded
    decision['null_global_maximum']=max(m['maximum'] for m in maxima)
    decision['preselected_regions']=[dict(representation=r,community_id=c) for r,cs in passed.items() for c in cs]
    outputs={
        'community_stability.csv':[dict(representation=r,**row) for r,run in real.items() for row in run['stability']],
        'region_decision.csv':rows,'null_maxima.csv':maxima,'null_attempts.csv':null_rows,
        'null_region_statistics.csv':null_region_rows,'i3_attempts.csv':i3_attempts,'i3_matching.csv':i3_matches,
        'cross_representation_matching.csv':cross}
    for name in ('experiment_manifest.csv','representation_qc.csv','geometry_stability.csv','lens_quality.csv',
                 'distance_concentration.csv','coverage_summary.csv'):
        outputs[name]=[]
    for r,run in real.items():
        for a in [dict(run['anchor'],replicate=-1),*run['attempts']]:
            label=dict(representation=r,replicate=a['replicate'])
            outputs['experiment_manifest.csv'].append(dict(**label,status=a['status'],reason=a['reason']))
            outputs['representation_qc.csv'].append(dict(**label,**a['qc']))
            g=a['geometry']
            outputs['geometry_stability.csv'].append(dict(**label,**g))
            outputs['lens_quality.csv'].append(dict(**label,**{k:v for k,v in g.items() if k.startswith('trustworthiness')}))
            outputs['distance_concentration.csv'].append(dict(**label,**{k:v for k,v in g.items() if k in ('distance_cv','q05','q50','q95','relative_spread','eps','kdist_median','n_pairs')}))
            outputs['coverage_summary.csv'].append(dict(**label,**a['coverage']))
        for name,items in run['anchor'].get('tables',{}).items():
            outputs.setdefault(name,[]).extend(dict(representation=r,**row) for row in items)
    for name,items in outputs.items():
        write_table(directory/name,items)
    atomic(directory/'region_selection.json',decision)
    atomic(cache/'screen_regions.json', {r:[sorted(s) for s in rs] for r,rs in regions.items()})
    return decision


def full(model, eligible, directory, identity, screen_dir):
    m=verified_manifest(screen_dir)
    require(m['input_identity']==identity and m['profile']=='screen','FULL_SCREEN_IDENTITY_MISMATCH')
    decision=read_json(screen_dir/'region_selection.json')
    require(decision['full_required'] and decision['preselected_regions'],'FULL_NO_PRESELECTED_REGIONS')
    region_file=screen_dir/'internal_checkpoints/screen_regions.json'
    require(digest(region_file)==m['screen_regions_sha256'],'FULL_REGION_INTEGRITY_FAILURE')
    regions={r:[set(s) for s in ss] for r,ss in read_json(region_file).items()}
    positions=sample_plan(len(model.panel.bundle.values),200,'full')
    atomic(directory/'internal_checkpoints/sample_plan.json',positions)
    rows=[]; passed=defaultdict(list)
    for rep in sorted({row['representation'] for row in decision['preselected_regions']}):
        require(rep in eligible,'FULL_REPRESENTATION_NOT_ELIGIBLE')
        run=study(model,rep,0,positions,directory/'internal_checkpoints',fingerprint(identity,'full'),
                  real=False)
        require(run['valid'] and [set(s) for s in run['anchor']['regions']]==regions[rep],
                'FULL_REFERENCE_MISMATCH_OR_INCOMPLETE')
        ids={x['community_id'] for x in decision['preselected_regions'] if x['representation']==rep}
        for row in run['stability']:
            if row['community_id'] in ids:
                rows.append(dict(representation=rep,**row))
                if row['S']:
                    passed[rep].append(row['community_id'])
    cross=cross_match(passed,regions)
    write_table(directory/'full_confirmation.csv',rows)
    write_table(directory/'cross_representation_matching.csv',cross)
    status='ROBUST_INTERNAL_CONFIRMATION' if any(r['concordant'] for r in cross) else 'REPRESENTATION_DEPENDENT_INTERNAL_CONFIRMATION' if any(passed.values()) else 'NOT_CONFIRMED'
    result=dict(status=status,graph03_defining=False,outcome_access=False,independent_validation=False,
                confirmed_regions=[dict(representation=r,community_id=c) for r,cs in passed.items() for c in cs])
    atomic(directory/'region_selection.json',result)
    return result


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=('smoke','screen','full'),required=True)
    parser.add_argument('--release-dir',type=Path,default=entry.support.RELEASE)
    parser.add_argument('--original-dir',type=Path,default=entry.diagnosis.OUTPUT.with_name('phase_a'))
    parser.add_argument('--prior-c',type=Path,default=entry.OUTPUT/'26f3764c7e787c0c338dfa0f')
    parser.add_argument('--prior-d',type=Path,default=entry.OUTPUT.with_name('phase_d')/'02a461e0bb7b206147fedd4d')
    parser.add_argument('--screen-dir',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    require(args.profile!='full' or args.screen_dir is not None,'FULL_REQUIRES_SCREEN_DIR')
    cfg=read_json(CONFIG)
    require(cfg['representations']==list(REPS) and cfg['seed']==SEED and cfg['subsamples']==25
            and cfg['permutations']==20 and cfg['i3_draws']==3 and cfg['full_subsamples']==200,
            'CONFIG_CONTRACT_MISMATCH')
    with threadpool_limits(limits=1):
        model,eligible,excluded,space,mapped=preflight(args.release_dir,args.original_dir,args.prior_c,args.prior_d)
        require(model.settings['patient_fraction']==.8 and model.settings['match_jaccard']==.5
                and model.settings['stable_threshold']==.8 and model.settings['min_availability']==.8
                and model.settings['minimum_success_fraction']==.95 and model.settings['minimum_match_patients']==3,
                'FROZEN_STABILITY_CONTRACT_MISMATCH')
        identity=fingerprint(cfg,digest(CONFIG),entry.code_fingerprint(),digest(Path(__file__)),git_commit(),
                             digest(args.release_dir/entry.support.MANIFEST),digest(entry.DEFAULT_REVIEW),
                             digest(args.prior_c/'run_manifest.json'),digest(args.prior_d/'run_manifest.json'),
                             model.scaler.training_id,entry.support.dependency_versions())
        directory=OUTPUT/args.profile/fingerprint(identity,args.profile)[:24]
        directory.mkdir(parents=True,exist_ok=True)
        atomic(directory/'preflight.json',dict(status='PASS',eligible=eligible,excluded=excluded,n_patients=159,
            n_constructs=103, R4='NOT_APPLICABLE',I5='NOT_ESTIMABLE',R1='OUT_OF_SCOPE',r2_status='EXPLORATORY_PROVISIONAL'))
        write_table(directory/'panel_audit.csv',model.scaler.audit.drop(columns=['evidence'],errors='ignore').to_dict('records'))
        print('RUN',directory,flush=True)
        result=full(model,eligible,directory,identity,args.screen_dir) if args.profile=='full' else screen(
            model,eligible,excluded,directory,identity,smoke=args.profile=='smoke',r0_distance=space.distance)
        manifest=dict(profile=args.profile,input_identity=identity,git_commit=git_commit(),policy=APPROVED_POLICY,
            config_sha256=digest(CONFIG),visibility='INTERNAL_RESTRICTED',graph03_defining=False,
            status=result['status'],artifact_sha256={p.name:digest(p) for p in directory.iterdir() if p.is_file() and p.name!='run_manifest.json'})
        if args.profile=='screen':
            manifest['screen_regions_sha256']=digest(directory/'internal_checkpoints/screen_regions.json')
        atomic(directory/'run_manifest.json',manifest)
        print(result['status'],directory,flush=True)
        return int(result['status']=='INCONCLUSIVE')


if __name__=='__main__':
    sys.exit(main())
