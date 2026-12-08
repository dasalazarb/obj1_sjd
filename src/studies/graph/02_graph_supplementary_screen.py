#!/usr/bin/env python3
"""Supplementary corrected representation matrix, separate from the focused v2.4."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from importlib import import_module
from itertools import product
from pathlib import Path
import json
import os
import sys
from time import monotonic
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from src.studies.graph._pipeline import digest, git_commit
from src.studies.graph._baseline_preparation import _flag
from src._internal.studies.graph.stage02.s02_focused_decision import summarize, match_sets, permute_observed
from src._internal.studies.graph.stage02.s02_focused_geometry import geometry_diagnostics
from src._internal.studies.graph.stage02.s02_mapper_engine import analyze
from src._internal.studies.graph.stage02.s02_reconstruction_data import NotEstimable, child_seed, fingerprint
from src._internal.studies.graph.stage02.s02_supplementary_screen import (
    SupplementaryModel, SharedCompletions, canonical_panels, negative_log_audit,
    training_identity, REPS, METHODS, frozen_native, applicability, geometry)
focused=import_module('src.studies.graph.02_graph_focused_structural_screen')
entry=focused.entry
OUTPUT=ROOT/'outputs/graph02_supplementary_screen'
SEED=20261130
POLICY='supplementary_observed_scaling_v1'
PANELS=('COMMON','NATIVE')
REFIT_METHODS=('I0','I1')


def attempt(model,rep,method,seed,draw=0,reference=None,positions=None,details=False):
    started=monotonic()
    result=dict(status='FAILED',reason='',regions=[],qc={},geometry={},coverage={},tables={})
    try:
        if method=='I2':
            completion=model.fit_imputer(method,seed).transform(model.panel.bundle,draw=draw)
            result['i2_diagnostics']=negative_log_audit(model,completion)
            result['completion_id']=fingerprint(training_identity(model.panel.bundle,model.settings),method,seed,draw)
        space,qc,tables=geometry(model,rep,method,seed,draw)
        result['qc']=qc
        if qc['status']!='PASS':
            result.update(status='QC_BLOCKED',reason=';'.join(qc['reasons']))
            return result
        mapped=analyze(space,model.panel.config,audit=details)
        result.update(status='PASS',regions=[sorted(s) for i,s in enumerate(mapped['community_sets']) if mapped['supported'][i]])
        result['coverage']=dict(n_patients=len(space.raw),n_covered=int(mapped['covered'].sum()),
                                n_supported=len(result['regions']),n_communities=len(mapped['community_sets']),
                                n_nodes=len(mapped['nodes']),n_edges=mapped['nerve'].number_of_edges(),
                                n_ties=int(mapped['ties'].sum()))
        try:
            result['geometry']=geometry_diagnostics(space,model.panel.config,reference,positions)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            result['geometry']={'diagnostic_error':type(exc).__name__}
        if details:
            result['tables']={k:v.to_dict('records') for k,v in tables.items()
                              if k in ('feature_contribution.csv','domain_contribution_by_pc.csv',
                                       'block_weights.csv','gower_contribution.csv','observed_scaler_audit.csv')}
        return result
    except (NotEstimable,ValueError,RuntimeError,ArithmeticError,KeyError,np.linalg.LinAlgError) as exc:
        result.update(status='NOT_ESTIMABLE' if isinstance(exc,NotEstimable) else 'FAILED',
                      reason=type(exc).__name__+':'+str(exc).split(':')[0])
        return result
    finally:
        result['seconds']=monotonic()-started


def fit_id(model):
    return fingerprint(model.panel.bundle.metadata.to_dict('index'),model.panel.encoded)


def fit_seed(model,method,draw,phase='anchor',i=0):
    # Same panel and imputer have identical seeds across representations.
    return child_seed(SEED,POLICY,fit_id(model),method,draw,phase,i)


def refits(model,rep,method,anchor,positions,cache,identity,*,label='real'):
    if anchor['status']!='PASS':
        return [],[]
    attempts=[]
    reference_distance=None
    if label=='real':
        space,qc,_=geometry(model,rep,method,fit_seed(model,method,0),0)
        if qc['status']!='PASS':
            raise ValueError('SUPPLEMENTARY_REFERENCE_REFIT_MISMATCH')
        reference_distance=space.distance
    for i,pos in enumerate(positions):
        def run():
            try:
                train=model.training_subset(model.panel.bundle.values.index[pos])
                r=attempt(train,rep,method,fit_seed(model,method,0,'subsample',i),
                          reference=reference_distance,positions=pos)
            except (NotEstimable,ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
                r=dict(status='NOT_ESTIMABLE',reason=type(exc).__name__+':'+str(exc).split(':')[0],
                       regions=[],qc={},geometry={},coverage={})
            r.update(replicate=i,positions=pos)
            r['regions']=[[pos[j] for j in group] for group in r['regions']]
            return r
        attempts.append(focused.cached(cache/('sample_%03d.json'%i),fingerprint(identity,label,rep,method,i,pos),run))
    return attempts,summarize([set(s) for s in anchor['regions']],attempts,len(positions))


def labels(rep,panel,method,**kw):
    return dict(representation=rep,panel=panel,method=method,**kw)


def run(args):
    model,eligible,excluded,_,_=focused.preflight(args.release_dir,args.original_dir,args.prior_c,args.prior_d)
    if excluded or eligible!=['R0','R2','R3']:
        raise ValueError('FOCUSED_REFERENCE_PREFLIGHT_NOT_COMPLETE')
    review=entry.load_review(entry.DEFAULT_REVIEW)
    replay=entry.diagnosis.frozen_replay(args.release_dir)
    release,frozen=replay[0],replay[2]
    obs=entry.support.observation(release)
    if release.unhashed-{entry.support.GRAPH03_MANIFEST}:
        raise ValueError('UNVERIFIED_SUPPLEMENTARY_INPUTS')
    shared=SharedCompletions()
    models={}; blocked={}; panel_rows=[]
    for rep,panel in product(REPS,PANELS):
        try:
            p=model.panel if panel=='COMMON' else frozen_native(frozen,model.panel,obs.features,rep)
            # Reviews are a frozen whitelist: retain only approved transforms present.
            m=SupplementaryModel(p,{s:v for s,v in review['sources'].items() if s in p.bundle.values},shared)
            # Preserve corrected policy/domain aliases for all supported panels.
            if m.scaler.policy!=entry.POLICY:
                raise NotEstimable('NATIVE_APPROVED_TRANSFORM_POLICY_NOT_AVAILABLE')
            models[rep,panel]=m
            panel_rows.append(labels(rep,panel,'',status='PASS',n_patients=len(p.bundle.values),
                              n_sources=len(p.bundle.values.columns),n_encoded=len(p.encoded),feature_set_id=fit_id(m),
                              panel_definition='V24_FIXED_103' if panel=='COMMON' else 'FROZEN_HISTORICAL_NATIVE_MINUS_DEMOGRAPHY'))
        except (NotEstimable,ValueError,KeyError) as exc:
            blocked[rep,panel]=str(exc)
            panel_rows.append(labels(rep,panel,'',status='NOT_ESTIMABLE',reason=str(exc)))
    all_models=models
    models,aliases=canonical_panels(all_models)
    for row in panel_rows:
        key=(row['representation'],row['panel'])
        row['is_alias']=key in aliases
        row['execution_panel']=aliases.get(key,key)[1] if key in all_models else ''
    alias_rows=[dict(representation=rep,panel=panel,execution_panel=target[1],
                     feature_set_id=fit_id(all_models[rep,panel]),reason='EXACT_PANEL_EQUIVALENCE')
                for (rep,panel),target in aliases.items()]
    identity=fingerprint(POLICY,'deduplicated_v2',args.profile,git_commit(),entry.code_fingerprint(),digest(Path(__file__)),
                         digest(args.release_dir/entry.support.MANIFEST),digest(entry.DEFAULT_REVIEW),
                         digest(args.prior_c/'run_manifest.json'),digest(args.prior_d/'run_manifest.json'),
                         {str(k):fit_id(m) for k,m in all_models.items()},alias_rows,entry.support.dependency_versions())
    out=OUTPUT/args.profile/identity[:24]
    out.mkdir(parents=True,exist_ok=True)
    ck=out/'internal_checkpoints'
    n=159
    count=2 if args.profile=='smoke' else 25
    ndraw=2 if args.profile=='smoke' else 3
    nnull=1 if args.profile=='smoke' else 20
    positions=focused.sample_plan(n,count,'supplementary')
    focused.atomic(ck/'sample_plan.json',positions)
    tables=defaultdict(list)
    tables['panel_manifest.csv']=panel_rows
    anchors={}
    i2_audits={}
    print('RUN',out,flush=True)
    print('PANEL_ALIASES',len(aliases),'UNIQUE_PANELS',len(models),flush=True)
    for rep,panel,method in product(REPS,PANELS,METHODS):
        key=(rep,panel)
        tag=labels(rep,panel,method)
        if key in aliases:
            continue
        if key in blocked:
            tables['experiment_manifest.csv'].append(dict(**tag,draw=0,status='NOT_ESTIMABLE',reason=blocked[key]))
            continue
        m=models[key]
        skip=applicability(m,rep,method)
        if skip:
            tables['experiment_manifest.csv'].append(dict(**tag,draw=0,status=skip[0],reason=skip[1]))
            continue
        cache=ck/panel/rep/method
        draws=1 if method=='I0' else ndraw
        for draw in range(draws):
            seed=fit_seed(m,method,draw)
            a=focused.cached(cache/('draw_%d.json'%draw),fingerprint(identity,rep,panel,method,draw,seed),
                             lambda:attempt(m,rep,method,seed,draw,details=draw==0))
            tables['experiment_manifest.csv'].append(dict(**tag,draw=draw,seed=seed,status=a['status'],
                                                        reason=a['reason'],seconds=a.get('seconds'),
                                                        completion_id=a.get('completion_id')))
            for row in a.get('i2_diagnostics',[]):
                audit_key=(a['completion_id'],row['source'])
                audit=dict(completion_id=a['completion_id'],feature_set_id=fit_id(m),method=method,
                           draw=draw,seed=seed,**row)
                if audit_key in i2_audits and i2_audits[audit_key]!=audit:
                    raise ValueError('SHARED_I2_AUDIT_MISMATCH')
                i2_audits[audit_key]=audit
            tables['representation_qc.csv'].append(dict(**tag,draw=draw,**a['qc']))
            tables['geometry.csv'].append(dict(**tag,draw=draw,**a['geometry']))
            tables['coverage.csv'].append(dict(**tag,draw=draw,**a['coverage']))
            if draw==0:
                anchors[rep,panel,method]=a
                for name,rows in a['tables'].items():
                    tables[name].extend(dict(**tag,draw=draw,**row) for row in rows)
            elif a['status']=='PASS' and anchors[rep,panel,method]['status']=='PASS':
                refs=[set(s) for s in anchors[rep,panel,method]['regions']]
                candidates=[set(s) for s in a['regions']]
                matched,_=match_sets(refs,candidates)
                matches={x['reference']:x['jaccard'] for x in matched}
                tables['draw_stability.csv'].extend(dict(**tag,draw=draw,community_id=i,jaccard=matches.get(i,0.))
                                                    for i in range(len(refs)))
        print(rep,panel,method,anchors[rep,panel,method]['status'],flush=True)
    # All combinations have an explicit status; the historical Screen resampled I0/I1.
    # Only canonical panels are executed; I2/I3/I4/I6 are draw-only.
    for (rep,panel,method),anchor in anchors.items():
        tag=labels(rep,panel,method)
        if method not in REFIT_METHODS:
            tables['refit_manifest.csv'].append(dict(**tag,status='NOT_RUN_SCREEN_DRAW_ONLY'))
            continue
        if anchor['status']!='PASS':
            tables['refit_manifest.csv'].append(dict(**tag,status='NOT_RUN_ANCHOR_'+anchor['status']))
            continue
        a,rows=refits(models[rep,panel],rep,method,anchor,positions,ck/panel/rep/method/'real',identity)
        tables['refit_manifest.csv'].extend(dict(**tag,replicate=x['replicate'],status=x['status'],reason=x['reason']) for x in a)
        tables['refit_qc.csv'].extend(dict(**tag,replicate=x['replicate'],**x['qc']) for x in a)
        tables['geometry_stability.csv'].extend(dict(**tag,replicate=x['replicate'],**x['geometry']) for x in a)
        tables['community_stability.csv'].extend(dict(**tag,**row) for row in rows)
        print('REFITS',rep,panel,method,flush=True)
    # Supplementary permutation controls for I0 only. Do not replace the
    # prespecified focused global null, and never authorize Graph03.
    shared.clear()
    for b in range(1,nnull+1):
        for (rep,panel,method),anchor in anchors.items():
            if method!='I0' or anchor['status']!='PASS':
                continue
            m=models[rep,panel]
            tag=labels(rep,panel,method,permutation=b)
            cache=ck/panel/rep/method/('null_%02d'%b)
            try:
                perm=permute_observed(m.panel.bundle,child_seed(SEED,POLICY,'null',b,fit_id(m)))
                pm=SupplementaryModel(replace(m.panel,bundle=perm),m.reviews,shared)
                null=focused.cached(cache/'anchor.json',fingerprint(identity,rep,panel,b,'null_anchor'),
                                    lambda:attempt(pm,rep,'I0',fit_seed(m,'I0',0)))
                aa,rr=refits(pm,rep,'I0',null,positions,cache,identity,label='null_%02d'%b)
                valid=null['status']=='PASS' and sum(x['status']=='PASS' for x in aa)/count>=.95
                tables['null_attempts.csv'].append(dict(**tag,stage='anchor',status=null['status'],reason=null['reason']))
                tables['null_attempts.csv'].extend(dict(**tag,stage='subsample',replicate=x['replicate'],
                                                        status=x['status'],reason=x['reason']) for x in aa)
                values=[r['stability'] for r in rr if r['evaluable'] and r['stability'] is not None]
                tables['null_maxima.csv'].append(dict(**tag,valid=valid,maximum=max(values,default=0.) if valid else 1.))
                tables['null_region_statistics.csv'].extend(dict(**tag,**r) for r in rr)
            except (NotEstimable,ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
                tables['null_maxima.csv'].append(dict(**tag,valid=False,maximum=1.,reason=type(exc).__name__+':'+str(exc).split(':')[0]))
        shared.clear()
        print('NULL',b,'/',nnull,flush=True)
    # Pairwise comparisons of anchor regions on the identical patient cohort.
    from itertools import combinations
    for (ka,a),(kb,b) in combinations(anchors.items(),2):
        if a['status']!='PASS' or b['status']!='PASS' or ka[1:]!=kb[1:]:
            continue
        pairs,_=match_sets([set(s) for s in a['regions']],[set(s) for s in b['regions']])
        tables['cross_representation_matching.csv'].extend(dict(rep_a=ka[0],rep_b=kb[0],panel=ka[1],method=ka[2],**x) for x in pairs)
    for name in ('experiment_manifest.csv','representation_qc.csv','geometry.csv','coverage.csv','draw_stability.csv',
                 'refit_manifest.csv','refit_qc.csv','geometry_stability.csv','community_stability.csv',
                 'null_attempts.csv','null_maxima.csv','null_region_statistics.csv','cross_representation_matching.csv'):
        tables.setdefault(name,[])
    for name,rows in tables.items():
        focused.write_table(out/name,rows)
    pd.DataFrame(alias_rows,columns=['representation','panel','execution_panel','feature_set_id','reason']).to_csv(
        out/'panel_aliases.csv',index=False)
    pd.DataFrame(list(i2_audits.values()),columns=['completion_id','feature_set_id','method','draw','seed','source',
        'n_observed','n_eligible_missing','n_imputed','n_negative_observed','n_negative_imputed','n_negative_total']).to_csv(
        out/'i2_negative_predictions.csv',index=False)
    attempts=pd.DataFrame(tables['experiment_manifest.csv'])
    status=dict(status='SMOKE_ONLY' if args.profile=='smoke' else 'SUPPLEMENTARY_COMPLETE',
                policy=POLICY,implementation='deduplicated_v2',profile=args.profile,
                n_planned_anchor_configurations=70,n_unique_anchor_configurations=70-len(aliases)*len(METHODS),
                n_aliased_anchor_configurations=len(aliases)*len(METHODS),
                n_exact_panel_aliases=len(aliases),n_recorded_rows=len(attempts),
                shared_completion_cache=shared.summary(),n_i2_audited_completions=len({key[0] for key in i2_audits}),
                status_counts=attempts.status.value_counts().to_dict(),n_subsamples=count,n_null=nnull,
                draws_stochastic=ndraw,primary_focused_decision_unchanged=True,graph03_defining=False,
                full_required=False,clinical_release=False,outcome_access=False,
                scope='Corrected value representation/imputation matrix, I0/I1 resampling, I0 nulls; no observation fusion or release promotion',
                limitations=['COMMON is frozen v2.4 panel, not a newly selected intersection',
                             'NATIVE is exact historical eligible panel minus approved demographic sources; fingerprint mismatch blocks',
                             'Exact panel aliases are recorded in panel_aliases.csv, not counted as independent results',
                             'Shared completions are keyed by training content, masks, settings, method, seed and draw; run-local only',
                             'I2 negative predictions are audited without clipping or changing the method',
                             'No corrected I5 or nominal FAMD release; no replacement with I0',
                             'R1 exploratory frozen catalog lab groups',
                             'No independent external validation; nulls descriptive by configuration'])
    focused.atomic(out/'supplementary_status.json',status)
    focused.atomic(out/'run_manifest.json',dict(**status,input_identity=identity,git_commit=git_commit(),
        visibility='INTERNAL_RESTRICTED',artifact_sha256={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='run_manifest.json'}))
    print(status['status'],out,flush=True)
    return 0


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=('smoke','screen','full'),required=True,
                        help='full is an alias for the complete supplementary screen; not the focused Full release')
    parser.add_argument('--release-dir',type=Path,default=entry.support.RELEASE)
    parser.add_argument('--original-dir',type=Path,default=entry.diagnosis.OUTPUT.with_name('phase_a'))
    parser.add_argument('--prior-c',type=Path,default=entry.OUTPUT/'26f3764c7e787c0c338dfa0f')
    parser.add_argument('--prior-d',type=Path,default=entry.OUTPUT.with_name('phase_d')/'02a461e0bb7b206147fedd4d')
    args=parser.parse_args()
    if args.profile=='full':
        print('PROFILE full -> screen (supplementary only)',flush=True)
        args.profile='screen'
    os.umask(0o077)
    with threadpool_limits(limits=1):
        return run(args)

if __name__=='__main__':
    sys.exit(main())
