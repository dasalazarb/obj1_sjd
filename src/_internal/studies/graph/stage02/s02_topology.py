"""Freeze Mapper objects at fit time. Keys are local to one full-data scenario."""
from collections import Counter, defaultdict
from dataclasses import replace
import io
import json
import numpy as np
import pandas as pd

from src.studies.graph._pipeline import digest, json_safe
from .s02_coverage_diagnostics import diagnose_uncovered
from .s02_node_matching import METHODS, canonical, graph_sets, ratio

from .s02_contracts import NODE_FILES as FILES
KEYS = dict(nodes=['node_id','method','status','degree','robust'],
            edges=['edge_id','node_a','node_b','method','status','n_shared','robust'],
            membership=['node_id','patient_id','clinical_episode_id','retained'],
            support=['edge_id','node_a','node_b','patient_id','clinical_episode_id'],
            nonedges=['node_a','node_b','distance','reason'], audit=['method','replicate_id'])


SIZE_STRATA = ('le10','11_20','21_40','gt40')


def node_size_stratum(size):
    return 'le10' if size<=10 else '11_20' if size<=20 else '21_40' if size<=40 else 'gt40'


def packed(**arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def freeze_space(space, lens, distances):
    """R0 replay is checked on every component, including axes outside the lens."""
    rep = space.legacy_rep
    state = dict(projection='NOT_AVAILABLE', method=space.method, features=space.features,
                 imputer=getattr(space, 'imputer_state', None))
    arrays = dict(lens=lens, distance=distances)
    if rep is not None and rep.fitted_blocks:
        state['blocks'] = [dict(columns=list(b.medians.index), median=b.medians.tolist(),
            center=b.scaler.center_.tolist(), scale=b.scaler.scale_.tolist(),
            weights=list(b.weights), sigma=b.sigma) for b in rep.fitted_blocks]
        state['order'] = list(rep.transformed_features)
        arrays.update(components=rep.pca.components_, center=rep.pca.mean_, coordinates=rep.embedding)
        replay = replay_pca(rep.raw, state, arrays)
        if not np.allclose(replay, rep.embedding, atol=1e-8, rtol=1e-7):
            raise ValueError('PCA_REPLAY_MISMATCH')
        state['projection'] = 'COMPLETED_ENCODED_PCA_ONLY'
    return packed(**arrays), json.dumps(json_safe(state))


def replay_pca(encoded, state, arrays):
    matrix = {}
    for block in state['blocks']:
        names = block['columns']
        x = encoded[names].fillna(dict(zip(names,block['median']))).to_numpy(float)
        z = (x-block['center']) / block['scale'] * block['weights'] / block['sigma']
        matrix.update(zip(names,z.T))
    return (np.column_stack([matrix[k] for k in state['order']])-arrays['center']) @ arrays['components'].T


def nearest_non_edges(mapped, distances):
    nodes, nerve = mapped['nodes'], mapped['nerve']
    seen = set()
    for a in sorted(nodes):
        options = [(float(distances[np.ix_(list(nodes[a]),list(nodes[b]))].min()),b)
                   for b in nodes if b!=a and not nerve.has_edge(a,b)]
        if not options:
            continue
        distance,b = min(options)
        pair = tuple(sorted((a,b)))
        if pair in seen:
            continue
        seen.add(pair)
        left,right = [mapped['cubes'][k.split('_cluster')[0]] for k in pair]
        overlap = np.all(np.maximum(left['low'],right['low']) <= np.minimum(left['high'],right['high']))
        reason = ('disjoint_cover' if not overlap else 'no_common_observations'
                  if not left['indices'] & right['indices'] else 'no_common_retained_members')
        yield dict(node_a=pair[0], node_b=pair[1], distance=distance, reason=reason)


def counts(counter):
    return dict(n_sampled=counter['sampled'], n_evaluable=counter['evaluable'], n_recovered=counter['recovered'],
                recovery=ratio(counter['recovered'],counter['evaluable']))


def benchmark_quality(rows, policy):
    frame = pd.DataFrame(rows)
    if frame.empty or 'feature' not in frame:
        return {}
    result = {}
    for method, group in frame[frame.feature.notna() & frame.strategy.eq('FINAL')].groupby('method'):
        coverage = ratio(group.n_imputed.sum(), group.n_evaluable.sum())
        error = group.reindex(columns=['normalized_mae']).mean().iloc[0]
        accuracy = group.reindex(columns=['accuracy']).mean().iloc[0]
        domain = group.reindex(columns=['domain','paired_normalized_mae_difference_vs_I0',
                                       'paired_accuracy_difference_vs_I0']).groupby('domain').mean()
        worst = max(domain.iloc[:,0].max(), -domain.iloc[:,1].min(), key=lambda x: -np.inf if pd.isna(x) else x)
        result[method] = dict(prediction_coverage=coverage, normalized_mae=error, accuracy=accuracy,
            worst_domain_deterioration=worst, imputation_qc=bool(coverage>=policy['minimum_prediction_coverage']
                and worst<=policy['maximum_domain_deterioration']))
    return result


class Topology:
    def __init__(self, baseline, selection, registry, settings, profile):
        self.ids = baseline.patient_id.astype(str).to_numpy()
        self.episodes = dict(zip(self.ids,baseline.clinical_episode_id.astype(str)))
        self.excluded = selection.loc[~selection.eligible, ['patient_id','reason']]
        self.sources = registry.set_index('feature').source_column.to_dict()
        self.settings, self.profile = settings, profile
        self.scenarios = {}
        self.tables = defaultdict(list)

    def capture(self, sid, space, mapped, *, representation, method, panel, kind, draw=0,
                sources=None, imputed=None, **parameters):
        if sid in self.scenarios:
            raise RuntimeError('DUPLICATE_TOPOLOGY_SCENARIO')
        ids = self.ids
        nodes = graph_sets(mapped,ids)
        edges = canonical(mapped['nerve'].subgraph(nodes).edges())
        lens,d = mapped['actual_lens'],mapped['actual_distance']
        indices = {patient:i for i,patient in enumerate(ids)}
        config = mapped['mapper_settings']
        degrees = dict(mapped['nerve'].subgraph(nodes).degree())
        components = {k:i for i,group in enumerate(mapped['components']) for k in group}
        members, evidence = defaultdict(list), {}
        for name, group in mapped['graph']['nodes'].items():
            cube_name = name.split('_cluster')[0]
            cube = mapped['cubes'][cube_name]
            for i in group:
                patient = ids[i]
                others = [j for j in group if i!=j]
                neighbors = int((d[i,list(cube['indices'])]<=mapped['epsilon']).sum())
                entry = dict(cube=cube_name, lower=json.dumps(cube['low'].tolist()),
                    upper=json.dumps(cube['high'].tolist()), neighbors_including_self=neighbors,
                    dbscan='core' if neighbors>=config['min_samples'] else 'border',
                    nearest_other_member=float(d[i,others].min()) if others else np.nan)
                self.tables['membership'].append(dict(scenario_id=sid,node_id=name,patient_id=patient,
                    clinical_episode_id=self.episodes[patient], retained=name in nodes, **entry))
                if name in nodes:
                    evidence[name,patient] = entry
                    members[patient].append(name)
        geometry, state = freeze_space(space,lens,d)
        self.tables['geometry'].append(dict(scenario_id=sid, arrays=geometry, state=state,
            emitted_edges=json.dumps(mapped['graph'].get('links',{})), mapper=json.dumps(config),
            epsilon=mapped['epsilon'], patient_order=ids.tolist()))
        self.tables['nonedges'].extend(dict(scenario_id=sid, **row) for row in nearest_non_edges(mapped,d))
        diagnostic,_ = diagnose_uncovered(replace(space,distance=d),mapped,ids,pd.DataFrame(index=range(len(ids))))
        patients = {}
        for row in diagnostic.to_dict('records'):
            patient = row['patient_id']
            i = indices[patient]
            group = members[patient]
            category = ('connected' if any(degrees[k] for k in group) else 'isolated_only' if group else 'uncovered')
            patient_imputed = imputed[i] if imputed is not None else None
            patients[patient] = dict(**row,scenario_id=sid,clinical_episode_id=self.episodes[patient],
                lens_1=lens[i,0],lens_2=lens[i,1],category=category,n_nodes=len(group),
                n_imputed=patient_imputed, member_isolated=any(not degrees[k] for k in group),
                multiple_membership=len(group)>1, distance_reason='' if nodes else 'NO_RETAINED_NODE')
        sources = sorted(set(sources if sources is not None else [self.sources.get(c,c) for c in space.features]))
        meta = dict(scenario_id=sid,experiment_id=sid,representation=representation,imputation=method,
            panel=panel,analysis_role=kind,draw=draw,parameters=json.dumps(json_safe(parameters),sort_keys=True),
            source_columns=json.dumps(sources),cluster_space=space.method, n_features=len(sources),
            estimator='nmf_regularized' if method=='I2' else method,
            n_source=len(ids)+len(self.excluded),n_processed=len(ids), n_nodes=len(nodes),n_edges=len(edges),
            n_components=len(mapped['components']),n_isolated=sum(v==0 for v in degrees.values()),
            n_covered=sum(bool(group) for group in members.values()),
            n_emitted_nodes=len(mapped['graph']['nodes']),
            n_emitted_edges=sum(map(len,mapped['graph'].get('links',{}).values())),
            n_uncovered=len(ids)-sum(bool(group) for group in members.values()),
            fragmentation=ratio(len(mapped['components']),len(nodes)), epsilon=mapped['epsilon'])
        self.scenarios[sid] = dict(ids=ids,nodes=nodes,edges=edges,results={},meta=meta,degrees=degrees,
                                   components=components,members=members,patients=patients,evidence=evidence)
        return self.scenarios[sid]

    def summarize(self, scene, quality):
        meta, nodes, edges = scene['meta'], scene['nodes'], scene['edges']
        sid, results = meta['scenario_id'], scene['results']
        def statistics(kind,key):
            return {method:results.get(method,{}).get(kind,{}).get(key,dict(
                status='insufficient_support',status_reason='NO_REFITS_PLANNED',n_requested=0,n_valid=0,n_evaluable=0,n_recovered=0))
                for method in METHODS}
        stable,unstable = set(),set()
        size_rows = defaultdict(list)
        for name,group in nodes.items():
            stats = statistics('nodes',name)
            if all(r['status']=='stable' for r in stats.values()):
                stable.add(name)
            if any(r['status']=='unstable' for r in stats.values()):
                unstable.add(name)
            stratum = node_size_stratum(len(group))
            size_rows[stratum].append(stats)
            for method,row in stats.items():
                self.tables['nodes'].append(dict(scenario_id=sid,node_id=name,method=method,n_patients=len(group),size_stratum=stratum,
                    component=scene['components'][name],degree=scene['degrees'][name],robust=name in stable,**row))
        # Nodes are overlapping descriptive units; no pooled inferential tests.
        for stratum in SIZE_STRATA:
            rows = size_rows[stratum]
            prefix = 'size_'+stratum+'_'
            both = [r for r in rows if all(v['status'] in {'stable','unstable'} for v in r.values())]
            n_robust = sum(all(v['status']=='stable' for v in r.values()) for r in both)
            meta.update({prefix+'n_nodes':len(rows),prefix+'n_evaluable_both':len(both),
                         prefix+'n_robust':n_robust,prefix+'robust_fraction_evaluable':ratio(n_robust,len(both)),
                         prefix+'n_not_classified_both':len(rows)-len(both)})
            for method in METHODS:
                evaluated = [r[method] for r in rows if r[method]['status'] in {'stable','unstable'}]
                n_stable = sum(r['status']=='stable' for r in evaluated)
                key = prefix+method+'_'
                meta.update({key+'n_classified':len(evaluated),key+'n_stable':n_stable,
                             key+'stable_fraction_classified':ratio(n_stable,len(evaluated)),
                             key+'mean_recovery':pd.Series([r.get('recovery',np.nan) for r in evaluated],dtype=float).mean(),
                             key+'mean_jaccard':pd.Series([r.get('jaccard_mean',np.nan) for r in evaluated],dtype=float).mean()})
        meta.update(n_excluded_emitted_nodes=meta['n_emitted_nodes']-len(nodes),
                    minimum_match_patients=self.settings.get('minimum_match_patients',3),
                    minimum_evaluable_replicates=self.settings.get('minimum_evaluable_replicates',20))
        edge_counts = Counter()
        stable_edges = 0
        for a,b in sorted(edges):
            shared = nodes[a] & nodes[b]
            if not shared:
                raise ValueError('EMPTY_MAPPER_INTERSECTION')
            edge_counts.update(shared)
            identity = dict(scenario_id=sid,edge_id=a+'|'+b,node_a=a,node_b=b)
            stats = statistics('edges',(a,b))
            robust = {a,b} <= stable and all(r['status']=='stable' for r in stats.values())
            support_robust = robust and all(row.get('n_support_evaluable',0)>=self.settings['minimum_evaluable_replicates']
                                           for row in stats.values())
            stable_edges += int(robust)
            for method,row in stats.items():
                self.tables['edges'].append(dict(**identity,method=method,n_a=len(nodes[a]),n_b=len(nodes[b]),
                    support_evaluable_both=support_robust,n_shared=len(shared),jaccard=len(shared)/len(nodes[a]|nodes[b]),fraction_a=len(shared)/len(nodes[a]),
                    fraction_b=len(shared)/len(nodes[b]),single_patient_support=len(shared)==1,robust=robust,
                    status_a=statistics('nodes',a)[method]['status'],status_b=statistics('nodes',b)[method]['status'],**row))
            for patient in sorted(shared):
                item = dict(**identity,patient_id=patient,clinical_episode_id=self.episodes[patient])
                for suffix,node in [('a',a),('b',b)]:
                    item.update({k+'_'+suffix:v for k,v in scene['evidence'][node,patient].items()})
                for method,result in results.items():
                    counter = result['support'].get((a,b,patient),Counter())
                    item.update({method+'_'+k:v for k,v in counts(counter).items()})
                    item[method+'_sampled_recovery'] = ratio(counter['recovered'],counter['sampled'])
                self.tables['support'].append(item)
        stable_members = set().union(*(nodes[k] for k in stable))
        for patient,row in scene['patients'].items():
            row.update(n_edges=edge_counts[patient],member_stable=patient in stable_members,
                       member_unstable=bool(unstable.intersection(scene['members'][patient])))
            for method,result in results.items():
                counter = result['patients'].get(patient,Counter())
                rates = {key:ratio(counter[key],counter['sampled']) for key in ('covered','isolated','co_member')}
                row.update({method+'_'+k:v for k,v in {**counts(counter),**rates}.items()})
            self.tables['patients'].append(row)
        for item in self.excluded.itertuples():
            self.tables['patients'].append(dict(scenario_id=sid,patient_id=str(item.patient_id),
                category='not_eligible',exclusion_reason=item.reason,n_nodes=0,n_edges=0))
        paired = len(results)==2
        qc = paired
        final = self.profile=='full' and meta['panel']=='COMMON' and meta['analysis_role']=='values'
        for method,budget in zip(METHODS,('final_subsampling_replicates','bootstrap_replicates')):
            result = results.get(method,{})
            rows = list(result.get('nodes',{}).values())
            final &= bool(rows and rows[0]['n_requested']>=self.settings[budget])
            qc &= all(r['status']!='QC_FAILED' for r in rows)
            meta[method+'_stable_nodes'] = sum(r['status']=='stable' for r in rows)
            meta[method+'_mean_jaccard'] = pd.Series([r['jaccard_mean'] for r in rows],dtype=float).mean()
            for row in result.get('audit',[]):
                row.update(scenario_id=sid,method=method)
                self.tables['audit'].append(row)
        meta.update(quality.get(meta['imputation'],{}))
        meta.update(n_stable_nodes=len(stable),n_stable_edges=stable_edges,
                    n_stable_patients=len(stable_members),stable_coverage=len(stable_members)/meta['n_processed'],
                    coverage=meta['n_covered']/meta['n_processed'],source_coverage=meta['n_covered']/meta['n_source'],
                    mean_node_size=ratio(sum(map(len,nodes.values())),len(nodes)),
                    max_node_size=max(map(len,nodes.values()),default=0),n_support_patients=len(edge_counts),
                    refit_qc='PASS' if qc else 'QC_FAILED' if paired else 'NOT_EVALUATED',
                    budget='final' if final else 'exploratory',
                    review_eligible=bool(final and qc and stable and meta.get('imputation_qc') and
                        meta['n_covered']/meta['n_processed']>=self.settings['minimum_mapper_coverage'] and
                        meta['fragmentation']<=self.settings['maximum_fragmentation']))
        self.tables['comparison'].append(meta)

    def write(self, directory, benchmark, policy):
        quality = benchmark_quality(benchmark, policy)
        for scene in self.scenarios.values():
            self.summarize(scene, quality)
            scene.clear()
        frames = {}
        for key,filename in FILES.items():
            frame = pd.DataFrame(self.tables[key])
            if frame.empty:
                frame = pd.DataFrame(columns=['scenario_id',*KEYS.get(key,[])])
            path = directory/filename
            if path.suffix=='.csv':
                frame.to_csv(path,index=False)
            else:
                frame.to_parquet(path,index=False)
            path.chmod(0o600)
            self.tables.pop(key,None)
            if key in ('nodes','edges','patients','support','membership','comparison'):
                frames[key] = frame
        status = 'PENDING_REVIEW' if frames['comparison'].review_eligible.any() else 'NO_STABLE_REFERENCE'
        descriptor = dict(schema_version='graph02.mapper.nodes.v1', object_type='node',
            reference_status=status, approved_reference=None, projection_authorized=False,
            profile=self.profile,scenario_ids=sorted(self.scenarios),
            sha256_by_artifact={name:digest(directory/name) for name in FILES.values()})
        return descriptor,frames
