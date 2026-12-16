"""Local descriptive profiles. Never read a reconstruction as a clinical value."""
from collections import defaultdict, OrderedDict
from contextlib import ExitStack
import csv
import json
import numpy as np
import pandas as pd

from .s03_construct_validation import _dependencies, _paths
from .s03_profiles import ENDPOINT_RANGES, observed_values, numeric, profile_value_kind
from .s03_topology_context import scenario_inventory,object_status,comparison_plan,clinical_roles,recurrence,patient_groups
from .s03_topology_observation import observation_engine,administrative_engine,longitudinal_profiles,OBS_FIELDS
from ..stage02.s02_parallel import ordered_map
from .s03_episode_followup import episode_profiles, FIELDS as EPISODE_FIELDS
from .s03_clinical_relevance import evaluate as clinical_relevance, FILE as RELEVANCE_FILE

FILES = {'nodes':'03_node_clinical_profiles.csv','edges':'03_edge_clinical_profiles.csv',
         'groups':'03_patient_topology_profiles.csv','contrast':'03_edge_clinical_contrasts.csv',
         'support':'03_edge_support_patients.parquet','patients':'03_patient_edge_support_summary.parquet',
         'cross':'03_cross_scenario_topology_profiles.csv','agreement':'03_graph_matched_clinical_differences.csv',
         'domains':'03_graph_topology_domain_coverage.csv','status':'03_graph_topology_status.csv',
         'scenarios':'03_graph_topology_scenarios.csv','objects':'03_graph_topology_objects.csv',
         'roles':'03_graph_topology_source_roles.csv','pairs':'03_graph_topology_comparison_plan.csv',
         'observation':'03_graph_topology_observation.csv','administrative':'03_graph_topology_administrative.csv',
         'longitudinal':'03_graph_topology_longitudinal.csv',
         'endpoint_audit':'03_graph_topology_endpoint_audit.csv',
         'episode_followup':'03_graph_topology_episode_followup.parquet',
         'clinical_relevance':RELEVANCE_FILE}
FIELDS = ['scenario_id','object_id','group','view','source_column','domain','unit','role','level','statistic']
SUMMARY = ['n_patients','n_eligible','n_not_applicable','n_observed','n_missing','estimate','q25','q75',
           'n_level','status','reason']


def edge_groups(left, right):
    return {'A_only':left-right, 'shared':left & right, 'B_only':right-left}


def clinical_snapshot(master, baseline, validation):
    """Use the existing Screen score limits on the exact Graph02 episode only."""
    from src.studies.graph._baseline_preparation import KEYS, INDEX_DATE, _date_source
    sources = [name for name in ENDPOINT_RANGES if name in master]
    pop = validation['pop_column']
    if validation.get('compare_populations') and pop in master:
        sources.append(pop)
    companions = [name+suffix for name in sources for suffix in ('__measurement_date','_measurement_date')
                  if name+suffix in master]
    values = master[KEYS+sources+companions].copy()
    values[KEYS] = values[KEYS].astype('string')
    selected = baseline[KEYS+[INDEX_DATE]].merge(values,on=KEYS,how='left',validate='one_to_one')
    for name in sources:
        if name in ENDPOINT_RANGES:
            scores = numeric(selected[name])
            selected[name] = scores.where(scores.between(0,ENDPOINT_RANGES[name]))
        for date in (name+'__measurement_date',name+'_measurement_date'):
            if date in selected:
                valid = _date_source(selected,date).le(_date_source(selected,INDEX_DATE))
                selected[name] = selected[name].where(selected[date].isna() | valid)
    return selected.set_index('patient_id')[sources]


def clinical_views(frames, selected, validation):
    baseline = frames['baseline_raw'].set_index('patient_id')
    registry = frames['clinical_registry'].drop_duplicates('source_column').set_index('source_column')
    snapshot = baseline.loc[:, baseline.columns.intersection(registry.index)].copy()
    if 'clinical_snapshot' in frames:
        snapshot = snapshot.join(frames['clinical_snapshot'].drop(columns=list(snapshot),errors='ignore'),validate='one_to_one')
    window = pd.DataFrame(index=baseline.index)
    for source, data in selected.items():
        if data.patient_id.duplicated().any():
            raise ValueError('DUPLICATE_WINDOW_MEASUREMENT')
        window[source] = data.set_index('patient_id').value
    lineage = _dependencies(frames['feature_sets'],frames['clinical_registry'],validation)
    paths = {c:set(_paths(lineage,c)) for c in set(snapshot)|set(window)}
    views = []
    for view,values in [('snapshot',snapshot),('day0_to_6_calendar_months',window)]:
        for source, raw in values.items():
            spec = registry.loc[source] if source in registry.index else {}
            unit = spec.get('unit','source_units')
            if source in ENDPOINT_RANGES:
                unit = 'score'
                spec = dict(clinical_domain='activity_and_symptoms',kind='numeric')
            if view!='snapshot' and 'unit' in selected[source]:
                units = selected[source].unit.dropna().unique()
                if len(units)>1:
                    raise ValueError('NONCOMPARABLE_WINDOW_UNITS')
                if len(units):
                    unit = units[0]
            clean, numbers = observed_values(raw),numeric(raw)
            kind = profile_value_kind(raw,clean,numbers,spec.get('kind'))
            context = (view,source,spec.get('clinical_domain',''),unit)
            structural = raw.astype('string').str.lower().isin(['structural','not_applicable'])
            if view=='snapshot' and 'not_applicable' in frames:
                structural |= raw.index.isin(frames['not_applicable'].get(source,()))
            if kind=='numeric':
                views.append((context,'','median',numbers.to_numpy(float),structural.to_numpy(bool)))
            else:
                labels = clean.astype('string')
                levels = sorted(labels.dropna().unique())
                for level in levels or ['']:
                    indicator = labels.eq(level).astype('Float64').to_numpy(float,na_value=np.nan)
                    views.append((context,level,'proportion',indicator,structural.to_numpy(bool)))
    return views,paths


def profile_engine(frames, selected, validation):
    views,paths = clinical_views(frames,selected,validation)
    index = {p:i for i,p in enumerate(frames['baseline_raw'].patient_id)}
    def calculate(group):
        rows = []
        ids = np.array(sorted(index[p] for p in group if p in index),dtype=int)
        for context,level,statistic,values,structural in views:
            eligible = ids[~structural[ids]]
            observed = values[eligible]
            observed = observed[np.isfinite(observed)]
            n = len(observed)
            estimate = q25 = q75 = count = None
            if n and statistic=='median':
                q25,estimate,q75 = np.quantile(observed,[.25,.5,.75])
            elif n:
                count = int(observed.sum())
                estimate = count/n
            reason = ('' if n else 'EMPTY_GROUP' if not group else 'NO_SELECTED_BASELINE'
                      if not len(ids) else 'NO_OBSERVED_VALUES')
            rows.append((len(group),len(eligible),len(ids)-len(eligible),n,len(eligible)-n,
                         estimate,q25,q75,count,'DESCRIPTIVE' if n else 'NOT_ESTIMABLE',reason))
        return rows

    # Cache identical patient sets across scenarios. Parallelize only missing
    # sets, on small immutable arrays; the parent remains the sole writer.
    cache = OrderedDict()
    def put(group, rows):
        cache[group] = rows
        cache.move_to_end(group)
        if len(cache)>4096:
            cache.popitem(last=False)
    def summarize(group):
        group=frozenset(group)
        if group not in cache:
            put(group,calculate(group))
        else:
            cache.move_to_end(group)
        return cache[group]
    def prepare_groups(groups,workers):
        todo=list(dict.fromkeys(frozenset(g) for g in groups))
        todo=[g for g in todo if g not in cache]
        for group,rows in ordered_map(lambda group:(group,calculate(group)),todo,workers,bounded=True):
            put(group,rows)
    summarize.prepare_groups=prepare_groups
    def columns(roles):
        return [(*context,roles[context[1]]['role'],level,statistic)
                for context,level,statistic,_,_ in views]
    columns.views=views
    columns.paths=paths
    columns.sources=sorted(paths)
    return summarize,columns


def membership_matches(reference,nodes,threshold):
    """Only membership determines correspondence; no clinical values involved."""
    candidates = {a:sorted(((len(left & right)/len(left | right),b)
                           for b,right in nodes.items() if left & right and
                           len(left & right)/len(left | right)>=threshold),
                          key=lambda x:(-x[0],x[1]))
                  for a,left in reference.items()}
    incoming = defaultdict(int)
    for options in candidates.values():
        for _,b in options:
            incoming[b]+=1
    output=[]
    for a,options in candidates.items():
        if not options:
            output.append((a,None,None,0,0,'UNMATCHED_REFERENCE'))
        for score,b in options:
            state = ('SPLIT_MERGE' if len(options)>1 and incoming[b]>1 else
                     'SPLIT' if len(options)>1 else 'MERGE' if incoming[b]>1 else 'UNIQUE')
            output.append((a,b,score,len(options),incoming[b],state))
    for b in nodes:
        if not incoming[b]:
            output.append((None,b,None,0,0,'UNMATCHED_TARGET'))
    return output


def cross_profiles(sid,reference,nodes,target,summarize,threshold,matched=None):
    if matched is None:
        matched=membership_matches(reference,nodes,threshold)
    for a,b,score,splits,merges,state in matched:
        common=[]
        if a is not None and b is not None:
            lhs,rhs=summarize(frozenset(reference[a])),summarize(frozenset(nodes[b]))
            common=[(x,y) for x,y in zip(lhs,rhs) if x[3] and y[3]]
        gap=np.mean([abs(x[3]/x[1]-y[3]/y[1]) for x,y in common]) if common else None
        yield [sid,target,a,b,score,splits,merges,len(common) if common else None,gap,state]


def clinical_differences(sid,target,matches,groups,edges,schema,reference_schema,summarize):
    """Compare unique node matches and their oriented edges only."""
    best = {a:b for _,_,a,b,*rest in matches if rest[-1]=='UNIQUE'}
    def differences(reference_id,matched_id,label,left,right):
        for meta,reference_meta,x,y in zip(schema,reference_schema,summarize(frozenset(left)),summarize(frozenset(right))):
            if x[3] and y[3]:
                yield [sid,target,reference_id,matched_id,label,*meta,x[3],y[3],x[5],y[5],y[5]-x[5],reference_meta[4]]
    for a,b in best.items():
        yield from differences(a,b,'members',groups[target][a],groups[sid][b])
    matching = {frozenset([e.node_a,e.node_b]):e.edge_id for e in edges[sid]}
    for edge in edges[target]:
        a,b = edge.node_a,edge.node_b
        u,v = best.get(a),best.get(b)
        new_id = matching.get(frozenset([u,v]))
        if new_id is None:
            continue
        left = edge_groups(groups[target][a],groups[target][b])
        right = edge_groups(groups[sid][u],groups[sid][v])
        for label in left:
            yield from differences(edge.edge_id,new_id,label,left[label],right[label])


def characterize(directory, frames, selected, validation, descriptor, threshold, minimum, *, resolutions=None, workers=1, episode_data=None, episode_audit=None):
    tables = frames['topology']
    inventory = scenario_inventory(tables['comparison'])
    inventory.to_csv(directory/FILES['scenarios'],index=False)
    plans = comparison_plan(inventory)
    patients = recurrence(tables['patients'],inventory)
    support = tables['support']
    keys = ['scenario_id','patient_id','clinical_episode_id']
    enriched = support.merge(patients[keys+['n_nodes','n_edges','n_imputed','lens_1','lens_2','eps']],
                             on=keys,validate='many_to_one',how='left')
    enriched.to_parquet(directory/FILES['support'],index=False)
    patients.to_parquet(directory/FILES['patients'],index=False)
    membership = tables['membership']
    groups = defaultdict(dict)
    for (sid,node),group in membership.loc[membership.retained.eq(True)].groupby(['scenario_id','node_id']):
        groups[sid][node] = set(group.patient_id)
    by_category = patient_groups(patients)
    edges = defaultdict(list)
    for row in tables['edges'].drop_duplicates(['scenario_id','edge_id']).itertuples():
        edges[row.scenario_id].append(row)
    node_status = object_status(tables['nodes'])
    edge_status = object_status(tables['edges'],edge=True)
    objects = [dict(row,object_type=kind) for kind,items in [('node',node_status),('edge',edge_status)]
               for row in items.values()]
    object_frame=pd.DataFrame(objects) if objects else pd.DataFrame(columns=['scenario_id','object_id','object_type','stability_class'])
    object_frame.to_csv(directory/FILES['objects'],index=False)
    summarize,columns = profile_engine(frames,selected,validation)
    observe=observation_engine(frames)
    administrative=administrative_engine(frames['baseline_raw'])
    detailed = inventory.loc[inventory.detailed_profile]
    role_maps = {}
    role_rows = []
    for row in detailed.to_dict('records'):
        sid=row['scenario_id']
        roles=clinical_roles(row,inventory,columns.sources,columns.paths,validation)
        role_maps[sid]=roles
        for source,role in roles.items():
            role_rows.append(dict(scenario_id=sid,source_column=source,**role))
    pd.DataFrame(role_rows,columns=['scenario_id','source_column','tier','role','value_defining',
        'observation_linked','observation_scope_known','inferential_eligible','reason']).to_csv(directory/FILES['roles'],index=False)
    clinical_relevance(directory,detailed,groups,role_maps,columns.views,
                       frames['baseline_raw'].patient_id,minimum)
    status, previews, plot_rows, followup_groups = [],{},[],[]
    # Prefer prespecified clinical marker panels; otherwise take a bounded
    # deterministic preview. The complete data stay in restricted tables.
    markers = {r['source_column'] for r in validation.get('clinical_marker_panels',[])}
    if markers:
        markers |= set(ENDPOINT_RANGES)
    for row in inventory.to_dict('records'):
        sid=row['scenario_id']
        status.append(dict(scenario_id=sid,analysis_role=row['analysis_role'],
            experiment_family=row['experiment_family'],reference_status=descriptor['reference_status'],
            detailed_profile=row['detailed_profile'],profile_reason=row['profile_reason'],
            n_nodes=len(groups[sid]),n_edges=len(edges[sid]),
            nodes=('DESCRIPTIVE' if groups[sid] else 'NOT_ESTIMABLE') if row['detailed_profile'] else 'INVENTORY_ONLY',
            edges=('DESCRIPTIVE' if edges[sid] else 'NOT_ESTIMABLE') if row['detailed_profile'] else 'INVENTORY_ONLY',
            window='DESCRIPTIVE' if selected and row['detailed_profile'] else 'NOT_AVAILABLE'))
    with ExitStack() as stack:
        writers = {}
        for name,fields in dict(nodes=FIELDS+SUMMARY,groups=FIELDS+SUMMARY,edges=FIELDS+SUMMARY,
                contrast=FIELDS+['n_shared_observed','n_exclusive_observed','shared_minus_exclusive','status','reason'],
                domains=['scenario_id','object_id','group','view','domain','n_observed_cells','n_eligible_cells'],
                observation=['scenario_id','object_type','object_id','group','n_group','domain',*OBS_FIELDS,'observed_fraction'],
                administrative=['scenario_id','object_type','object_id','group','field','level','n_patients','n_selected_baseline'],
                agreement=['scenario_id','reference_scenario','reference_id','matched_id','group',
                           *FIELDS[3:],'n_reference','n_matched','reference_estimate','matched_estimate','difference',
                           'reference_role','comparison_type'],
                cross=['scenario_id','reference_scenario','reference_node','matched_node','jaccard','split_candidates',
                       'merge_references','n_comparable_profile_cells','mean_absolute_observability_difference',
                       'match_type','comparison_type']).items():
            file = stack.enter_context((directory/FILES[name]).open('w',newline='',encoding='utf-8'))
            writers[name] = csv.writer(file)
            writers[name].writerow(fields)
        for scenario in detailed.to_dict('records'):
            sid = scenario['scenario_id']
            nodes = groups[sid]
            schema = columns(role_maps[sid])
            edge_sets={edge.edge_id:edge_groups(nodes[edge.node_a],nodes[edge.node_b]) for edge in edges[sid]}
            sets=[*nodes.values(),*by_category[sid].values(),
                  *(g for parts in edge_sets.values() for g in parts.values())]
            summarize.prepare_groups(sets,workers)
            def write(name, obj, label, group):
                group=frozenset(group)
                profile = summarize(group)
                domains = defaultdict(lambda:[0,0])
                seen = set()
                for meta,row in zip(schema,profile):
                    writers[name].writerow((sid,obj,label,*meta,*row))
                    view,source,domain = meta[:3]
                    if (view,source) not in seen:
                        seen.add((view,source))
                        domains[view,domain][0] += row[3]
                        domains[view,domain][1] += row[1]
                for (view,domain),counts in domains.items():
                    writers['domains'].writerow([sid,obj,label,view,domain,*counts])
                kind={'nodes':'node','edges':'edge','groups':'patient_group'}[name]
                for counts in observe(group):
                    writers['observation'].writerow((sid,kind,obj,label,len(group),*counts))
                for counts in administrative(group):
                    writers['administrative'].writerow((sid,kind,obj,label,*counts))
                # Display only approved-size cells. Store full data privately;
                # the explorer contains bounded observed summaries, no raw matrix.
                preview=[]
                for meta,row in zip(schema,profile):
                    if markers and meta[1] not in markers:
                        continue
                    if row[3]>=minimum and (row[8] is None or min(row[8],row[3]-row[8])>=minimum):
                        preview.append([meta[0],meta[1],meta[4],meta[5],round(row[5],4),row[3],row[1],
                                        meta[2],row[6],row[7],meta[3]])
                        if sid=='R0' and name in ('nodes','edges') and row[8] is None:
                            plot_rows.append([name,obj,label,meta[0],meta[1],row[5],row[3]])
                    if len(preview)>=24:
                        break
                # Separate keys prevent a patient-category name from colliding with a node.
                preview_key=obj if name!='groups' else 'group:'+obj
                previews.setdefault(sid,{}).setdefault(preview_key,{})[label] = preview
                if scenario['primary_technical'] and (name=='groups' or
                    (name=='nodes' and node_status[sid,obj]['robust'])):
                    followup_groups.append((sid,obj,label,group))
                return profile
            for name,group in nodes.items():
                write('nodes',name,'members',group)
            for name,group in by_category[sid].items():
                write('groups',name,name,group)
            for edge in edges[sid]:
                subsets=edge_sets[edge.edge_id]
                rows={label:write('edges',edge.edge_id,label,group) for label,group in subsets.items()}
                for side in ('A_only','B_only'):
                    for meta,shared,exclusive in zip(schema,rows['shared'],rows[side]):
                        valid = shared[3] and exclusive[3]
                        writers['contrast'].writerow((sid,edge.edge_id,side,*meta,shared[3],exclusive[3],
                            shared[5]-exclusive[5] if valid else None,
                            'DESCRIPTIVE' if valid else 'NOT_ESTIMABLE',shared[-1] or exclusive[-1]))
        # Match independent explicit scenario pairs; no implicit historical fallback.
        pair_tasks=[(i,pair.scenario_id,pair.reference_scenario,pair.comparison_type,
                     groups[pair.reference_scenario],groups[pair.scenario_id])
                    for i,pair in plans.iterrows() if pair.status=='PLANNED']
        def match_task(task):
            i,sid,target,kind,reference,nodes=task
            return i,sid,target,kind,membership_matches(reference,nodes,threshold)
        matched_pairs=list(ordered_map(match_task,pair_tasks,workers,bounded=True))
        for i,sid,target,kind,matched in matched_pairs:
            summarize.prepare_groups([*groups[target].values(),*groups[sid].values()],workers)
            matches=list(cross_profiles(sid,groups[target],groups[sid],target,summarize,threshold,matched))
            writers['cross'].writerows([*row,kind] for row in matches)
            writers['agreement'].writerows([*row,kind] for row in clinical_differences(sid,target,matches,groups,edges,
                columns(role_maps[sid]),columns(role_maps[target]),summarize))
            plans.loc[i,'status']='DESCRIPTIVE' if any(r[-1]=='UNIQUE' for r in matches) else 'NOT_ESTIMABLE'
            plans.loc[i,'reason']='' if plans.loc[i,'status']=='DESCRIPTIVE' else 'NO_UNIQUE_NODE_CORRESPONDENCE'
    plans.to_csv(directory/FILES['pairs'],index=False)
    pd.DataFrame(status).to_csv(directory/FILES['status'],index=False)
    strict=longitudinal_profiles(followup_groups,frames['baseline_raw'],resolutions or {},validation)
    strict['time_basis']='VERIFIED_MEASUREMENT_DATE_REQUIRED'
    strict['n_episode_visits']=None
    if episode_data is None:
        episode_data=pd.DataFrame(columns=EPISODE_FIELDS)
    else:
        episode=episode_profiles(followup_groups,episode_data,validation,episode_audit)
        if not episode.empty:
            strict=pd.concat([strict,episode],ignore_index=True)
    strict.to_csv(directory/FILES['longitudinal'],index=False)
    episode_data.to_parquet(directory/FILES['episode_followup'],index=False)
    endpoint_audits=[]
    for endpoint,resolution in (resolutions or {}).items():
        source=resolution.audits['temporal_source']
        counts=resolution.audits['resolution'].drop(columns=['status','reason'],errors='ignore')
        endpoint_audits.append(source.merge(counts,on='endpoint',validate='one_to_one',suffixes=('','_resolution')))
    audit=pd.concat(endpoint_audits,ignore_index=True) if endpoint_audits else pd.DataFrame(columns=['endpoint','status','reason'])
    if episode_audit is not None:
        audit=audit.merge(episode_audit,on='endpoint',how='outer',validate='one_to_one')
    audit.to_csv(directory/FILES['endpoint_audit'],index=False)
    for path in FILES.values():
        (directory/path).chmod(0o600)
    return previews,plot_rows
