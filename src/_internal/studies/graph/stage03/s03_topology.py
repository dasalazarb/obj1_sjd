"""Local descriptive profiles. Never read a reconstruction as a clinical value."""
from collections import defaultdict
from contextlib import ExitStack
import csv
from functools import lru_cache
import json
import numpy as np
import pandas as pd

from .s03_construct_validation import _dependencies, _paths
from .s03_profiles import ENDPOINT_RANGES, observed_values, numeric, profile_value_kind

FILES = {'nodes':'03_node_clinical_profiles.csv','edges':'03_edge_clinical_profiles.csv',
         'groups':'03_patient_topology_profiles.csv','contrast':'03_edge_clinical_contrasts.csv',
         'support':'03_edge_support_patients.parquet','patients':'03_patient_edge_support_summary.parquet',
         'cross':'03_cross_scenario_topology_profiles.csv','agreement':'03_graph_matched_clinical_differences.csv',
         'domains':'03_graph_topology_domain_coverage.csv','status':'03_graph_topology_status.csv'}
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
    @lru_cache(maxsize=4096)
    def summarize(group):
        rows = []
        ids = np.array([index[p] for p in group if p in index],dtype=int)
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

    def columns(sources):
        return [(*context,'N1' if paths[context[1]] & sources else 'N2',level,statistic)
                for context,level,statistic,_,_ in views]
    return summarize,columns


def cross_profiles(sid, reference, nodes, target, summarize, threshold):
    # Every scenario uses the same verified patient-to-episode mapping.
    candidates = {}
    for a,left in reference.items():
        candidates[a] = sorted((len(left & right)/len(left | right),b) for b,right in nodes.items()
                               if left & right and len(left & right)/len(left | right)>=threshold)
    for a,options in candidates.items():
        if not options:
            yield [sid,target,a,None,None,0,0,None,None]
        for score,b in reversed(options):
            merges = sum(any(k==b for _,k in group) for group in candidates.values())
            lhs,rhs = summarize(frozenset(reference[a])),summarize(frozenset(nodes[b]))
            common = [(x,y) for x,y in zip(lhs,rhs) if x[3] and y[3]]
            # Keep the aligned estimates in their original units in the companion table.
            gap = np.mean([abs(x[3]/x[1]-y[3]/y[1]) for x,y in common]) if common else None
            yield [sid,target,a,b,score,len(options),merges,len(common),gap]


def clinical_differences(sid, target, matches, groups, edges, schema, summarize):
    """Follow the best node correspondence, without using connectivity to choose it."""
    best = {}
    for _,_,a,b,*_ in matches:
        if b is not None:
            best.setdefault(a,b)

    def differences(reference_id, matched_id, label, left, right):
        for meta,x,y in zip(schema,summarize(frozenset(left)),summarize(frozenset(right))):
            if x[3] and y[3]:
                yield [sid,target,reference_id,matched_id,label,*meta,x[3],y[3],x[5],y[5],y[5]-x[5]]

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


def characterize(directory, frames, selected, validation, descriptor, threshold, minimum):
    tables = frames['topology']
    patients, support = tables['patients'].copy(),tables['support']
    keys = ['scenario_id','patient_id','clinical_episode_id']
    enriched = support.merge(patients[keys+['n_nodes','n_edges','n_imputed','lens_1','lens_2','eps']],
                             on=keys,validate='many_to_one',how='left')
    enriched.to_parquet(directory/FILES['support'],index=False)
    patients['processed'] = patients.category.isin(['connected','isolated_only','uncovered'])
    patients['uncovered'] = patients.category.eq('uncovered')
    patients['supports_edge'] = patients.n_edges.gt(0)
    recurrence = patients.groupby(keys[1:],dropna=False)[['processed','uncovered','supports_edge']].transform('sum')
    for field in recurrence:
        patients['scenarios_'+field] = recurrence[field]
    patients['intermittent_uncovered'] = recurrence.uncovered.gt(0) & recurrence.uncovered.lt(recurrence.processed)
    patients['persistent_uncovered'] = recurrence.processed.gt(0) & recurrence.processed.eq(recurrence.uncovered)
    patients.to_parquet(directory/FILES['patients'],index=False)
    membership = tables['membership']
    groups = defaultdict(dict)
    for (sid,node),group in membership.loc[membership.retained.eq(True)].groupby(['scenario_id','node_id']):
        groups[sid][node] = set(group.patient_id)
    by_category = defaultdict(dict)
    for (sid,category),group in patients.groupby(['scenario_id','category']):
        by_category[sid][category] = set(group.patient_id)
    for flag in ('member_stable','member_unstable','member_isolated','supports_edge'):
        for sid,group in patients.loc[patients[flag].eq(True)].groupby('scenario_id'):
            by_category[sid][flag] = set(group.patient_id)
    edges = defaultdict(list)
    for row in tables['edges'].drop_duplicates(['scenario_id','edge_id']).itertuples():
        edges[row.scenario_id].append(row)
    summarize,columns = profile_engine(frames,selected,validation)
    status, previews, plot_rows = [],{},[]
    lookup = {(s.representation,s.panel):s.scenario_id for s in tables['comparison'].itertuples()
              if s.imputation=='I0' and s.analysis_role=='values'}
    with ExitStack() as stack:
        writers = {}
        for name,fields in dict(nodes=FIELDS+SUMMARY,groups=FIELDS+SUMMARY,edges=FIELDS+SUMMARY,
                contrast=FIELDS+['n_shared_observed','n_exclusive_observed','shared_minus_exclusive','status','reason'],
                domains=['scenario_id','object_id','group','view','domain','n_observed_cells','n_eligible_cells'],
                agreement=['scenario_id','reference_scenario','reference_id','matched_id','group',
                           *FIELDS[3:],'n_reference','n_matched','reference_estimate','matched_estimate','difference'],
                cross=['scenario_id','reference_scenario','reference_node','matched_node','jaccard','split_candidates',
                       'merge_references','n_comparable_profile_cells','mean_absolute_observability_difference']).items():
            file = stack.enter_context((directory/FILES[name]).open('w',newline='',encoding='utf-8'))
            writers[name] = csv.writer(file)
            writers[name].writerow(fields)
        for scenario in tables['comparison'].itertuples():
            sid = scenario.scenario_id
            nodes = groups[sid]
            schema = columns(set(json.loads(scenario.source_columns)))
            status.append(dict(scenario_id=sid,analysis_role=scenario.analysis_role,reference_status=descriptor['reference_status'],
                n_nodes=len(nodes),n_edges=len(edges[sid]),nodes='DESCRIPTIVE' if nodes else 'NOT_ESTIMABLE',
                edges='DESCRIPTIVE' if edges[sid] else 'NOT_ESTIMABLE',window='DESCRIPTIVE' if selected else 'NOT_AVAILABLE'))
            def write(name, obj, label, group):
                profile = summarize(frozenset(group))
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
                if name in ('edges','nodes'):
                    # Compact restricted preview. Full profiles remain in the private CSV.
                    preview = []
                    for meta,row in zip(schema,profile):
                        if row[3]>=minimum and (row[8] is None or min(row[8],row[3]-row[8])>=minimum):
                            preview.append([meta[0],meta[1],meta[4],meta[5],round(row[5],4),row[3],row[1]])
                            if sid=='R0' and row[8] is None:
                                plot_rows.append([name,obj,label,meta[0],meta[1],row[5],row[3]])
                        if len(preview)>=12:
                            break
                    previews.setdefault(sid,{}).setdefault(obj,{})[label] = preview
                return profile
            for name,group in nodes.items():
                write('nodes',name,'members',group)
            for name,group in by_category[sid].items():
                write('groups',name,name,group)
            for edge in edges[sid]:
                subsets = edge_groups(nodes[edge.node_a],nodes[edge.node_b])
                rows = {label:write('edges',edge.edge_id,label,group) for label,group in subsets.items()}
                for side in ('A_only','B_only'):
                    for meta,shared,exclusive in zip(schema,rows['shared'],rows[side]):
                        valid = shared[3] and exclusive[3]
                        diff = shared[5]-exclusive[5] if valid else None
                        writers['contrast'].writerow((sid,edge.edge_id,side,*meta,shared[3],exclusive[3],diff,
                            'DESCRIPTIVE' if valid else 'NOT_ESTIMABLE',shared[-1] or exclusive[-1]))
            target = lookup.get((scenario.representation,scenario.panel),'R0')
            if target==sid:
                target = 'R0'
            if sid!=target:
                matches = list(cross_profiles(sid,groups[target],nodes,target,summarize,threshold))
                writers['cross'].writerows(matches)
                writers['agreement'].writerows(clinical_differences(sid,target,matches,groups,edges,schema,summarize))
    pd.DataFrame(status).to_csv(directory/FILES['status'],index=False)
    for path in FILES.values():
        (directory/path).chmod(0o600)
    return previews,plot_rows
