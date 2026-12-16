"""Restricted, offline clinical explorer consuming already computed Graph03 tables."""
import json
from pathlib import Path
import numpy as np
import networkx as nx
import pandas as pd
from plotly.offline import get_plotlyjs
from src.studies.graph._pipeline import digest,json_safe,write_json
from ..stage02.s02_node_report import payload,static_clinical
from ..stage02.s02_reporting import save_figure,plt
from .s03_topology import FILES


def report(staging,frames,descriptor,previews,plot_rows,baseline,minimum):
    root=staging['stage']
    folder=staging.get('figures',root)
    inventory=pd.read_csv(root/FILES['scenarios'],dtype={'scenario_id':str})
    detailed=inventory.loc[inventory.detailed_profile.eq(True)]
    keep=set(detailed.scenario_id)
    chosen={k:v.loc[v.scenario_id.isin(keep)].copy() for k,v in frames.items()}
    static_clinical(plot_rows,folder)
    # Overview from frozen aggregate results; show only the detailed policy.
    overview=detailed.reindex(columns=['scenario_id','experiment_family','representation',
        'panel','imputation','mask','weight','coverage','stable_coverage','n_stable_nodes','n_nodes'])
    overview.to_csv(folder/'03_graph_topology_overview_source.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    colors={'clinical_values':'#32669b','clinical_values_pcoa':'#64748b',
            'clinical_observation_fusion':'#268879','availability_only':'#b47b30',
            'observation_control':'#8665a7','historical':'#64748b'}
    for family,part in overview.groupby('experiment_family'):
        ax.scatter(part.coverage,part.stable_coverage,label=family.replace('_',' '),
                   c=colors.get(family,'#64748b'),alpha=.7,s=35)
    ax.set(xlim=(0,1.03),ylim=(0,1.03),xlabel='Patients covered / eligible',
           ylabel='Patients in robust nodes / eligible',
           title='Clinical and observation structures · frozen Graph02')
    if not overview.empty:
        ax.legend(fontsize=8,frameon=False)
    save_figure(fig,folder,'03_graph_topology_overview')
    data=payload(chosen,previews,baseline)
    # Retain Graph02's internal aliases; expose only the exact canonical
    # analytic keys in this private Graph03 view. Never read names/MRN.
    patient_keys=sorted(chosen['patients'].patient_id.unique())
    episode_keys=sorted(chosen['patients'].clinical_episode_id.dropna().unique())
    displayed=set().union(*(set(scene['patients']) for scene in data['scenes'].values()))
    data['patient_ids']={f'P{i+1:04}':str(p) for i,p in enumerate(patient_keys) if f'P{i+1:04}' in displayed}
    data['episode_ids']={f'E{i+1:04}':str(p) for i,p in enumerate(episode_keys)}
    aliases={str(p):f'P{i+1:04}' for i,p in enumerate(patient_keys)}
    visits=pd.read_parquet(root/FILES['episode_followup'])
    data['episode_followup']={}
    for p,part in visits.groupby('patient_id'):
        if str(p) in aliases and aliases[str(p)] in displayed:
            data['episode_followup'][aliases[str(p)]]=part[
                ['clinical_episode_id','endpoint','day_from_index','value','window']].to_dict('records')
    # Reuse the same observed snapshot summaries for nodes and the exact
    # uncovered patient category. No individual feature matrix is embedded.
    data['node_feature_profiles']={}
    data['comparison_feature_catalog']={}
    columns=['scenario_id','object_id','group','view','source_column','domain','unit',
             'role','level','statistic','n_observed','n_eligible','estimate',
             'q25','q75','n_level']
    for name in ('nodes','groups'):
        for part in pd.read_csv(root/FILES[name],usecols=columns,
                                dtype={'scenario_id':str,'object_id':str,'level':str},
                                chunksize=100000,low_memory=False):
            part=part.loc[part.scenario_id.isin(keep) & part.view.eq('snapshot')]
            if name=='groups':
                part=part.loc[part.object_id.eq('uncovered') & part.group.eq('uncovered')]
            else:
                part=part.loc[part.group.eq('members')]
            # Keep the source inventory, but never expose a categorical label
            # that only occurs in suppressed cells.
            for sid,source,statistic in part[
                    ['scenario_id','source_column','statistic']].drop_duplicates().itertuples(index=False,name=None):
                catalog=data['comparison_feature_catalog'].setdefault(sid,{})
                catalog.setdefault(source,dict(statistic=statistic,levels=[]))
            part=part.loc[part.n_observed.ge(minimum) &
                          (part.n_level.isna() |
                           (part.n_level.ge(minimum) &
                            (part.n_observed-part.n_level).ge(minimum)))]
            for row in part.itertuples(index=False):
                if pd.isna(row.estimate):
                    continue
                if row.statistic=='proportion' and pd.notna(row.level):
                    levels=data['comparison_feature_catalog'][row.scenario_id][row.source_column]['levels']
                    if row.level not in levels:
                        levels.append(row.level)
                        levels.sort()
                features=data['node_feature_profiles'].setdefault(row.scenario_id,{})
                key='__uncovered__' if name=='groups' else row.object_id
                features.setdefault(row.source_column,[]).append([
                    key,row.statistic,row.level,row.estimate,row.q25,row.q75,
                    row.n_observed,row.n_eligible,row.unit,row.domain,row.role])
    relevance=pd.read_csv(root/FILES['clinical_relevance'],dtype={'scenario_id':str,'level':str})
    # Only adequately supported summaries enter the report; no pair identities.
    shown=relevance.loc[relevance.status.eq('DESCRIPTIVE')].copy()
    data['clinical_relevance']=shown.to_dict('records')
    # Static companion: same source table, no ranking or cross-source pooling.
    markers=['essdai__total','esspri__total','pro__profad_total','pro__mdafs_global','pro__sf36_pcs']
    focus=shown.loc[shown.source_column.isin(markers) & shown.experiment_family.eq('clinical_values') &
                    shown.panel.eq('NATIVE') & shown.statistic.eq('median')].copy()
    focus.to_csv(folder/'03_graph_clinical_relevance_source.csv',index=False)
    fig,axes=plt.subplots(1,len(markers),figsize=(16,5),sharey=True,layout='constrained')
    for ax,source in zip(axes,markers):
        subset=focus.loc[focus.source_column.eq(source)]
        for imp,part in subset.groupby('imputation'):
            ax.scatter(part.relative_similarity,part.representation,label=imp,s=24,alpha=.75)
        ax.axvline(0,color='gray',lw=.8)
        ax.set(xlim=(-1,1),title=source.replace('__',' '),xlabel='Relative similarity')
        if not subset.empty:
            ax.legend(fontsize=7,frameon=False)
    fig.suptitle('Clinical organization within frozen value scenarios · descriptive')
    save_figure(fig,folder,'03_graph_clinical_relevance')
    data['status']=descriptor['reference_status']
    data['profile']=descriptor.get('profile','historical')
    data['inventory']=overview.to_dict('records')
    data['n_inventory']=len(inventory)
    data['minimum']=minimum
    objects=pd.read_csv(root/FILES['objects'],dtype={'scenario_id':str,'object_id':str})
    for row in objects.loc[objects.scenario_id.isin(keep)].to_dict('records'):
        scene=data['scenes'][row['scenario_id']]
        object_type='nodes' if row['object_type']=='node' else 'edges'
        item=scene[object_type][row['object_id']]
        item['evidence']={k:row.get(k) for k in ('stability_class','edge_evidence',
            'size_stratum','component','support_evaluable_both','single_patient_support')}
        item['metrics']={k:v for k,v in row.items() if k.startswith(('classic_bootstrap_','repeated_subsampling_'))}
    family=detailed.set_index('scenario_id').experiment_family.to_dict()
    for sid,scene in data['scenes'].items():
        scene['family']=family[sid]
        # Display-only force layout. The frozen lens coordinates, nodes,
        # memberships and edges remain untouched.
        graph=nx.Graph()
        graph.add_nodes_from(sorted(scene['nodes']))
        graph.add_edges_from((e['a'],e['b']) for e in scene['edges'].values())
        scene['layout']={str(k):[float(x),float(y)] for k,(x,y) in
                         nx.spring_layout(graph,seed=42,iterations=80).items()}
        scene['group_profiles']={k[6:]:v for k,v in scene['profiles'].items() if k.startswith('group:')}
        scene['profiles']={k:v for k,v in scene['profiles'].items() if not k.startswith('group:')}
        scene['observation']={}
        scene['administrative']={}
        scene['longitudinal']={}
        scene['comparisons']=[]
        # Suppress an entire edge source partition when one of its three
        # displayed groups fails the preview support policy.
        for eid in scene['edges']:
            profiles=scene['profiles'].get(eid,{})
            keys=lambda group:{tuple(r[:4]) for r in profiles.get(group,[])}
            common=keys('A_only')&keys('shared')&keys('B_only')
            for group in profiles:
                profiles[group]=[r for r in profiles[group] if tuple(r[:4]) in common]
    for name in ('observation','administrative','longitudinal'):
        table=pd.read_csv(root/FILES[name],dtype={'scenario_id':str,'object_id':str})
        for row in table.to_dict('records'):
            scene=data['scenes'].get(row['scenario_id'])
            if scene is None:
                continue
            key=row['object_id']; label=row['group']
            if name=='longitudinal':
                if 0<row['n_observed_patients']<minimum or 0<row['n_group']-row['n_observed_patients']<minimum:
                    for field in ('n_observed_patients','n_verified_visits','n_patients_2plus',
                                  'median_first','median_last','median_change_first_to_last','median_last_followup_years',
                                  'n_episode_visits','n_baseline_observed'):
                        row[field]=None
                    row['status']='WITHHELD'
                    row['reason']='SMALL_OBSERVED_OR_COMPLEMENT_CELL'
                # Do not embed individual longitudinal records.
                scene[name].setdefault(key,{}).setdefault(label,[]).append(row)
            else:
                # The HTML is local restricted, but small clinical cells are
                # still withheld. Administrative small levels and their
                # complements are not displayed.
                if name=='administrative' and (row['n_patients']<minimum or
                   0<row['n_selected_baseline']-row['n_patients']<minimum):
                    continue
                if name=='observation':
                    obj=scene['nodes'].get(key) or scene['edges'].get(key)
                    if key in scene['edges']:
                        e=scene['edges'][key]
                        a,b=map(lambda n:set(scene['nodes'][n]['p']),(e['a'],e['b']))
                        counts={'A_only':len(a-b),'shared':len(a&b),'B_only':len(b-a)}
                        if min(counts.values())<minimum:
                            continue
                    elif obj and len(obj['p'])<minimum:
                        continue
                    elif obj is None and row['n_group']<minimum:
                        continue
                scene[name].setdefault(key,{}).setdefault(label,[]).append(row)
    pairs=pd.read_csv(root/FILES['pairs'],dtype={'scenario_id':str,'reference_scenario':str})
    cross=pd.read_csv(root/FILES['cross'],dtype={'scenario_id':str,'reference_scenario':str})
    for row in pairs.to_dict('records'):
        scene=data['scenes'].get(row['scenario_id'])
        if scene is not None:
            scene['comparisons'].append(row)
    for sid,part in cross.groupby('scenario_id'):
        if sid in data['scenes']:
            data['scenes'][sid]['matches']=part.to_dict('records')
    target=staging.get('reports',root)/'03_graph_node_edge_characterization.html'
    content=json.dumps(json_safe(data),allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    template=Path(__file__).with_name('s03_topology_explorer.html').read_text()
    target.write_text(template.replace('/*PLOTLY*/',get_plotlyjs()).replace('/*DATA*/',content))
    target.chmod(0o600)
    summary=dict(scenarios=len(inventory),detailed_scenarios=len(keep),
        reference_status=data['status'],report=target.name,
        n_patients=int(baseline.patient_id.nunique()),n_features=int(inventory.n_features.max()),
        n_without_nodes=int(inventory.n_nodes.eq(0).sum()),sha256=digest(target),
        n_nodes=len(frames['nodes'])//2,n_edges=len(frames['edges'])//2,
        clinical_values='observed_only',identity_display='canonical_analytic_ids_local_only',shareable_export_allowed=False)
    for destination in ('logs','qc'):
        if destination in staging:
            write_json(staging[destination]/'03_graph_topology_summary.json',summary)
    print(f'Graph03 Mapper {summary}',flush=True)
    return summary
