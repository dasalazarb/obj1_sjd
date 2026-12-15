"""Offline restricted views shared by the two transactional publishers."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs
from src.studies.graph._pipeline import digest, json_safe, write_json
from .s02_reporting import save_figure, plt

MODES = ('repeated_subsampling','classic_bootstrap')


def static_graphs(frames, folder):
    comparison = frames['comparison']
    overview = comparison[(comparison.panel=='COMMON') & (comparison.draw==0)]
    if overview.empty:
        overview = comparison[comparison.analysis_role=='historical']
    fields = ['normalized_mae','prediction_coverage','coverage','stable_coverage',
              'repeated_subsampling_mean_jaccard','classic_bootstrap_mean_jaccard']
    fig,ax = plt.subplots(figsize=(10,max(3,len(overview)*.3)))
    matrix = overview.reindex(columns=fields).to_numpy(float)
    if len(matrix):
        image = ax.imshow(matrix,aspect='auto',cmap='viridis',vmin=0,vmax=max(1,np.nanmax(matrix)))
        fig.colorbar(image,ax=ax)
        ax.set_yticks(range(len(matrix)),overview.imputation+' / '+overview.representation)
        ax.set_xticks(range(len(fields)),['NMAE','Predicted','Covered','Robust coverage','J subsample','J bootstrap'],
                      rotation=20,ha='right')
    ax.set_title('Mapper method comparison · blank cells unavailable')
    save_figure(fig,folder,'02_graph_node_comparison')
    fig,axes = plt.subplots(2,4,figsize=(13,5),sharex=True)
    for i,mode in enumerate(MODES):
        subset = frames['nodes'].query('method==@mode')
        for ax,field in zip(axes[i],('jaccard_mean','evaluable_fraction','recovery',mode+'_covered')):
            source = frames['patients'] if field.endswith('_covered') else subset
            if field in source:
                ax.hist(source[field].dropna(),bins=np.linspace(0,1,16),color=['#187969','#44568a'][i])
            ax.set_title('Patient coverage' if field.endswith('_covered') else field.replace('_',' '))
        axes[i,0].set_ylabel(mode.replace('_',' '))
    fig.tight_layout()
    save_figure(fig,folder,'02_graph_node_distributions')


def mapper_atlas(scenes, folder):
    """One panel per full fit. Isotropic scaling preserves the fitted lens."""
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    stem = '02_graph_mapper_atlas'
    colors = {'stable':'#167463','unstable':'#475c96'}
    def color(obj):
        states = [obj[mode][0] for mode in MODES]
        return colors['stable'] if all(s=='stable' for s in states) else (
            colors['unstable'] if 'unstable' in states else '#a8b4bf')

    with PdfPages(folder/(stem+'.pdf')) as pdf:
        ordered = list(scenes.items())
        for offset in range(0,len(ordered),12):
            fig,ax = plt.subplots(figsize=(12,14))
            ax.set(xlim=(0,3),ylim=(-.15,4.2),aspect='equal')
            ax.axis('off')
            ax.set_title('Mapper · node area = members · edge width = shared patients',loc='left')
            handles = [Line2D([],[],marker='o',linestyle='',color=c,label=t)
                       for c,t in [('#167463','Stable in both'),('#475c96','Unstable in at least one'),
                                   ('#a8b4bf','Limited support / QC')]]
            handles.append(Line2D([],[],marker='x',linestyle='',color='#923f15',label='Uncovered'))
            ax.legend(handles=handles,ncol=4,loc='lower center',frameon=False)
            for index,(sid,scene) in enumerate(ordered[offset:offset+12]):
                x,y = index%3,3-index//3
                ax.text(x+.04,y+.94,scene['imp']+' / '+scene['rep']+' · '+sid,fontsize=7)
                values = list(scene['patients'].values())
                if not values:
                    ax.text(x+.1,y+.5,'No eligible patients',fontsize=8)
                    continue
                points = np.array([v[:2] for v in values])
                xy = [x+.5,y+.47]+.78*(points-(points.max(axis=0)+points.min(axis=0))/2)/max(np.ptp(points,axis=0).max(),1e-12)
                positions = dict(zip(scene['patients'],xy))
                centers = {k:np.mean([positions[p] for p in n['p']],axis=0) for k,n in scene['nodes'].items()}
                missing = xy[[v[3]=='uncovered' for v in values]]
                if len(missing):
                    ax.scatter(*missing.T,s=9,c='#923f15',marker='x',lw=.7)
                edges = list(scene['edges'].values())
                if edges:
                    ax.add_collection(LineCollection([(centers[e['a']],centers[e['b']]) for e in edges],
                        colors=[color(e) for e in edges],linewidths=[.4+.6*np.sqrt(len(e['p'])) for e in edges]))
                if centers:
                    nodes = list(scene['nodes'].values())
                    ax.scatter(*np.array(list(centers.values())).T,s=[8*len(n['p']) for n in nodes],
                               c=[color(n) for n in nodes],edgecolors='white',lw=.6,zorder=3)
                ax.text(x+.04,y+.02,'Lens 1 × 2 · '+str(len(missing))+' uncovered',fontsize=8)
            pdf.savefig(fig)
            if offset==0:
                fig.savefig(folder/(stem+'.png'),dpi=150)
            plt.close(fig)


def static_clinical(rows,folder):
    data = pd.DataFrame(rows,columns=['object','id','group','view','source','estimate','observed'])
    fig,axes = plt.subplots(1,2,figsize=(12,5))
    for ax,name in zip(axes,['nodes','edges']):
        panel = data[(data.object==name)&(data.view=='snapshot')]
        if panel.empty:
            ax.text(.5,.5,'No publishable cells',ha='center')
            ax.axis('off')
        else:
            panel = panel[panel.source==panel.source.iloc[0]].head(12)
            ax.scatter(panel.estimate,np.arange(len(panel)),color='#137465')
            ax.set_yticks(range(len(panel)),[f'{r.id} {r.group} (n={r.observed})' for r in panel.itertuples()])
            ax.set_xlabel('Observed median · '+panel.source.iloc[0])
        ax.set_title('Historical R0 · '+name)
    fig.tight_layout()
    data.to_csv(folder/'03_graph_topology_observed_source.csv',index=False)
    save_figure(fig,folder,'03_graph_topology_observed')


def payload(frames, previews=None, baseline=None):
    """Project an allowlist only. No raw IDs, dates, free text or patient matrices."""
    patients = frames['patients']
    aliases = {p:f'P{i+1:04}' for i,p in enumerate(sorted(patients.patient_id.unique()))}
    episodes = {p:f'E{i+1:04}' for i,p in enumerate(sorted(patients.clinical_episode_id.dropna().unique()))}
    scenes = {}
    for row in frames['comparison'].itertuples():
        raw = getattr(row, 'parameters', None)
        params = json.loads(raw) if isinstance(raw, str) and raw.strip() else {}
        scenes[row.scenario_id] = dict(
            role=row.analysis_role, panel=row.panel, draw=row.draw,
            setting=params.get('parameter', params.get('ablation')), mask=params.get('mask'), weight=params.get('weight'),
            label=' / '.join(map(str,[row.imputation,row.representation,row.panel,
            row.analysis_role,row.draw,row.scenario_id])),rep=row.representation,imp=row.imputation,
            patients={},nodes={},edges={},profiles=(previews or {}).get(row.scenario_id,{}))
    for row in patients.itertuples():
        if row.category in ('not_eligible','not_estimable'):
            continue
        scenes[row.scenario_id]['patients'][aliases[row.patient_id]] = [
            row.lens_1,row.lens_2,episodes[row.clinical_episode_id],row.category,row.coverage_reason,
            row.distance_to_covered,row.n_imputed,row.local_dbscan_neighbors]
    members = defaultdict(list)
    for row in frames['membership'].itertuples():
        if row.retained:
            members[row.scenario_id,row.node_id].append(aliases[row.patient_id])
    for key in ('nodes','edges'):
        for row in frames[key].itertuples():
            scene = scenes[row.scenario_id]
            if key=='nodes':
                item = scene[key].setdefault(row.node_id,dict(p=members[row.scenario_id,row.node_id],degree=row.degree))
            else:
                item = scene[key].setdefault(row.edge_id,dict(p=[],a=row.node_a,b=row.node_b,j=row.jaccard,detail={}))
            item[row.method] = [row.status,row.n_recovered,row.n_evaluable,row.n_requested]
    allowed = {}
    if baseline is not None:
        fields = [c for c in ('lab__albumin__value','lab__hemoglobin__value','pro__sf36_pcs','pro__sf36_mcs',
                              'ext__ocular_schirmer_min') if c in baseline]
        allowed = {aliases[p]:row.dropna().to_dict() for p,row in baseline.set_index('patient_id')[fields].iterrows()}
    for row in frames['support'].itertuples():
        item = scenes[row.scenario_id]['edges'][row.edge_id]
        alias = aliases[row.patient_id]
        item['p'].append(alias)
        item['detail'][alias] = [row.lower_a,row.upper_a,row.lower_b,row.upper_b,
            row.dbscan_a,row.dbscan_b,row.neighbors_including_self_a,row.neighbors_including_self_b,
            row.nearest_other_member_a,row.nearest_other_member_b,
            *[getattr(row,m+'_sampled_recovery',None) for m in MODES]]
    return dict(scenes=scenes,observed=allowed)


def report(stage, staging, frames, descriptor, previews=None, plot_rows=None, baseline=None):
    root = staging['stage']
    folder = staging.get('figures',root)
    if stage=='02':
        static_graphs(frames,folder)
    else:
        static_clinical(plot_rows,folder)
    data = payload(frames,previews,baseline)
    if stage=='02':
        mapper_atlas(data['scenes'],folder)
    data['status'] = descriptor['reference_status']
    target = staging.get('reports',root)/('02_graph_node_stability.html' if stage=='02' else '03_graph_node_edge_characterization.html')
    content = json.dumps(json_safe(data),allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    template = Path(__file__).with_name('s02_node_explorer.html').read_text()
    target.write_text(template.replace('/*PLOTLY*/',get_plotlyjs()).replace('/*DATA*/',content))
    target.chmod(0o600)
    summary = dict(scenarios=len(data['scenes']),reference_status=data['status'],report=target.name,
        n_patients=frames['patients'].patient_id.nunique(),n_features=int(frames['comparison'].n_features.max()),
        n_without_nodes=int(frames['comparison'].n_nodes.eq(0).sum()),
        sha256=digest(target),n_nodes=len(frames['nodes'])//2,n_edges=len(frames['edges'])//2,
        clinical_values='observed_only' if stage=='03' else 'not_displayed',shareable_export_allowed=False)
    for destination in ('logs','qc'):
        if destination in staging:
            write_json(staging[destination]/f'{stage}_graph_topology_{destination}.json',summary)
    print(f"Graph{stage} Mapper {summary}")
    return summary
