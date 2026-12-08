"""Source-backed technical figures and summaries, including negative findings."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_figure(fig,folder,name):
    for ext in ('png','pdf'):
        fig.savefig(folder/f'{name}.{ext}',bbox_inches='tight',dpi=180)
    plt.close(fig)


def figures(results,stability,folder,registry,coverage,alignment=None):
    count=max(1,len(results))
    fig,axes=plt.subplots(1,count,figsize=(4*count,4),squeeze=False)
    for ax,(name,item) in zip(axes[0],results.items()):
        mapped=item['mapped']; lens=item['space'].lens
        reference_colors={c:plt.get_cmap('tab10')(c%10) for c in range(max(10,len(results.get('R0',item)['mapped']['community_sets'])))}
        matched={c:c for c in range(len(mapped['community_sets']))} if name=='R0' else {
            row['candidate']:row['reference'] for row in (alignment or [])
            if row['representation_id']==name and row['jaccard']>=.5}
        colors=[reference_colors.get(matched.get(int(h)),(.55,.55,.55,1.)) if np.isfinite(h) else (.75,.75,.75,1.) for h in mapped['hard']]
        ax.scatter(lens[:,0],lens[:,1],c=colors,s=14,alpha=.4,zorder=1)
        positions={node:lens[sorted(patients)].mean(axis=0) for node,patients in mapped['nodes'].items()}
        for left,right in mapped['nerve'].edges():
            if left in positions and right in positions:
                a,b=positions[left],positions[right]
                ax.plot([a[0],b[0]],[a[1],b[1]],color='#777777',lw=.8,alpha=.6,zorder=2)
        for community,group in enumerate(mapped['communities']):
            for node in group:
                x,y=positions[node]
                ax.scatter(x,y,s=12+8*len(mapped['nodes'][node]),
                    color=reference_colors.get(matched.get(community),(.55,.55,.55,1.)),
                    edgecolors='white',linewidths=.6,alpha=.85,zorder=3)
        uncovered=~mapped['covered']
        if uncovered.any(): ax.scatter(lens[uncovered,0],lens[uncovered,1],marker='x',s=22,color='#333333',zorder=4)
        pending=name=='R2' and not registry.loc[registry.included_R2,'clinically_approved'].all()
        title=f'{name}: coverage {mapped["covered"].mean():.1%}'
        if pending: title+='\nEXPLORATORY / mapping pending clinical approval'
        ax.set(title=title,xlabel='Lens 1',ylabel='Lens 2')
    fig.suptitle('Exploratory Mapper: node sizes show support; edges show shared patients')
    fig.text(.5,-.02,'Colors match R0 communities at Jaccard >= 0.5; gray = unmatched; x = uncovered. Communities are not progression branches.',ha='center',fontsize=9)
    save_figure(fig,folder,'02_graph_topologies')
    fig,ax=plt.subplots(figsize=(9,4))
    if not stability.empty:
        part=stability.loc[(stability.phase=='final') & stability.representation_id.isin(results)]
        x=np.arange(len(part)); score=pd.to_numeric(part.stability,errors='coerce').to_numpy(float)
        valid=np.isfinite(score)
        ax.errorbar(x[valid],score[valid],yerr=np.vstack([np.maximum(0,score[valid]-part.ci_low.to_numpy(float)[valid]),np.maximum(0,part.ci_high.to_numpy(float)[valid]-score[valid])]),fmt='o')
        ax.set(xticks=x,xticklabels=[f'{r.representation_id}/C{r.community_id}/{r.method}' for r in part.itertuples()],ylim=(0,1.05))
        ax.tick_params(axis='x',rotation=90)
    ax.set(title='Subsampling and classic bootstrap: separate matching estimates, 95% Wilson intervals',ylabel='Matching fraction')
    save_figure(fig,folder,'02_graph_stability')
    fig,ax=plt.subplots(figsize=(9,4))
    if coverage:
        data=pd.DataFrame(coverage)
        data=data.loc[data.representation_id.eq('R0')]
        ax.bar(data.clinical_domain,data.observed_fraction)
    ax.set(title='Primary representation: clinical-domain observation coverage',ylabel='Observed fraction',ylim=(0,1))
    save_figure(fig,folder,'02_graph_domain_coverage')
    fig,ax=plt.subplots(figsize=(8,4))
    weights=[]
    for identifier,item in results.items():
        for row in item['space'].weights.to_dict('records'):
            weights.append({'representation_id':identifier,**row})
    data=pd.DataFrame(weights)
    if not data.empty:
        selected=data.loc[data.representation_id.isin(['R0','R2'])]
        if not selected.empty:
            ax.bar(np.arange(len(selected)),selected.weight_applied)
            ax.set(xticks=np.arange(len(selected)),xticklabels=selected.block)
            ax.tick_params(axis='x',rotation=90)
    title='Estimated block normalization weights; no clinical selection'
    if 'R2' in results and not registry.loc[registry.included_R2,'clinically_approved'].all(): title+='\nR2: EXPLORATORY / mapping pending clinical approval'
    ax.set(title=title,ylabel='Weight')
    save_figure(fig,folder,'02_graph_domain_weights')


def diagnostic_figures(observation, comparisons, experiments, folder, registry, minimum=5):
    """Aggregate figures only. Unestimable figures get an inventory row."""
    inventory=[]
    def finish(fig,name):
        save_figure(fig,folder,'02_graph_'+name)
        for ext in ('png','pdf'): inventory.append(dict(artifact='02_graph_'+name+'.'+ext,status='COMPLETE',reason=''))
    def unavailable(name,reason):
        for ext in ('png','pdf'): inventory.append(dict(artifact='02_graph_'+name+'.'+ext,status='NOT_ESTIMABLE',reason=reason))
    features=observation['features']; labels=observation['community_labels']
    domain=[c for c in features if c.startswith('clinical_domain__')]
    groups=[c for c,n in labels.value_counts().items() if n>=minimum]
    if domain and groups:
        matrix=np.array([features.loc[labels.eq(c),domain].mean().to_numpy() for c in groups]).T
        fig,ax=plt.subplots(figsize=(max(6,len(groups)*1.5),5))
        im=ax.imshow(matrix,vmin=0,vmax=1,aspect='auto',cmap='viridis')
        ax.set(yticks=np.arange(len(domain)),yticklabels=[c.split('__',1)[1] for c in domain],xticks=np.arange(len(groups)),
            xticklabels=[f'{c} (n={int(labels.eq(c).sum())})' for c in groups],title='R0 fixed panel: observed fraction by domain and assignment')
        ax.tick_params(axis='x',rotation=45); fig.colorbar(im,ax=ax)
        finish(fig,'missingness_domain_heatmap')
    else: unavailable('missingness_domain_heatmap','INSUFFICIENT_AGGREGATE_DOMAIN_SUPPORT')
    coverage=observation['coverage']; eligible=coverage.groupby('mapper_covered').filter(lambda g:len(g)>=minimum)
    if not eligible.empty:
        means=eligible.groupby('mapper_covered').observed_fraction.mean()
        fig,ax=plt.subplots(figsize=(6,4)); ax.bar([str(c) for c in means.index],means)
        ax.set(title=f'R0 observed fraction by Mapper coverage (eligible n={len(eligible)})',xlabel='Mapper covered',ylabel='Fraction observed',ylim=(0,1))
        finish(fig,'missingness_coverage')
    else: unavailable('missingness_coverage','INSUFFICIENT_COVERAGE_GROUP_SUPPORT')
    controls=observation['controls']
    if controls:
        fig,axes=plt.subplots(1,len(controls),figsize=(4*len(controls),4),squeeze=False)
        for ax,(mode,item) in zip(axes[0],controls.items()):
            mapped=item['mapped']; lens=item['space'].lens
            for patients in mapped['nodes'].values():
                if len(patients)<minimum: continue
                x,y=lens[sorted(patients)].mean(axis=0); ax.scatter(x,y,s=10*len(patients),alpha=.5)
            ax.set(title=f'{mode} ({item["space"].method}): n={len(lens)}\ncoverage={mapped["covered"].mean():.1%}',xlabel='Fitted lens 1',ylabel='Fitted lens 2')
        fig.suptitle('Observation sensitivities: node aggregates; small nodes suppressed')
        finish(fig,'missingness_topologies')
    else: unavailable('missingness_topologies','NO_ESTIMABLE_OBSERVATION_CONTROLS')
    data=pd.DataFrame(comparisons)
    part=data.loc[data.experiment_id.isin(['N2a/missingness_only','N2b/administrative_only','N2c/missingness_plus_admin','N2d/domain_missingness_only','M1/value_plus_mask_sensitivity'])].copy()
    if 'ari_primary' in part and part.ari_primary.notna().any():
        part=part.loc[part.ari_primary.notna()]
        fig,ax=plt.subplots(figsize=(8,4)); ax.bar(part.experiment_id,part.ari_primary)
        ax.set(xticks=np.arange(len(part)),xticklabels=[f'{r.experiment_id.split("/")[0]} (n={r.n_common})' for r in part.itertuples()],ylabel='ARI on common supported hard assignments',title='Observation controls versus R0; full cohort and common denominators in CSV')
        finish(fig,'missingness_vs_reference')
    else: unavailable('missingness_vs_reference','INSUFFICIENT_COMMON_SUPPORTED_ASSIGNMENTS_OR_CLASSES')
    part=observation['group_comparison']
    part=part.loc[part.status.eq('COMPLETE') & part.metric.isin(['observed_fraction','knn_mean_distance','nearest_neighbor_distance','local_density_percentile'])]
    if not part.empty:
        fig,axes=plt.subplots(1,len(part),figsize=(4*len(part),4),squeeze=False)
        for ax,row in zip(axes[0],part.itertuples()):
            ax.errorbar([0],[row.effect],yerr=[[max(0,row.effect-row.ci_low)],[max(0,row.ci_high-row.effect)]],fmt='o')
            ax.axhline(0,color='gray'); ax.set(title=f'{row.metric}\ncovered n={row.n_covered}; uncovered n={row.n_uncovered}',xticks=[],ylabel='Uncovered − covered, patient bootstrap 95% interval')
        finish(fig,'uncovered_diagnostics')
    else: unavailable('uncovered_diagnostics','INSUFFICIENT_COVERAGE_GROUP_SUPPORT')
    data=pd.DataFrame(experiments)
    part=data.loc[data.experiment_id.str.startswith(('A1/','A2/','A6/')) & data.status.eq('COMPLETE')]
    if 'ari_primary' in part and part.ari_primary.notna().any():
        part=part.loc[part.ari_primary.notna()]
        fig,ax=plt.subplots(figsize=(10,4)); ax.bar(part.experiment_id,part.ari_primary)
        ax.set(ylabel='ARI versus R0 on supported common patients',title='Prespecified ablative refits; no clinical outcome selection')
        ax.tick_params(axis='x',rotation=70); finish(fig,'domain_ablation')
    else: unavailable('domain_ablation','NO_ESTIMABLE_ABLATION_COMPARISON')
    return inventory


def results_summary(path,results,perturbations,experiments,comparisons,registry,observation,stability,qc):
    """Execution-derived answers, including negative findings and interpretation limits."""
    def table(frame,columns):
        if frame.empty: return 'No estimable rows.\n'
        data=frame.reindex(columns=columns).fillna('NA')
        return '| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+''.join('| '+' | '.join(str(v).replace('|',';') for v in row)+' |\n' for row in data.itertuples(index=False,name=None))
    mapped=results['R0']['mapped']; n=len(mapped['covered'])
    text=['# Graph02: análisis exploratorio técnico',
        'La validez clínica no está establecida. No se usaron Pop, ESSDAI, ESSPRI ni otros desenlaces para seleccionar una representación.',
        f'Estado: {qc["release_status"]}; ejecución: {qc["execution_status"]}; QC primario: {qc["primary_qc"]}.',
        f'Cohorte: {n}; columnas R0: {len(results["R0"]["space"].features)}; cobertura: {int(mapped["covered"].sum())}/{n} ({mapped["covered"].mean():.2%}); no cubiertos: {int((~mapped["covered"]).sum())}.',
        '## Registro clínico y R2',
        f'Fuentes seleccionadas sin mapear: {registry.loc[registry.selected_in_primary & registry.clinical_domain.eq("UNMAPPED"),"source_column"].nunique()}. La auditoría por fuente está en 02_graph_clinical_feature_mapping_audit.csv. Los dominios provienen del catálogo clínico de Effective.',
        table(registry.loc[registry.selected_in_primary].groupby('clinical_domain').agg(n_original_sources=('source_column','nunique'),n_encoded_features=('feature','size'),n_unique_constructs=('derivation_group','nunique'),n_approved_encoded=('clinically_approved','sum'),n_technical_encoded=('exploratory_technical_eligible','sum')).reset_index(),['clinical_domain','n_original_sources','n_encoded_features','n_unique_constructs','n_approved_encoded','n_technical_encoded']),
        table(pd.DataFrame(experiments).loc[lambda d:d.experiment_id.isin(['R0','R2','A5/context_excluded'])],['experiment_id','status','reason','evidence_level','n_patients','n_features','n_domains_effective','mapper_coverage']),
        ('R2: '+next((r.get('evidence_level','NOT_ESTIMABLE') for r in experiments if r['experiment_id']=='R2'),'NOT_ESTIMABLE')+'. EXPLORATORY / mapping pending clinical approval cuando la evidencia sea provisional. Los pesos singulares, constructos y dominios efectivos están en 02_graph_domain_contributions.csv. Las exclusiones técnicas y las revisiones de unidades/tiempo pendientes son explícitas en la auditoría; estandarizar dentro de cada fuente no armoniza unidades incompatibles.'),
        '## Contrastes y denominadores',table(pd.DataFrame(comparisons).loc[lambda d:d.experiment_id.isin(['R2','A5/context_excluded']) | d.experiment_id.str.startswith(('N2','M1/'))],['experiment_id','n_total','n_covered_reference','n_covered_control','n_covered_both','n_common','fraction_of_total','ari_primary','nmi_primary','jaccard_full_mean','comparison_status','comparison_reason']),
        'El control N2 legacy mezcla ausencia y administración; un ARI próximo a cero sobre una intersección pequeña no descarta estructura del proceso de observación. N2a usa solo máscaras, N2b solo administración, N2c bloques balanceados y N2d dominio/instrumento. M1 incorpora valores e indicadores con refit.',
        '## Estabilidad',table(stability.loc[stability.representation_id.isin(['R0','R2','A5/context_excluded']) & stability.phase.eq('final')],['representation_id','community_id','method','n_requested','n_success','n_evaluable','stability','ci_low','ci_high','qc_status']),
        'Submuestreo sin reemplazo y bootstrap con reemplazo son estimaciones distintas; los intervalos Wilson usan refits evaluables y no establecen estabilidad incondicional.',
        '## Proceso de observación',table(observation['summary'],['panel','group_type','group','n_patients','n_observation_units','n_missing','missing_fraction']),
        'N5/N6 conservan filas completas de máscaras y contrastan su asociación con etiquetas; p=(1+extremos)/(B+1). Son análisis exploratorios múltiples, no identifican MCAR/MAR/MNAR ni etiología. N6 requiere estratos de protocolo/era verificados y suficientes.',
        table(observation['diagnostic'].drop_duplicates('model'),['model','status','reason','n_patients','n_covered','n_uncovered','auc_mean','auc_p025','auc_p975']),
        '## Pacientes sin cobertura',table(observation['reason_summary'],['coverage_reason','n_patients','n_total','fraction_of_total','status']),
        table(observation['group_comparison'].loc[lambda d:d.metric.isin(['observed_fraction','knn_mean_distance','nearest_neighbor_distance'])],['metric','status','reason','n_covered','n_uncovered','mean_covered','mean_uncovered','effect','ci_low','ci_high']),
        'La completitud y el soporte geométrico se describen por separado; no se reasignan pacientes ni se optimiza Mapper para aumentar cobertura. Las máscaras R0 deduplican codificaciones, por lo que sus porcentajes no equivalen al porcentaje de celdas codificadas ausentes del release histórico.',
        '## Inventario de experimentos',table(pd.DataFrame(experiments),['experiment_id','status','reason','n_patients','n_common']),
        '## Límites y Graph03',
        'Graph03 puede consumir el contrato congelado tras validar los archivos y el QC; no recompone Mapper/PCA. Una comunidad estable no implica fenotipo validado, progresión temporal ni subtipo etiológico. Siguen pendientes la revisión clínica humana del mapa, temporalidad, unidades y anticircularidad. Las fuentes usadas para definir el grafo no son validadores independientes.',
        'Limitaciones: '+ '; '.join(qc['limitations']),
        'artifact_risk=false es una regla automática limitada a los controles efectivamente estimados. No establece ausencia de sesgo administrativo. Los archivos por paciente son internos/restringidos; el inventario de privacidad excluye todos los artefactos de exportación automática hasta revisión institucional.']
    path.write_text('\n\n'.join(text)+'\n')


def privacy_inventory(artifacts):
    """Deny by default: an inventory is not authorization for public export."""
    return [dict(artifact=artifact,classification='INTERNAL_RESTRICTED',
        shareable_export_allowed=False,reason='NIH_publication_review_required;patient_artifacts_never_auto_exported')
        for artifact in artifacts]


def missingness_method_figures(root,spaces,tables,minimum_cell,reference_results=None):
    """Aggregate-only figure sources; every PNG/PDF has a colocated source CSV."""
    from src.studies.graph._pipeline import save_table
    folder=root
    artifacts=[]
    registry=pd.DataFrame(tables['method_registry'])
    def finish(fig,name,source,denominator):
        stem='02_graph_missingness_'+name
        fig.text(.5,-.05,denominator+'; NOT_ESTIMABLE = insufficient support. R2 is exploratory.',ha='center',fontsize=8)
        save_table(folder/(stem+'_source.csv'),source)
        save_figure(fig,folder,stem)
        artifacts.extend([stem+'_source.csv', stem+'.png', stem+'.pdf'])
    for reference in ['R0','R2']:
        entries=registry.loc[registry.reference_id.eq(reference)&~registry.experiment_id.str.contains('/')]
        fig,axes=plt.subplots(1,4,figsize=(16,4)); source=[]
        for ax,identifier in zip(axes,[reference,*[reference+'-'+m for m in ['I','D','M']]]):
            item=(reference_results or {}).get(reference) if identifier==reference else spaces.get(identifier)
            status=entries.loc[entries.experiment_id.eq(identifier)]
            if item is None:
                ax.text(.5,.5,identifier+'\n'+(status.status.iloc[0] if len(status) else 'NOT_ESTIMABLE'),ha='center',transform=ax.transAxes)
                source.append(dict(experiment_id=identifier,status=status.status.iloc[0] if len(status) else 'NOT_ESTIMABLE'))
            else:
                mapped=item['mapped']; lens=item['space'].lens
                positions={node:lens[sorted(patients)].mean(axis=0) for node,patients in mapped['nodes'].items() if len(patients)>=minimum_cell}
                for a,b in mapped['nerve'].edges():
                    if a in positions and b in positions:
                        ax.plot([positions[a][0],positions[b][0]],[positions[a][1],positions[b][1]],color='gray',lw=.6)
                        source.append(dict(experiment_id=identifier,record_type='edge',source_node=a,target_node=b,status='COMPLETE'))
                for node,(x,y) in positions.items():
                    count=len(mapped['nodes'][node]); ax.scatter(x,y,s=10+5*count,color='#307f9a')
                    source.append(dict(experiment_id=identifier,record_type='node',node_id=node,lens_1=x,lens_2=y,n_support=count,
                        n_total=len(lens),status='COMPLETE'))
                if not positions: ax.text(.5,.5,'No nodes above publication support',ha='center',transform=ax.transAxes)
                ax.set_title(identifier)
            ax.set(xlabel='Lens 1',ylabel='Lens 2')
        finish(fig,'method_topologies_'+reference,source,f'Node unions among reference baseline patients; support < {minimum_cell} suppressed; no patient scatter or temporal direction')
    specifications=[
        ('method_stability','method_stability','stability','Conditional matching fraction; separate subsampling/bootstrap'),
        ('method_coverage','method_coverage','coverage_fraction','Covered patients / all reference baseline patients'),
        ('imputation_validation','imputation_validation','normalized_mae','Artificially hidden observed cells; disjoint training/evaluation patients'),
        ('pairwise_support','distance_support_summary','estimable_pair_fraction','Estimable unordered pairs / n(n−1)/2 within each panel'),
        ('method_comparison_heatmap','cross_method_comparisons','distance_spearman','Common finite unordered pairs of the same reference patients')]
    for name,table,metric,denominator in specifications:
        data=pd.DataFrame(tables[table]); fig,axes=plt.subplots(1,2,figsize=(12,4)); sources=[]
        if name=='method_comparison_heatmap':
            metrics=['ari_primary','nmi_primary','jaccard_common_mean','distance_spearman','neighbor_preservation']
            for ax,reference in zip(axes,['R0','R2']):
                ids=[reference+'-'+m for m in ['I','D','M']]
                part=data.reindex(columns=list(dict.fromkeys([*data.columns,'experiment_id',*metrics])))
                part=part.loc[part.experiment_id.isin(ids)].drop_duplicates('experiment_id').set_index('experiment_id').reindex(ids)
                matrix=part[metrics].to_numpy(float)
                ax.imshow(np.ma.masked_invalid(matrix),vmin=-1,vmax=1,cmap='coolwarm',aspect='auto')
                ax.set_xticks(np.arange(len(metrics)),['ARI','NMI','Jaccard','distance rho','kNN'],rotation=45,ha='right')
                ax.set_yticks(np.arange(3),ids); ax.set_title(reference)
                for i in range(3):
                    for j in range(len(metrics)):
                        ax.text(j,i,f'{matrix[i,j]:.2f}' if np.isfinite(matrix[i,j]) else 'NE',ha='center',va='center',fontsize=8)
                for identifier,row in part.iterrows():
                    sources.append(dict(reference_id=reference,experiment_id=identifier,**{c:row.get(c,np.nan) for c in [*metrics,'n_common','n_total','n_valid_distance_pairs','status']}))
            finish(fig,name,sources,'ARI/NMI/Jaccard: common supported assignments; geometry: common finite pairs; NE = NOT_ESTIMABLE')
            continue
        for ax,reference in zip(axes,['R0','R2']):
            id_column='representation_id' if table=='method_stability' else 'experiment_id'
            if id_column in data and metric in data:
                part=data.loc[data[id_column].astype(str).str.startswith(reference)].copy()
                if 'n_evaluable' in part:
                    part.loc[pd.to_numeric(part.n_evaluable,errors='coerce')<minimum_cell,metric]=np.nan
                if 'n_hidden' in part:
                    # Aggregate before suppression, otherwise single held-out
                    # variable cells could leak into a public figure source.
                    part=part.reindex(columns=list(dict.fromkeys([*part.columns,'rank','clinical_domain'])))
                    part['_weighted']=part[metric]*part.n_hidden
                    part=part.loc[part[metric].notna()&part.n_hidden.gt(0)]
                    part=part.groupby(['experiment_id','rank','clinical_domain'],dropna=False).agg(
                        n_hidden=('n_hidden','sum'),weighted=('_weighted','sum')).reset_index()
                    part[metric]=part.weighted/part.n_hidden
                    part.loc[part.n_hidden<minimum_cell,metric]=np.nan
                if table=='method_coverage':
                    part=part.drop_duplicates('experiment_id')
                    part.loc[(part.n_covered<minimum_cell)|(part.n_uncovered.between(1,minimum_cell-1)),metric]=np.nan
                part=part.dropna(subset=[metric])
                if len(part):
                    labels=part[id_column].astype(str)
                    if 'method' in part: labels=labels+'/'+part.method.astype(str)
                    ax.bar(np.arange(len(part)),part[metric]); ax.set_xticks(np.arange(len(part)),labels,rotation=75,ha='right')
                    columns=[c for c in [id_column,'method','rank','clinical_domain',metric,'n_patients','n_total','n_pairs','n_valid_distance_pairs','n_requested','n_success','n_evaluable','n_hidden'] if c in part]
                    sources.extend(dict(reference_id=reference,**r) for r in part[columns].to_dict('records'))
                else: ax.text(.5,.5,'NOT_ESTIMABLE / suppressed small cells',ha='center',transform=ax.transAxes)
            else: ax.text(.5,.5,'NOT_ESTIMABLE',ha='center',transform=ax.transAxes)
            ax.set_title(reference); ax.set_ylabel(metric)
        finish(fig,name,sources or [dict(status='NOT_ESTIMABLE',reason='NO_PUBLISHABLE_ESTIMATE')],denominator)
    return artifacts


def focal_fix_figures(root,tables,minimum_cell):
    """Only pooled supported estimates enter figure CSVs; no patient/edge output."""
    from src.studies.graph._pipeline import save_table
    artifacts=[]; folder=root
    specifications=[('imputation_diagnostics','imputation_by_type'),
        ('sparse_graph_connectivity','sparse_graph_support_summary'),('focal_comparison','method_registry')]
    for name,table in specifications:
        frame=pd.DataFrame(tables[table]); source=[]
        if name=='imputation_diagnostics' and 'validation_stage' in frame:
            frame=frame.loc[frame.validation_stage.eq('evaluation')]
        if name=='imputation_diagnostics' and 'variable_type' in frame:
            # Weight numeric errors by evaluated cells, never replace missing errors by 0.
            for (identifier,kind),part in frame.groupby(['experiment_id','variable_type']):
                metric='accuracy' if kind in {'nominal','binary'} else 'normalized_mae'
                valid=part.loc[part.status.eq('COMPLETE')&part[metric].notna()&part.n_hidden.gt(0)]
                count=int(valid.n_hidden.sum())
                if count<minimum_cell: continue
                source.append(dict(experiment_id=identifier,variable_type=kind,metric=metric,n_support=count,
                    value=float(np.average(valid[metric],weights=valid.n_hidden)),
                    baseline=float(np.average(valid['baseline_accuracy' if metric=='accuracy' else 'baseline_mae'],weights=valid.n_hidden)),
                    status='COMPLETE'))
        elif name=='sparse_graph_connectivity':
            for row in frame.to_dict('records'):
                n=row.get('n_patients',0); connected=row.get('n_connected',0)
                # Suppress the entire record when the complementary isolated group is small.
                if n<minimum_cell or connected<minimum_cell or 0<n-connected<minimum_cell: continue
                source.append({key:row.get(key,np.nan) for key in ['experiment_id','k','n_patients','n_connected','n_edges','n_estimable_pairs',
                    'n_pairs','n_components','n_eligibility_components','degree_mean','status']})
                source[-1].update(n_support=n,value=connected/n,metric='connected_fraction')
        elif name=='focal_comparison':
            for row in frame.loc[~frame.experiment_id.str.contains('/')].to_dict('records') if 'experiment_id' in frame else []:
                n=row.get('n_patients',0); covered=row.get('n_covered',np.nan)
                if n<minimum_cell or not np.isfinite(covered) or covered<minimum_cell or 0<n-covered<minimum_cell: continue
                source.append(dict(experiment_id=row['experiment_id'],status=row['status'],n_support=n,n_patients=n,n_covered=covered,
                    metric='covered_fraction_mapper_or_graph_supported',value=covered/n))
        fig,ax=plt.subplots(figsize=(11,5.5)); fig.subplots_adjust(bottom=.32)
        if source:
            labels=[r['experiment_id']+('/'+r['variable_type'] if 'variable_type' in r else '') for r in source]
            # Different type metrics get distinct labels rather than an unlabeled pooled score.
            ax.bar(np.arange(len(source)),[r['value'] for r in source],color='#307f9a')
            ax.set_xticks(np.arange(len(source)),labels,rotation=45,ha='right')
            if name=='imputation_diagnostics':
                ax.scatter(np.arange(len(source)),[r['baseline'] for r in source],label='Training median/mode baseline',color='#a54836')
                ax.legend()
        else: ax.text(.5,.5,'NOT_ESTIMABLE / small cells suppressed',transform=ax.transAxes,ha='center')
        ax.set_title(name.replace('_',' ')+'; exploratory sensitivity')
        ax.set_ylabel('Per-type error / accuracy' if name=='imputation_diagnostics' else 'Fraction of reference patients')
        fig.text(.5,.015,f'Support ≥ {minimum_cell}; disjoint train/test for imputation. DG is not Mapper. No clinical validation.',ha='center',fontsize=8)
        stem='02_graph_missingness_'+name
        save_table(folder/(stem+'_source.csv'),source or [dict(status='NOT_ESTIMABLE',reason='NO_PUBLISHABLE_ESTIMATE')])
        save_figure(fig,folder,stem)
        artifacts.extend([stem+'_source.csv', stem+'.png', stem+'.pdf'])
    return artifacts


def factorial_figures(folder, tables, spaces, minimum, context):
    """Write figure data with minimum support and inventory unavailable outputs."""
    import networkx as nx
    from src.studies.graph._pipeline import save_table

    artifacts, inventory = [], []
    prefix = '02_graph_missingness_factorial_'

    def unavailable(name):
        inventory.append(dict(artifact=prefix+name+'.png', status='NOT_ESTIMABLE',
                              reason='NO_ESTIMATES_WITH_PUBLICATION_SUPPORT'))

    def finish(name, fig, source):
        stem = prefix+name
        save_table(folder/(stem+'.csv'), source.assign(**context))
        save_figure(fig, folder, stem)
        artifacts.extend(stem+'.'+ext for ext in ('csv','png','pdf'))
        inventory.extend(dict(artifact=stem+'.'+ext, status='COMPLETE', reason='', source=stem+'.csv')
                         for ext in ('png','pdf'))

    def frame(name, support, metric):
        data = pd.DataFrame(tables[name])
        if data.empty or not {support,metric}<=set(data):
            return pd.DataFrame()
        return data.loc[data[support].ge(minimum) & data[metric].notna()].copy()

    reason = suppress_factorial_aggregates('reason_classification_summary',
        pd.DataFrame(tables['reason_classification_summary']), minimum)
    if 'n_cells' in reason:
        reason = reason.loc[reason.n_cells.ge(minimum)]
    if len(reason):
        # Count heatmap uses only individually reportable cells and never exposes a residual.
        reason['row'] = reason.reference_id+' · '+reason.source_column+' · '+reason.context
        heat = reason.pivot_table(index='row',columns='reason_class',values='n_cells',aggfunc='max')
        height = max(3., min(23., .22*len(heat)))
        fig, ax = plt.subplots(figsize=(11,height))
        img = ax.imshow(np.ma.masked_invalid(heat.to_numpy()), aspect='auto', cmap='Blues')
        ax.set_xticks(range(len(heat.columns)),heat.columns,rotation=35,ha='right')
        stride = max(1,len(heat)//65)
        ax.set_yticks(range(0,len(heat),stride),heat.index[::stride],fontsize=6)
        ax.set_title('Baseline observation reasons by source and context')
        fig.colorbar(img,ax=ax,label='Largest reportable count within context')
        finish('observation_reasons',fig,heat.reset_index())
    else:
        unavailable('observation_reasons')

    benchmark = frame('candidate_benchmark','n_predictions','normalized_mae')
    if 'stage' in benchmark:
        benchmark = benchmark.loc[benchmark.stage.eq('outer_evaluation')]
    if len(benchmark):
        source = benchmark.groupby(['candidate','mechanism']).normalized_mae.mean().unstack()
        fig,ax = plt.subplots(figsize=(10,4.5))
        source.plot.bar(ax=ax,rot=20)
        ax.set_ylabel('Mean source-level normalized MAE')
        ax.set_xlabel('')
        ax.legend(title='Artificial masking',fontsize=7)
        finish('reconstruction_error',fig,source.reset_index())
        data = benchmark[['reference_id','candidate','source_column','mechanism','n_predictions','observed_mean','predicted_mean']].dropna()
        fig,ax=plt.subplots(figsize=(6,5))
        limits = [data[['observed_mean','predicted_mean']].min().min(),data[['observed_mean','predicted_mean']].max().max()]
        ax.plot(limits,limits,color='0.5',lw=1)
        for candidate, part in data.groupby('candidate'):
            ax.scatter(part.observed_mean,part.predicted_mean,label=candidate,s=12,alpha=.6)
        ax.set(xlabel='Mean hidden observation (source units)',ylabel='Mean prediction (source units)')
        ax.legend(fontsize=6)
        finish('distribution_checks',fig,data)
    else:
        unavailable('reconstruction_error')
        unavailable('distribution_checks')

    for reference in ('R0','R2'):
        comparisons = frame('factorial_comparisons','n_common','ari_primary')
        if len(comparisons):
            comparisons = comparisons.loc[comparisons.reference_id.eq(reference) & comparisons.contrast.eq('factorial')]
        if len(comparisons):
            ids = [reference, reference+'-I-v3',reference+'-M-v3',reference+'-IM-v3']
            matrix = np.full((4,4),np.nan)
            labels = {}
            for row in comparisons.itertuples():
                i,j=ids.index(row.left),ids.index(row.right)
                matrix[i,j]=matrix[j,i]=row.ari_primary
                labels[i,j]=labels[j,i]=f'{row.ari_primary:.2f}\nJ {row.jaccard_full_mean:.2f}\nn={int(row.n_common)}'
            fig,ax=plt.subplots(figsize=(5.5,4.5))
            img=ax.imshow(np.ma.masked_invalid(matrix), cmap='coolwarm',vmin=-1,vmax=1)
            for (i,j),label in labels.items():
                ax.text(j,i,label,ha='center',va='center',fontsize=8)
            ax.set_xticks(range(4),list('ABCD'))
            ax.set_yticks(range(4),list('ABCD'))
            ax.set_title(reference+' factorial concordance')
            fig.colorbar(img,ax=ax,label='Adjusted Rand index')
            finish(reference+'_comparison_matrix',fig,comparisons[['left','right','n_common','ari_primary','jaccard_full_mean']])
        else:
            unavailable(reference+'_comparison_matrix')

        selected = [(k,v) for k,v in spaces.items() if k.startswith(reference)]
        topology = []
        fig, axes = plt.subplots(1,4,figsize=(13,3.2),squeeze=False)
        for ax, (name, result) in zip(axes[0], selected):
            mapped = result['mapped']
            nerve = mapped['nerve'].copy()
            eligible = [node for node in nerve if len(mapped['nodes'].get(node, ()))>=minimum]
            nerve = nerve.subgraph(eligible)
            ax.set_title(name)
            ax.axis('off')
            if not len(nerve):
                continue
            layout = nx.spring_layout(nerve,seed=17)
            nx.draw_networkx(nerve,layout,ax=ax,with_labels=False,node_size=45,
                             node_color='#366888',edge_color='#9ea8aa')
            for node in nerve:
                topology.append(dict(experiment_id=name, element='node', node_id=node,
                                     n_node_members=len(mapped['nodes'][node])))
            topology.extend(dict(experiment_id=name,element='edge',node_id=a,adjacent_node_id=b)
                            for a,b in nerve.edges())
        for ax in axes[0][len(selected):]:
            ax.axis('off')
        if topology:
            fig.suptitle('Mapper topology · independent layouts · node support ≥ '+str(minimum))
            finish(reference+'_mapper',fig,pd.DataFrame(topology))
        else:
            plt.close(fig)
            unavailable(reference+'_mapper')

    registry = frame('factorial_registry','n_patients','n_covered')
    stable = frame('factorial_stability','n_evaluable','stability')
    if len(registry):
        data = registry[['experiment_id','n_patients','n_covered','n_uncovered']].copy()
        data.loc[data.n_covered.lt(minimum) | data.n_uncovered.between(1,minimum-1),['n_covered','n_uncovered']] = np.nan
        data['coverage'] = data.n_covered/data.n_patients
        if len(stable):
            data = data.merge(stable.groupby('experiment_id').stability.mean().rename('mean_stability'),on='experiment_id',how='left')
        if data.coverage.notna().any():
            fig,ax=plt.subplots(figsize=(9,4))
            data.set_index('experiment_id').filter(items=['coverage','mean_stability']).plot.bar(ax=ax,rot=25)
            ax.set(ylim=(0,1),xlabel='',ylabel='Fraction of evaluable patients or refits')
            finish('coverage_stability',fig,data)
        else:
            unavailable('coverage_stability')
    else:
        unavailable('coverage_stability')

    for name, table, support, measure, x in [
        ('uncertainty','imputation_uncertainty','n_pairs_evaluable','mean_union_coassignment','experiment_id'),
        ('mnar_delta','mnar_delta_sensitivity','n_common','ari_primary','delta'),
        ('mask_weight','factorial_weight_sensitivity','n_common','ari_primary','mask_weight'),
        ('confounding_controls','confounding_controls','n_common','ari_primary','control'),
    ]:
        data = frame(table,support,measure)
        if data.empty or x not in data:
            unavailable(name)
            continue
        columns = [x,support,measure] + [c for c in ('reference_id','condition','reason_class','comparison_cell') if c in data and c!=x]
        data = data.loc[data[x].notna(),columns]
        if data.empty:
            unavailable(name)
            continue
        fig,ax = plt.subplots(figsize=(8,4))
        if x in ('delta','mask_weight'):
            for key,part in data.groupby(['reference_id','condition'],dropna=False):
                part=part.groupby(x,as_index=False)[measure].mean().sort_values(x)
                ax.plot(part[x],part[measure],marker='o',label=' · '.join(key))
            ax.legend(fontsize=7)
        else:
            data.groupby(x)[measure].mean().plot.bar(ax=ax,rot=20)
        ax.set_ylabel(measure.replace('_',' ').capitalize())
        ax.set_xlabel(x.replace('_',' ').capitalize())
        finish(name,fig,data)
    return artifacts, inventory


def suppress_factorial_aggregates(table, frame, minimum):
    """Suppress small clinical cells while preserving status and method provenance."""
    if table.endswith('_internal'):
        return frame
    frame = frame.copy()
    rules = {
        'candidate_benchmark': ('n_predictions', (
            'n_predictions','n_paired','n_patient_predictions','mae','rmse','normalized_mae','accuracy',
            'balanced_accuracy','brier','log_loss','ordinal_mae','class_support','confusion_counts',
            'paired_loss','paired_median_mode_loss','observed_mean','observed_sd','observed_median',
            'predicted_mean','predicted_sd','predicted_median','predictions_outside_training_range')),
        'target_support_audit': ('n_observed_unique', (
            'n_observed','n_observed_unique','n_missing','training_variance','target_scale','n_levels','category_counts')),
        'factorial_coverage': ('count', ('count',)),
        'reason_classification_summary': ('n_cells', (
            'n_cells','n_eligible','n_valid','n_source_patients','fraction_of_source')),
    }
    if table in rules:
        support, columns = rules[table]
        if support in frame:
            suppressed = frame[support].between(1,minimum-1)
            if table=='reason_classification_summary':
                groups = [c for c in ('reference_id','source_column','context','context_level') if c in frame]
                suppressed = suppressed.groupby([frame[c] for c in groups], dropna=False).transform('any')
            if suppressed.any():
                frame.loc[suppressed, frame.columns.intersection(columns)] = np.nan
                frame.loc[suppressed, 'publication_suppression'] = 'BELOW_MINIMUM_CELL'
    # Detailed categorical cells remain available in the restricted audit tables.
    for column in ('class_support','confusion_counts','category_counts'):
        if column in frame:
            frame[column] = np.nan
    return frame
