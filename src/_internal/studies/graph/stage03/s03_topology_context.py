"""Prespecified scenario families and descriptive topology context.

No selection based on clinical values, effect sizes or reference approval.
The Graph02 identifiers and memberships remain unchanged.
"""
from collections import defaultdict
import json
import pandas as pd

MODES = ('repeated_subsampling','classic_bootstrap')
REPRESENTATIONS = ('R0','R1','R2','R3','R4')


def parameters(row):
    value = row.get('parameters')
    return json.loads(value) if isinstance(value,str) and value.strip() else {}


def scenario_inventory(comparison):
    """Detailed profiles are bounded by a fixed draw/weight policy.

    All scenarios still enter the inventory and patient recurrence within
    comparable design families; no robustness or clinical effect is a filter.
    """
    rows = []
    for item in comparison.to_dict('records'):
        row = dict(item)
        role = row['analysis_role']
        p = parameters(row)
        draw = int(row.get('draw',0))
        mask = p.get('mask')
        weight = p.get('weight')
        family = ('clinical_values' if role=='values' else
                  'historical' if role=='historical' else
                  'clinical_values_pcoa' if role=='fusion' and weight==0 else
                  'clinical_observation_fusion' if role=='fusion' else
                  'availability_only' if role.startswith('mask_only') else
                  'observation_control' if role.startswith('observation_') else
                  'other_sensitivity')
        primary = role=='values' and row['imputation']=='I0' and draw==0
        detailed = draw==0 and (
            role in {'values','historical'} or
            (role=='fusion' and row['imputation'] in {'I0','I1'} and
             mask in {'B1','B2','B3'} and weight in {0.,.5}) or
            (role=='mask_only' and mask in {'B1','B2','B3'}) or
            (role=='observation_control' and str(row['scenario_id']).split('/')[0] in
             {'N2a','N2b','N2c','N2d'}))
        # Keep recurrence separate by method, panel, mask, weight, draw and
        # design settings, but allow aggregation across representation only
        # in genuinely comparable reconstruction families.
        key = [family,row['panel'],row['imputation'],draw,mask,weight]
        if family not in {'clinical_values','clinical_values_pcoa',
                          'clinical_observation_fusion','availability_only'}:
            key.append(row['representation'])
        # Diagnostics, feature identities and measured values must not split
        # a recurrence family. Only explicit design settings enter this key.
        other = {k:p[k] for k in ('parameter','ablation','design','control','threshold')
                 if k in p}
        key.append(other)
        row.update(experiment_family=family,mask=mask,weight=weight,
                   recurrence_family=json.dumps(key,sort_keys=True,separators=(',',':')),
                   detailed_profile=bool(detailed),primary_technical=bool(primary),
                   profile_reason=('PRESPECIFIED_DRAW0_SCENARIO' if detailed else
                                   'INVENTORY_ONLY_OUTSIDE_DETAILED_POLICY'))
        rows.append(row)
    return pd.DataFrame(rows)


def object_status(rows, edge=False):
    """Classify from both frozen method statuses, not a missing flag."""
    output = {}
    key = 'edge_id' if edge else 'node_id'
    for (sid,object_id), part in rows.groupby(['scenario_id',key],sort=False):
        by_mode = part.set_index('method')
        if set(by_mode.index)!=set(MODES) or by_mode.index.has_duplicates:
            raise ValueError('INCOMPLETE_TOPOLOGY_STABILITY')
        statuses = [by_mode.at[m,'status'] for m in MODES]
        if edge and 'robust' in part:
            robust = part.robust.eq(True).all()
        else:
            robust = all(s=='stable' for s in statuses)
        state = ('ROBUST' if robust else 'UNSTABLE' if 'unstable' in statuses
                 else 'INCONCLUSIVE')
        if edge and all(s=='stable' for s in statuses) and not robust:
            state = 'INCONCLUSIVE'  # endpoints did not meet the robust gate
        result = dict(scenario_id=sid,object_id=object_id,stability_class=state,
                      robust=bool(robust))
        for mode in MODES:
            for field in ('status','status_reason','n_requested','n_valid','n_evaluable',
                          'n_recovered','recovery','jaccard_mean','ci_low','ci_high',
                          'n_support_evaluable','support_jaccard_mean','retention_mean'):
                if field in by_mode:
                    result[mode+'_'+field] = by_mode.at[mode,field]
        for field in ('n_patients','size_stratum','degree','component','n_a','n_b',
                      'n_shared','jaccard','fraction_a','fraction_b','single_patient_support',
                      'support_evaluable_both','node_a','node_b'):
            if field in part:
                result[field] = part[field].iloc[0]
        if edge:
            result['edge_evidence'] = ('ROBUST_SUPPORT_EVALUABLE' if robust and
                result.get('support_evaluable_both') is True else
                'ROBUST_SUPPORT_LIMITED' if robust else state)
            # numpy.bool_ is a valid frozen flag as well.
            if robust and result.get('support_evaluable_both') == True:
                result['edge_evidence'] = 'ROBUST_SUPPORT_EVALUABLE'
        output[sid,object_id] = result
    return output


def comparison_plan(inventory):
    """Explicit paired comparisons. Missing counterparts remain auditable."""
    rows = inventory.loc[inventory.detailed_profile].to_dict('records')
    values = {(r['representation'],r['panel'],r['imputation']):r['scenario_id']
              for r in rows if r['analysis_role']=='values'}
    masks = {(r['representation'],r['mask']):r['scenario_id']
             for r in rows if r['analysis_role']=='mask_only'}
    zeros = {(r['representation'],r['imputation']):r['scenario_id']
             for r in rows if r['analysis_role']=='fusion' and r['weight']==0}
    history = {r['representation']:r['scenario_id'] for r in rows
               if r['analysis_role']=='historical'}
    planned = []
    def add(row,target,kind):
        if target==row['scenario_id']:
            return
        planned.append(dict(scenario_id=row['scenario_id'],reference_scenario=target,
                            comparison_type=kind,status='PLANNED' if target else 'NOT_ESTIMABLE',
                            reason='' if target else 'PRESPECIFIED_COUNTERPART_UNAVAILABLE'))
    for r in rows:
        rep,panel,imp,role = (r[k] for k in ('representation','panel','imputation','analysis_role'))
        if role=='values':
            if panel=='NATIVE':
                add(r,values.get((rep,'COMMON',imp)),'NATIVE_VS_COMMON')
            if imp!='I0':
                add(r,values.get((rep,panel,'I0')),'IMPUTER_VS_I0')
            if imp=='I0' and rep!='R0':
                add(r,values.get(('R0',panel,'I0')),'REPRESENTATION_VS_R0')
            if imp=='I0' and panel=='NATIVE':
                add(r,history.get(rep),'RECONSTRUCTION_VS_HISTORICAL')
        elif role=='fusion':
            if r['weight']==0:
                add(r,values.get((rep,'NATIVE',imp)),'PCOA_VS_NATIVE_GEOMETRY')
            else:
                add(r,zeros.get((rep,imp)),'FUSION_VS_VALUES_PCOA')
                add(r,values.get((rep,'NATIVE',imp)),'FUSION_VS_NATIVE_VALUES')
                add(r,masks.get((rep,r['mask'])),'FUSION_VS_MASK')
        elif role=='mask_only':
            add(r,values.get((rep,'NATIVE','I0')),'MASK_VS_NATIVE_VALUES')
        elif r['experiment_family']=='observation_control':
            add(r,values.get(('R0','NATIVE','I0')),'CONTROL_VS_R0_VALUES')
    return pd.DataFrame(planned,columns=['scenario_id','reference_scenario','comparison_type','status','reason'])


def clinical_roles(row, inventory, sources, paths, validation):
    """Source roles are scenario-specific; observation is not a clinical value.

    Never inherit a representation-level independence approval for another
    scenario or a fusion. N3 remains a candidate only.
    """
    declared = set(json.loads(row['source_columns']))
    family = row['experiment_family']
    values = declared if family in {'clinical_values','historical','other_sensitivity'} else set()
    observation = declared if family in {'availability_only','clinical_observation_fusion'} else set()
    if family in {'clinical_values_pcoa','clinical_observation_fusion'}:
        native = inventory.loc[(inventory.analysis_role=='values') &
            (inventory.representation==row['representation']) &
            (inventory.imputation==row['imputation']) &
            (inventory.panel=='NATIVE') & (inventory.draw==row['draw'])]
        if len(native)!=1:
            # The fusion capture records its raw mask panel, not necessarily
            # its completed value panel. Never treat that panel as exact N1.
            raise ValueError('FUSION_NATIVE_VALUE_PANEL_UNRESOLVED')
        values = set(json.loads(native.iloc[0].source_columns))
    anchors = {a['source_column'] for a in validation.get('anchors',[])}
    output = {}
    for source in sources:
        linked = paths.get(source,{source})
        direct = source in values
        related = bool(set(linked)&values)
        obs = bool(set(linked)&observation)
        if direct:
            tier='N1_DEFINING'
        elif related or source==validation.get('pop_column'):
            tier='N2_RELATED'
        elif obs:
            tier='OBSERVATION_LINKED'
        elif family in {'availability_only','observation_control','other_sensitivity'}:
            tier='PENDING_REVIEW'
        elif source in anchors:
            tier='N3_CANDIDATE'
        else:
            tier='PENDING_REVIEW'
        output[source] = dict(tier=tier,role={'N1_DEFINING':'N1','N2_RELATED':'N2'}.get(tier,tier),
            value_defining=direct,observation_linked=obs,
            observation_scope_known=family!='observation_control',
            inferential_eligible=False,reason='DESCRIPTIVE_ONLY_NO_INDEPENDENCE_APPROVAL')
    return output


def recurrence(patients, inventory):
    """Keep scenarios distinct, and count each patient once per scenario."""
    out = patients.merge(inventory[['scenario_id','recurrence_family','experiment_family',
        'detailed_profile']],on='scenario_id',validate='many_to_one',how='left')
    out['processed'] = out.category.isin(['connected','isolated_only','uncovered'])
    out['uncovered'] = out.category.eq('uncovered')
    out['supports_edge'] = out.n_edges.gt(0)
    out['multiple_membership'] = out.n_nodes.gt(1)
    keys=['recurrence_family','patient_id','clinical_episode_id']
    for field in ('processed','uncovered','supports_edge','multiple_membership','member_stable','member_unstable'):
        counted = out[field].eq(True) & out.processed
        out['scenarios_'+field] = counted.groupby([out[k] for k in keys],dropna=False).transform('sum')
    out['intermittent_uncovered'] = out.scenarios_uncovered.gt(0) & out.scenarios_uncovered.lt(out.scenarios_processed)
    out['persistent_uncovered'] = out.scenarios_processed.gt(0) & out.scenarios_processed.eq(out.scenarios_uncovered)
    return out


def patient_groups(patients):
    by_category = defaultdict(dict)
    for (sid,category),part in patients.groupby(['scenario_id','category']):
        by_category[sid][category] = set(part.patient_id)
    for flag in ('member_stable','member_unstable','member_isolated','supports_edge','multiple_membership'):
        for sid,part in patients.loc[patients[flag].eq(True)].groupby('scenario_id'):
            by_category[sid][flag] = set(part.patient_id)
    for sid,part in patients.groupby('scenario_id'):
        # Mixed membership is real, not an exclusive stable/unstable split.
        stable,unstable = part.member_stable.eq(True),part.member_unstable.eq(True)
        covered = part.category.isin(['connected','isolated_only'])
        for name,keep in [('robust_only',stable&~unstable),('unstable_only',unstable&~stable),
                          ('mixed_stability',stable&unstable),
                          ('covered_no_classified_membership',covered&~stable&~unstable)]:
            by_category[sid][name] = set(part.loc[keep,'patient_id'])
    return by_category
