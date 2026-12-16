"""Observed scores by canonical clinical episode, not original measurement time.

This descriptive view never grants the strict measurement-date approval.
Use only the exact frozen patient/index mapping and existing episode scores.
"""
import numpy as np
import pandas as pd
from .s03_baseline_window import calendar_day,baseline_window_end
from .s03_profiles import ENDPOINT_RANGES,numeric

ENDPOINTS = ('essdai__total','esspri__total')
BASIS = 'CLINICAL_EPISODE_ANCHOR_DESCRIPTIVE'
FIELDS = ['patient_id','clinical_episode_id','endpoint','day_from_index','value','window']
WINDOWS = ('EPISODE_POST_INDEX','EPISODE_POST_CHARACTERIZATION_WINDOW')


def endpoint_names(validation):
    return list(dict.fromkeys([*validation.get('longitudinal_endpoints',[]),*ENDPOINTS]))


def endpoint_source(master,validation):
    """Only approved contract keys and requested endpoints; no discovery columns."""
    names=endpoint_names(validation)
    keys=['patient_id','clinical_episode_id','clinical_anchor_date','clinical_visit',
          'clinical_baseline_date','is_clinical_baseline',validation.get('date_column')]
    for endpoint in names:
        policy=validation.get('temporal_resolution',{}).get('endpoint_policies',{}).get(endpoint,{})
        keys.extend([endpoint,policy.get('date_field'),*policy.get('episode_key_fields',[]),
                     *policy.get('provenance_fields',[])])
    return master.loc[:,[k for k in dict.fromkeys(keys) if k in master]].copy()


def episode_observations(master,baseline,validation):
    """Return one observed canonical score per eligible patient/episode.

    Distinct clinical episodes on the same anchor day are excluded from
    ordered follow-up; no arbitrary averaging or sorting ties. Frozen
    baseline uses the selected episode, not the original baseline flag.
    """
    keys=['patient_id','clinical_episode_id']
    required=set(keys+['clinical_anchor_date','clinical_visit'])
    names=endpoint_names(validation)
    rows=[]; audits=[]
    if not required<=set(master) or not required-{'clinical_visit'}<=set(baseline):
        return pd.DataFrame(columns=FIELDS),pd.DataFrame([
            dict(endpoint=e,episode_status='NOT_ESTIMABLE',episode_reason='CANONICAL_EPISODE_FIELDS_UNAVAILABLE')
            for e in names])
    selected=baseline[keys+['clinical_anchor_date']].copy()
    selected[keys]=selected[keys].astype('string')
    if selected[keys].isna().any().any() or selected.patient_id.duplicated().any():
        raise ValueError('INVALID_FROZEN_EPISODE_FOLLOWUP_INDEX')
    selected=selected.rename(columns={'clinical_episode_id':'selected_episode','clinical_anchor_date':'index'})
    from src.studies.graph._baseline_preparation import _flag
    # Do not assign uncertain clinical-visit flags to follow-up.
    clinical=_flag(master.clinical_visit.fillna(False),'clinical_visit')
    data=master.loc[clinical].copy()
    data[keys]=data[keys].astype('string')
    data=data.merge(selected,on='patient_id',validate='many_to_one')
    if data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError('INVALID_CANONICAL_EPISODE_FOLLOWUP_KEYS')
    data['day']=data.clinical_anchor_date.map(calendar_day)
    data['index']=data['index'].map(calendar_day)
    is_baseline=data.clinical_episode_id.eq(data.selected_episode)
    if (int(is_baseline.sum())!=len(selected) or data.loc[is_baseline,'day'].isna().any()
            or data.loc[is_baseline,'index'].isna().any()
            or not data.loc[is_baseline,'day'].eq(data.loc[is_baseline,'index']).all()):
        raise ValueError('FROZEN_EPISODE_FOLLOWUP_INDEX_MISMATCH')
    data['day_from_index']=(pd.to_datetime(data.day)-pd.to_datetime(data['index'])).dt.days
    data['window_end']=data['index'].map(baseline_window_end)
    post=data.day_from_index.gt(0)
    ambiguous=post & data.duplicated(['patient_id','day'],keep=False)
    for endpoint in names:
        audit=dict(endpoint=endpoint,episode_time_basis=BASIS,
                   episode_status='NOT_ESTIMABLE',episode_reason='ENDPOINT_UNAVAILABLE',
                   n_episode_index_patients=len(selected))
        if endpoint not in data:
            audits.append(audit);continue
        values=numeric(data[endpoint])
        values=values.where(np.isfinite(values))
        if endpoint in ENDPOINT_RANGES:
            values=values.where(values.between(0,ENDPOINT_RANGES[endpoint]))
        valid=values.notna()
        keep=valid & (is_baseline | (post & ~ambiguous))
        part=data.loc[keep,keys+['day_from_index','day','window_end']].copy()
        part['endpoint']=endpoint
        part['value']=values.loc[keep].to_numpy()
        part['window']=np.where(part.day_from_index.eq(0),'EPISODE_BASELINE',
                         np.where(part.day.gt(part.window_end),'EPISODE_AFTER_6M','EPISODE_DAY1_TO_6M'))
        rows.append(part[FIELDS])
        follow=part.loc[part.day_from_index.gt(0)]
        counts=follow.groupby('patient_id').size()
        audit.update(episode_status='DESCRIPTIVE' if len(follow) else 'NOT_ESTIMABLE',
            episode_reason='ANCHOR_DATE_NOT_MEASUREMENT_DATE' if len(follow) else 'NO_OBSERVED_POST_INDEX_EPISODES',
            n_episode_baseline_observed=int((valid&is_baseline).sum()),
            n_episode_followup_patients=len(counts),n_episode_followup_visits=len(follow),
            n_episode_patients_2plus=int(counts.ge(2).sum()),
            n_episode_same_day_excluded=int((valid&ambiguous).sum()),
            n_episode_invalid_date_excluded=int((valid&data.day.isna()).sum()))
        audits.append(audit)
    result=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=FIELDS)
    return result.sort_values(['patient_id','endpoint','day_from_index']).reset_index(drop=True),pd.DataFrame(audits)


def episode_profiles(groups,observations,validation,episode_audit=None):
    """Separate estimand, never label anchor-date visits as verified measurements."""
    minimum=int(validation.get('minimum_group_patients',8))
    repeats=int(validation.get('minimum_visits_per_patient',2))
    rows=[]
    panels={e:p for e,p in observations.groupby('endpoint')}
    cache={}
    unavailable=set()
    if episode_audit is not None:
        unavailable=set(episode_audit.loc[episode_audit.episode_reason.isin([
            'CANONICAL_EPISODE_FIELDS_UNAVAILABLE','ENDPOINT_UNAVAILABLE']),'endpoint'])
    for sid,obj,label,members in groups:
        ids=frozenset(members)
        for endpoint in endpoint_names(validation):
            for window in WINDOWS:
                key=(ids,endpoint,window)
                if key not in cache:
                    row=dict(n_group=len(ids),n_observed_patients=0,n_verified_visits=None,
                         n_episode_visits=0,n_patients_2plus=0,n_baseline_observed=0,
                         status='NOT_ESTIMABLE',reason='NO_OBSERVED_POST_INDEX_EPISODES',
                         median_first=None,median_last=None,median_change_first_to_last=None,
                         median_last_followup_years=None,time_basis=BASIS)
                    part=panels.get(endpoint)
                    if endpoint in unavailable:
                        row.update(n_observed_patients=None,n_episode_visits=None,n_patients_2plus=None,
                                   n_baseline_observed=None,reason='ENDPOINT_OR_EPISODE_FIELDS_UNAVAILABLE')
                    elif part is not None:
                        part=part.loc[part.patient_id.isin(ids)]
                        row['n_baseline_observed']=int(part.day_from_index.eq(0).sum())
                        follow=part.loc[part.day_from_index.gt(0)]
                        if window==WINDOWS[1]:
                            follow=follow.loc[follow.window.eq('EPISODE_AFTER_6M')]
                        counts=follow.groupby('patient_id').size()
                        repeated=counts.index[counts.ge(repeats)]
                        row.update(n_observed_patients=len(counts),n_episode_visits=len(follow),
                                   n_patients_2plus=int(counts.ge(2).sum()))
                        if len(counts)>=minimum:
                            first=follow.drop_duplicates('patient_id',keep='first').set_index('patient_id')
                            last=follow.drop_duplicates('patient_id',keep='last').set_index('patient_id')
                            row.update(status='DESCRIPTIVE',reason='ANCHOR_DATE_NOT_MEASUREMENT_DATE',
                                median_first=float(first.value.median()),median_last=float(last.value.median()),
                                median_last_followup_years=float(last.day_from_index.median()/365.25))
                            if len(repeated)>=minimum:
                                row['median_change_first_to_last']=float((last.value-first.value).loc[repeated].median())
                        elif len(counts):
                            row['reason']='INSUFFICIENT_OBSERVED_PATIENTS'
                    else:
                        row['reason']='NO_ELIGIBLE_OBSERVED_EPISODES'
                    cache[key]=row
                rows.append(dict(scenario_id=sid,object_id=obj,group=label,endpoint=endpoint,window=window,**cache[key]))
    return pd.DataFrame(rows)
