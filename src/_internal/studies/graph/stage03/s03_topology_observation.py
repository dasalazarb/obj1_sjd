"""Frozen observation evidence and verified follow-up; no imputation."""
from functools import lru_cache
import numpy as np
import pandas as pd

from .s03_longitudinal import after_characterization_window

OBS_FIELDS = ['n_cells','n_eligible_cells','n_observed_cells','n_missing_eligible_cells',
              'n_not_applicable','n_unknown_applicability','n_design_or_visit_excluded',
              'n_opportunity_yes','n_opportunity_no','n_opportunity_unknown']


def observation_engine(frames):
    """Common fixed source panel across scenarios, separate from clinical views."""
    mask = frames.get('observation_mask')
    if mask is None:
        return lambda group: []
    registry = frames['clinical_registry'].drop_duplicates('source_column').set_index('source_column')
    domain = mask.feature.map(registry.clinical_domain if 'clinical_domain' in registry
                              else pd.Series(dtype=str)).fillna('UNMAPPED')
    eligible = mask.applicability.ne('NOT_APPLICABLE') & ~mask.missing_reason.isin(['PROTOCOL_DESIGN','VISIT_TYPE'])
    observed = mask.observed.eq(True)
    cells = pd.DataFrame(dict(patient_id=mask.patient_id,domain=domain,
        n_cells=1,n_eligible_cells=eligible.astype(int),
        n_observed_cells=(eligible&observed).astype(int),
        n_missing_eligible_cells=(eligible&~observed).astype(int),
        n_not_applicable=mask.applicability.eq('NOT_APPLICABLE').astype(int),
        n_unknown_applicability=mask.applicability.eq('UNKNOWN').astype(int),
        n_design_or_visit_excluded=mask.missing_reason.isin(['PROTOCOL_DESIGN','VISIT_TYPE']).astype(int),
        n_opportunity_yes=mask.collection_opportunity.eq(True).fillna(False).astype(int),
        n_opportunity_no=mask.collection_opportunity.eq(False).fillna(False).astype(int),
        n_opportunity_unknown=mask.collection_opportunity.isna().astype(int)))
    per_patient=cells.groupby(['patient_id','domain'])[OBS_FIELDS].sum().reset_index()
    domains=sorted(per_patient.domain.unique())
    @lru_cache(maxsize=4096)
    def summary(group):
        totals=per_patient.loc[per_patient.patient_id.isin(group)].groupby('domain')[OBS_FIELDS].sum()
        totals=totals.reindex(domains,fill_value=0)
        totals.loc['ALL']=totals.sum()
        output=[]
        for domain,row in totals.iterrows():
            counts=[int(row[k]) for k in OBS_FIELDS]
            if row.n_eligible_cells!=row.n_observed_cells+row.n_missing_eligible_cells:
                raise ValueError('GRAPH03_OBSERVATION_DENOMINATOR_MISMATCH')
            if row.n_cells!=row.n_opportunity_yes+row.n_opportunity_no+row.n_opportunity_unknown:
                raise ValueError('GRAPH03_OPPORTUNITY_DENOMINATOR_MISMATCH')
            output.append((domain,*counts,row.n_observed_cells/row.n_eligible_cells
                           if row.n_eligible_cells else None))
        return output
    return summary


def administrative_engine(baseline):
    """Same five-calendar-year strata as Graph02; not evidence of protocol change."""
    from .s03_baseline_window import calendar_day
    fields={}
    if 'clinical_anchor_date' in baseline:
        days=baseline.clinical_anchor_date.map(calendar_day)
        dates=pd.to_datetime(days,errors='coerce')
        fields['calendar_era']=(dates.dt.year//5*5).astype('Int64').astype('string').fillna('UNKNOWN')
    if 'demo__protocol' in baseline:
        # Use the same anonymous order as Graph02's PROTOCOL_i inventory.
        original=baseline.demo__protocol.astype('string')
        names={v:f'PROTOCOL_{i}' for i,v in enumerate(sorted(original.dropna().unique()))}
        fields['protocol']=original.map(names).fillna('UNKNOWN')
    table=pd.DataFrame(fields,index=baseline.index)
    table['patient_id']=baseline.patient_id.astype(str)
    @lru_cache(maxsize=4096)
    def summary(group):
        part=table.loc[table.patient_id.isin(group)]
        return [(field,str(level),int(count),len(part))
                for field in fields for level,count in part[field].value_counts(dropna=False).sort_index().items()]
    return summary


def longitudinal_profiles(groups, baseline, resolutions, validation):
    """One row per frozen group/endpoint/window; verified dates only.

    Repeated visits are not independent samples. First/last summaries use one
    verified visit per patient and keep the number of patients with >=2 visits.
    No regression or new temporal policy is introduced.
    """
    from .s03_profiles import ENDPOINT_RANGES
    minimum=int(validation.get('minimum_group_patients',8))
    rows=[]
    endpoints=list(dict.fromkeys([*validation.get('longitudinal_endpoints',[]),
                                  'essdai__total','esspri__total']))
    for sid,obj,label,patients in groups:
        ids=set(patients)
        for endpoint in endpoints:
            resolved=resolutions.get(endpoint)
            for window in ('LONGITUDINAL_POST_INDEX','LONGITUDINAL_POST_CHARACTERIZATION_WINDOW'):
                row=dict(scenario_id=sid,object_id=obj,group=label,endpoint=endpoint,
                         window=window,n_group=len(ids),n_observed_patients=0,
                         n_verified_visits=0,n_patients_2plus=0,status='NOT_ESTIMABLE',
                         reason='ENDPOINT_RESOLUTION_UNAVAILABLE',median_first=None,median_last=None,
                         median_change_first_to_last=None,median_last_followup_years=None)
                if resolved is None or resolved.reason:
                    row['reason']=resolved.reason if resolved else row['reason']
                    # Unknown observation count is not zero verified measurements.
                    row.update(n_observed_patients=None,n_verified_visits=None,n_patients_2plus=None)
                    rows.append(row)
                    continue
                visits=resolved.observations
                if window=='LONGITUDINAL_POST_CHARACTERIZATION_WINDOW':
                    visits=after_characterization_window(visits,baseline)
                visits=visits.loc[visits.patient_id.isin(ids)&visits.value.notna()].copy()
                if endpoint in ENDPOINT_RANGES:
                    visits=visits.loc[visits.value.between(0,ENDPOINT_RANGES[endpoint])]
                counts=visits.groupby('patient_id').size()
                n=len(counts)
                row.update(n_observed_patients=n,n_verified_visits=len(visits),
                           n_patients_2plus=int(counts.ge(2).sum()))
                if n<minimum:
                    row['reason']='INSUFFICIENT_OBSERVED_PATIENTS'
                else:
                    visits=visits.sort_values(['patient_id','visit_date'])
                    first=visits.drop_duplicates('patient_id',keep='first').set_index('patient_id')
                    last=visits.drop_duplicates('patient_id',keep='last').set_index('patient_id')
                    repeated=counts.index[counts.ge(2)]
                    row.update(status='DESCRIPTIVE',reason='CONDITIONAL_ON_FROZEN_MEMBERSHIP',
                               median_first=float(first.value.median()),median_last=float(last.value.median()),
                               median_last_followup_years=float(last.time_years.median()))
                    if len(repeated)>=minimum:
                        row['median_change_first_to_last']=float((last.value-first.value).loc[repeated].median())
                rows.append(row)
    return pd.DataFrame(rows,columns=['scenario_id','object_id','group','endpoint','window','n_group',
        'n_observed_patients','n_verified_visits','n_patients_2plus','status','reason',
        'median_first','median_last','median_change_first_to_last','median_last_followup_years'])
