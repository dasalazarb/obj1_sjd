"""Observed ESSDAI/ESSPRI by linked clinical episode and fixed Screen membership."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.studies.graph._baseline_preparation import INDEX_DATE, _flag
from .s03_screen_release import ENDPOINTS

TIME_BASIS = 'elapsed_years_from_selected_baseline_to_linked_clinical_episode'


def followup_episodes(master, baseline):
    if master.empty:
        return pd.DataFrame(columns=['patient_id', 'time_years']), 0
    visits = master.loc[_flag(master.clinical_visit, 'clinical_visit', null=True)].copy() if 'clinical_visit' in master else master.copy()
    missing_date = int(visits[INDEX_DATE].isna().sum())
    starts = visits.patient_id.map(baseline[INDEX_DATE])
    visits['time_years'] = (visits[INDEX_DATE] - starts).dt.days / 365.25
    return visits.loc[visits.time_years.gt(0)].copy(), missing_date


def model(data, *, adjusted, minimum, min_group, min_visits):
    repeated = data.groupby('patient_id').time_years.transform('size').ge(min_visits)
    counts = data.loc[repeated].groupby('focal').patient_id.nunique().reindex([0, 1], fill_value=0)
    n_patients = data.patient_id.nunique()
    row = dict(n_model_patients=n_patients, n_model_observations=len(data),
               n_comparator_with_repeated_followup=int(counts.loc[0]), n_focal_with_repeated_followup=int(counts.loc[1]),
               status='NOT_ESTIMABLE')
    if n_patients < minimum or counts.min() < min_group:
        return {**row, 'reason': 'INSUFFICIENT_REPEATED_FOLLOWUP_SUPPORT'}
    formula = 'value ~ focal * time_years' + (' + baseline_score' if adjusted else '')
    design = smf.ols(formula, data=data)
    if np.linalg.matrix_rank(design.exog) != design.exog.shape[1]:
        return {**row, 'reason': 'RANK_DEFICIENT_TIME_MODEL'}
    try:
        fit = design.fit(cov_type='cluster', cov_kwds={'groups': data.patient_id, 'use_correction': True}, use_t=True)
        interval = fit.conf_int()
        if not np.isfinite(interval.to_numpy()).all():
            return {**row, 'reason': 'NONFINITE_MODEL_INTERVAL'}
        slopes = np.eye(len(fit.params))[[fit.params.index.get_loc(term) for term in ('time_years', 'focal:time_years')]]
        row.update(status='EXPLORATORY', reason='', formula=formula, dependence='patient_cluster_robust',
                   n_model_focal=data.loc[data.focal.eq(1), 'patient_id'].nunique(),
                   n_model_comparator=data.loc[data.focal.eq(0), 'patient_id'].nunique())
        for name, contrast in [('comparator_slope', slopes[0]), ('focal_slope', slopes.sum(axis=0)), ('difference_in_slopes', slopes[1])]:
            estimate = fit.t_test(contrast)
            lower, upper = estimate.conf_int()[0]
            row.update({name: estimate.effect.item(), f'{name}_ci_low': lower, f'{name}_ci_high': upper})
        return row
    except (ValueError, np.linalg.LinAlgError):
        return {**row, 'reason': 'TIME_MODEL_FIT_FAILED'}


def longitudinal(master, baseline, contrasts, source_status, validation, *, primary_only=False):
    visits, n_missing_date = followup_episodes(master, baseline)
    models, summaries = [], []
    for endpoint in ENDPOINTS:
        present = endpoint in visits
        scores = baseline.get(endpoint, pd.Series(np.nan, index=baseline.index))
        raw = visits.loc[visits[endpoint].notna(), ['patient_id', 'time_years', endpoint]].rename(columns={endpoint: 'value'}) if present else pd.DataFrame(columns=['patient_id', 'time_years', 'value'])
        # Distinct episodes sharing a day are counted in the audit and excluded
        # from the observed endpoint analysis to avoid double weighting that day.
        collisions = raw.duplicated(['patient_id', 'time_years'], keep=False)
        observed = raw.loc[~collisions].copy()
        observed['baseline_score'] = observed.patient_id.map(scores)
        observed['baseline_change'] = observed.value - observed.baseline_score
        no_source = source_status if source_status != 'AVAILABLE' else '' if present else 'OBSERVED_ENDPOINT_UNAVAILABLE'
        for name, (left, right) in contrasts.items():
            focal = 'C2' if name == 'C2_secondary' else 'C0'
            common = dict(endpoint=endpoint, contrast=name, time_basis=TIME_BASIS, focal_group=focal)
            analysis = observed.loc[observed.patient_id.isin(left | right)].copy()
            analysis['focal'] = analysis.patient_id.isin(left).astype(int)
            for label, ids in [(focal, left), (f'non-{focal}', right)]:
                all_visits = visits.loc[visits.patient_id.isin(ids)]
                part = analysis.loc[analysis.patient_id.isin(ids)]
                latest = part.sort_values('time_years').drop_duplicates('patient_id', keep='last')
                all_days = all_visits[['patient_id', 'time_years']].drop_duplicates()
                followup = all_days.groupby('patient_id').time_years.max()
                counts = part.groupby('patient_id').size()
                summaries.append(dict(**common, group=label, n_total=len(ids),
                                      n_with_observed_baseline=int(scores.reindex(sorted(ids)).notna().sum()),
                                      n_clinical_followup_patients=len(followup), n_clinical_followup_days=len(all_days),
                                      n_observed_followup_patients=len(latest), n_observed_followup_days=len(part),
                                      n_patients_2plus_observed_days=int(counts.ge(2).sum()),
                                      n_clinical_followup_days_without_resolved_score=len(all_days)-len(part),
                                      n_same_day_observations_excluded=int((collisions & raw.patient_id.isin(ids)).sum()),
                                      median_last_clinical_followup_years=followup.median(),
                                      median_last_observed_followup_years=latest.time_years.median(),
                                      q25_last_observed_followup_years=latest.time_years.quantile(.25),
                                      q75_last_observed_followup_years=latest.time_years.quantile(.75),
                                      n_with_last_score_and_baseline=int(latest.baseline_change.notna().sum()),
                                      median_change_to_last_observed=latest.baseline_change.median(),
                                      q25_change_to_last_observed=latest.baseline_change.quantile(.25),
                                      q75_change_to_last_observed=latest.baseline_change.quantile(.75),
                                      status='DESCRIPTIVE' if len(latest) else 'NOT_ESTIMABLE',
                                      reason=no_source or ('NO_POST_BASELINE_OBSERVED_SCORE' if latest.empty else '')))
            cases = [('post_baseline', analysis, False)]
            if name == 'principal' and not primary_only:
                counts = analysis.groupby('patient_id').time_years.transform('size')
                cases += [('baseline_score_adjusted', analysis.dropna(subset=['baseline_score']), True),
                          ('repeated_observations_only', analysis.loc[counts.ge(validation['minimum_visits_per_patient'])], False)]
            for scenario, data, adjusted in cases:
                result = (dict(status='NOT_ESTIMABLE', reason=no_source, n_model_patients=0, n_model_observations=0)
                          if no_source else model(data, adjusted=adjusted, minimum=validation['minimum_model_patients'],
                                                 min_group=validation['minimum_patients_per_community'],
                                                 min_visits=validation['minimum_visits_per_patient']))
                models.append(dict(**common, scenario=scenario, **result))
    return pd.DataFrame(summaries), pd.DataFrame(models), n_missing_date
