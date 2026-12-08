"""Aggregate exploratory profiles for fixed, potentially overlapping patient sets."""
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..stage02.s02_reconstruction_data import child_seed
from .s03_profiles import numeric
from .s03_screen_release import ENDPOINT_RANGES
from .s03_statistics import cliffs_delta

# Freeze these choices by clinical relevance, independent of the effect estimates.
PRIORITY = {
    'activity_and_symptoms': r'^(?:essdai__total|esspri__\w+|pro__sf36_bodily_pain|pro__sf36_vitality|pro__profad_total|pro__mdafs_global)$|dry_eye|dry_mouth',
    'immune_and_hematology': r'complement_c[34]__value|(?:^|_)igg__value|(?:^|_)anti_(?:ro_ssa|la_ssb)__|(?:hemoglobin|platelets?|neutrophils?|lymphocytes?|leukocytes?|wbc)__value',
    'objective_glandular': r'^ext__(?:ocular_schirmer_min|ocular_oxford_max|salivary_flow_unstimulated)$',
    'glandular_structure': r'salivary.*(?:ultrasound|inhomogeneity|grade)|(?:^|_)focus_score(?:_|$)|(?:^|_)hocevar(?:_|$)',
}
ESSDAI_RULES = {
    'constitutional': (None, r'fever|night_sweat|weight_loss'),
    'lymphadenopathy_and_lymphoma': (None, r'lymphadenopathy|splenomegaly|lymphoma'),
    'glandular': (None, r'parotid|submandibular|salivary|schirmer|ocular|sicca|dry_mouth|dry_eye|focus_score'),
    'articular': (None, r'arthritis|arthralgia|joint_pain|synovitis'),
    'cutaneous': (None, r'vasculitis|purpura|urticaria|skin_rash|chilblain'),
    'pulmonary': (None, r'(^|_)(lung|pulmonar\w*|spirometry|dlco|fvc|fev1|dyspnea|cough|interstitial_lung)(_|$)'),
    'renal': (None, r'creatinine|egfr|cystatin|proteinuria|urine_protein|hematuria|urine_ph|bicarbonate|renal'),
    'muscular': (None, r'myositis|myalgia|muscle|creatine_kinase'),
    'peripheral_nervous_system': (None, r'neuropathy|paresthesia|nerve_conduction'),
    'central_nervous_system': (None, r'central_nervous|myelitis|optic_neuritis'),
    'hematological': (r'(^|_)(hemoglobin|platelets?|neutrophils?|lymphocytes?|anc)__value$',
                     r'hematocrit|leukocytes|white_blood|wbc|anemia|cytopenia|erythrocyte'),
    'biological': (r'(complement_c[34]|(?:^|_)igg|immunoglobulin_g|cryoglobulins?|monoclonal_component)__(?:value|text)$',
                   r'complement|c3__|c4__|ch50|immunoglobulin|globulin|cryoglobulin|monoclonal|(^|_)ig[agm](_|$)|protein_electrophoresis'),
}
ESSPRI_RULES = {
    'dryness': (r'^esspri__dryness$', r'dryness|sicca|dry_eye|dry_mouth|swallowing_dry|tear_substitute|sand_gravel|schirmer|salivary_flow'),
    'fatigue': (r'^esspri__fatigue$', r'fatigue|vitality|profad|mdafs'),
    'pain': (r'^esspri__pain$', r'pain|arthralgia|myalgia|profad'),
}


def feature_spec(features):
    endpoints = pd.DataFrame(dict(kind='continuous', domain='ACTIVITY_SYMPTOMS', units='points',
                                  in_r0_input_panel=False), index=pd.Index(ENDPOINT_RANGES, name='feature'))
    spec = pd.concat([features.drop(index=endpoints.index, errors='ignore'), endpoints])
    spec['priority_family'] = [next((label for label, pattern in PRIORITY.items() if re.search(pattern, name)), '')
                               for name in spec.index]
    return spec


def overlap_map(features):
    rows = []
    for name, meta in features.iterrows():
        for instrument, rules in [('ESSDAI', ESSDAI_RULES), ('ESSPRI', ESSPRI_RULES)]:
            for item, (direct, partial) in rules.items():
                if direct and re.search(direct, name):
                    relation, basis = 'direct', 'measures_a_component; scoring_and_attribution_unverified'
                elif re.search(partial, name):
                    relation, basis = 'partial', 'related_construct_or_different_measurement'
                else:
                    relation, basis = 'not_identified', 'no_matching_prespecified_construct'
                rows.append(dict(feature=name, clinical_domain=meta.domain, in_r0_input_panel=meta.in_r0_input_panel,
                                 instrument=instrument, item_or_domain=item, relation=relation, basis=basis))
    return pd.DataFrame(rows)


def prepare_values(baseline, spec):
    values = {}
    for name, meta in spec.iterrows():
        raw = baseline.get(name, pd.Series(np.nan, index=baseline.index))
        if meta.kind == 'nominal':
            values[name] = raw.astype('string')
        else:
            values[name] = numeric(raw)
            if meta.kind == 'binary' and not values[name].dropna().isin((0, 1)).all():
                raise ValueError(f'FROZEN_SCREEN_BINARY_OUT_OF_RANGE: {name}')
    return pd.DataFrame(values, index=baseline.index)


def distribution(values):
    if not len(values):
        return dict(mean=np.nan, sd=np.nan, median=np.nan, q1=np.nan, q3=np.nan, iqr=np.nan, mad=np.nan)
    q1, median, q3 = np.quantile(values, [.25, .5, .75])
    return dict(mean=values.mean(), sd=values.std(ddof=1) if len(values) > 1 else np.nan,
                median=median, q1=q1, q3=q3, iqr=q3-q1, mad=np.median(np.abs(values-median)))


def bootstrap(samples, *, seed, replicates, categorical, center):
    """Resample patients within membership strata, drawing the intersection once."""
    rng = np.random.default_rng(seed)
    a, b, shared = [rng.choice(part, size=(replicates, len(part))) for part in samples]
    x = np.concatenate([a, shared], axis=1)
    y = np.concatenate([b, shared], axis=1)
    if categorical:
        draws = x.mean(axis=1) - y.mean(axis=1)
        return {'location': np.quantile(draws, [.025, .975])}
    return {
        'location': np.quantile(np.median(x, axis=1)-np.median(y, axis=1), [.025, .975]),
        'dispersion': np.quantile(np.abs(x-center).mean(axis=1)-np.abs(y-center).mean(axis=1), [.025, .975]),
    }


def profile(values, meta, left, right, seed, replicates, minimum, level=None):
    observed = values.dropna()
    strata = [observed.reindex(sorted(ids)).dropna() for ids in (left-right, right-left, left & right)]
    left_obs = pd.concat([strata[0], strata[2]])
    right_obs = pd.concat([strata[1], strata[2]])
    categorical = meta.kind in ('binary', 'nominal')
    if categorical:
        encode = lambda part: part.eq(level).to_numpy(dtype=float)
    else:
        encode = lambda part: part.to_numpy(dtype=float)
    a, b = encode(left_obs), encode(right_obs)
    row = dict(n_left_total=len(left), n_right_total=len(right), n_shared_total=len(left & right),
               n_left=len(a), n_right=len(b), n_shared=len(strata[2]),
               n_left_only=len(strata[0]), n_right_only=len(strata[1]), level=level,
               location_metric='prevalence_difference' if categorical else 'median_difference',
               interpretation='construction_descriptive' if meta.in_r0_input_panel else 'descriptive_association')
    if categorical:
        row.update(left_count=int(a.sum()), right_count=int(b.sum()),
                   left_prevalence=a.mean() if len(a) else np.nan,
                   right_prevalence=b.mean() if len(b) else np.nan)
    else:
        for label, part in [('left', a), ('right', b)]:
            row.update({f'{label}_{key}': value for key, value in distribution(part).items()})
    row['status'] = 'DESCRIPTIVE' if len(a) and len(b) else 'NOT_ESTIMABLE'
    row['interval_status'] = 'INSUFFICIENT_OBSERVED_SUPPORT'
    if not len(a) or not len(b):
        return row
    center = float(observed.median()) if not categorical else np.nan
    effect = float(a.mean()-b.mean()) if categorical else float(np.median(a)-np.median(b))
    row.update(location=effect, signed_effect=effect if categorical else cliffs_delta(a, b))
    if not categorical:
        row.update(cohort_median=center, dispersion_metric='mean_absolute_deviation_difference_from_cohort_median',
                   dispersion=float(np.abs(a-center).mean()-np.abs(b-center).mean()))
    if np.unique(np.r_[a, b]).size == 1:
        row['interval_status'] = 'NO_OBSERVED_VARIATION'
    elif min(len(a), len(b)) >= minimum and len(strata[0]) + len(strata[1]) >= minimum:
        intervals = bootstrap([encode(part) for part in strata], seed=seed, replicates=replicates,
                              categorical=categorical, center=center)
        for estimand, (lower, upper) in intervals.items():
            row.update({f'{estimand}_ci_low': lower, f'{estimand}_ci_high': upper})
        row['interval_status'] = 'CONDITIONAL_PATIENT_BOOTSTRAP_95'
    return row


def profile_tables(baseline, spec, contrasts, communities, *, seed, replicates, minimum):
    values = prepare_values(baseline, spec)
    baseline_rows, direction_rows = [], []
    jobs = [(key, groups, baseline_rows) for key, groups in contrasts.items()]
    jobs += [(label, (communities[label], communities['C0']), direction_rows) for label in ('C1', 'C2', 'C3', 'C4')]
    for key, (left, right), target in jobs:
        for name, meta in spec.iterrows():
            if key in ('covered', 'hard', 'support70', 'support80') and not meta.priority_family:
                continue
            observed = values[name]
            levels = [1.] if meta.kind == 'binary' else [None]
            if meta.kind == 'nominal':
                levels = sorted(observed.dropna().unique()) or [None]
            for level in levels:
                row = profile(observed, meta, left, right, child_seed(seed, 'Graph03', key, name, level),
                              replicates, minimum, level)
                target.append(dict(contrast=key, left_group=key if target is direction_rows else 'C2' if key == 'C2_secondary' else 'C0',
                                   right_group='C0' if target is direction_rows else 'complement', feature=name,
                                   **meta.to_dict(), **row))
    return pd.DataFrame(baseline_rows), pd.DataFrame(direction_rows)


def support_correlations(inputs):
    left, right = inputs.contrasts['principal']
    metrics = [key for key in inputs.support if key[0] in ('missingness', 'balanced_support', 'balanced_support_raw')]
    rows = []
    for group, patients in [('all', left | right), ('C0', left), ('non-C0', right)]:
        for metric, domain in sorted(metrics):
            pairs = pd.concat([inputs.support[metric, domain], inputs.distance], axis=1).loc[sorted(patients)].dropna()
            rho = (float(spearmanr(pairs.iloc[:, 0], pairs.iloc[:, 1]).statistic)
                   if len(pairs) >= 3 and pairs.nunique().min() > 1 else np.nan)
            rows.append(dict(group=group, metric=metric, domain=domain, n_total=len(patients), n=len(pairs),
                             distance='frozen_PC1_PC2_distance_from_full_cohort_centroid', rho=rho,
                             status='DESCRIPTIVE' if np.isfinite(rho) else 'NOT_ESTIMABLE'))
    return pd.DataFrame(rows)
