"""Shared two-pass Graph baseline and typed Effective feature catalogue."""
from dataclasses import dataclass
import importlib
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ._feature_catalog import clean, lab_stem
from src.derivations.pro_scoring import PRO_SCORE_RANGES

THRESHOLDS = {
    'DEMOGRAPHY': .70, 'HISTORY': .50, 'GLANDULAR': .50,
    'HISTOPATHOLOGY': .30, 'IMAGING': .30, 'IMMUNOLOGY': .30,
    'SYSTEMIC_LABS': .70, 'SYMPTOMS_QOL': .50,
}
CLINICAL_DOMAINS = set(THRESHOLDS)
COVERAGE_DOMAINS = CLINICAL_DOMAINS - {'DEMOGRAPHY', 'HISTORY'}
BASELINE_DEFINITION = 'effective_next_clinical_visit_minimum_support'
FORBIDDEN = re.compile(r'(?:^|[_])hla(?:[_]|$)|essdai|esspri|^(?:pop|overlap|ovl)(?:__|[_])', re.I)
KEYS = ['patient_id', 'clinical_episode_id']
INDEX_DATE = 'clinical_anchor_date'
MIN_PATIENT_SUPPORT = .05
LAB_GROUP_ALIASES = {'RENAL_URINARY': 'RENAL_URINALYSIS'}
PHARMA = importlib.import_module('src.studies.pharma.00_profile_labs')
IMMUNE = re.compile(r'(?:^|_)(?:anti(?:body|bodies)?|ana|ssa|ssb|ro52|ro60|rf|rheumatoid_factor|cryoglobulins?|igg[1-4]?|iga|igm|immunoglobulin|complement|c3|c4|ch50|dsdna|cardiolipin|rnp|centromere|scl70)(?:_|$)')
SYSTEMIC_GROUPS = {
    'HEMATOLOGY': r'(?:^|_)(?:hemoglobin|hematocrit|platelets?|neutrophils?|lymphocytes?|eosinophils?|basophils?|monocytes?|reticulocytes?|leukocytes?|wbc|rbc|anc|mchc?|mcv|rdw|mpv)(?:_|$)',
    'RENAL_URINALYSIS': r'(?:^|_)(?:urinalysis|urine|urinary|creatinine|cystatin|egfr|bun|urea|uric_acid)(?:_|$)',
    'HEPATIC': r'(?:^|_)(?:alt|ast|ggt|bilirubin|alkaline_phosphatase|albumin|globulin|total_protein|protein_total)(?:_|$)',
    'METABOLIC_ENDOCRINE': r'(?:^|_)(?:sodium|potassium|chloride|calcium|magnesium|phosphorus|bicarbonate|glucose|hemoglobin_a1c|hba1c|hdl|ldl|cholesterol|triglycerides?|osmolality)(?:_|$)',
    'INFLAMMATION_TISSUE': r'(?:^|_)(?:esr|sedimentation_rate|hscrp|hs_crp|crp|c_reactive_protein|ferritin)(?:_|$)',
    'COAGULATION': r'(?:^|_)(?:inr|pt|ptt|aptt|fibrinogen|d_dimer|prothrombin)(?:_|$)',
}
INFECTION = re.compile(r'(?:^|_)(?:hepatitis|hiv|hcv|hbv|hbsag|cmv|ebv|syphilis|varicella|quantiferon|tuberculosis|sars|lyme)(?:_|$)')
PRO = {'sf36_physical_functioning', 'sf36_role_physical', 'sf36_bodily_pain',
       'sf36_general_health', 'sf36_vitality', 'sf36_social_functioning',
       'sf36_role_emotional', 'sf36_mental_health', 'sf36_pcs', 'sf36_mcs',
       'profad_total', 'mdafs_global'}
GLANDULAR = {
    'ocular_schirmer_min': ('quantized', 50), 'ocular_oxford_max': ('ordinal', 10),
    'ocular_tbut_min': ('continuous', 180), 'ocular_van_bijsterveld_max': ('ordinal', 9),
    'salivary_flow_unstimulated': ('continuous', None), 'salivary_flow_stimulated': ('continuous', None),
    'salivary_total_stimulated_flow': ('continuous', None),
}
SICCA = {'dry_eye_3month', 'sand_gravel_eye', 'tear_substitute',
         'dry_mouth_3month', 'difficulty_swallowing_dry_food'}
HISTORY = {
    'history__disease_duration': "sjogren's_syndrome_history__sjogrens_dx_date",
    'history__diagnostic_delay': "sjogren's_syndrome_history__sjogrens_dx_date",
}
ONSET_COLUMNS = tuple(
    f"sjogren's_syndrome_history__{site}_date_start" for site in ('dry_mouth', 'dry_eye', 'dry_othr'))
DOB_COLUMN = 'ids__dob'
BINARY = {'negative': 0., 'neg': 0., 'false': 0., 'no': 0., '0': 0., '0.0': 0.,
          'positive': 1., 'pos': 1., 'true': 1., 'yes': 1., '1': 1., '1.0': 1.}
DISCRETE = {'ordinal', 'quantized', 'count', 'discrete_score'}
LAB_BINARY = re.compile(r'anti(?:body|bodies)?(?:_|$)|(?:^|_)(?:ana|ssa|ssb|ro52|ro60|rf|rheumatoid_factor|cryoglobulins?|dsdna)(?:_|$)')


@dataclass
class Preparation:
    master: pd.DataFrame
    baseline: pd.DataFrame
    typed: pd.DataFrame
    manifest: pd.DataFrame
    values: dict
    selection: pd.DataFrame
    candidate_values: pd.DataFrame
    candidate_specs: dict

    def training_catalogue(self, rows, minimum_observations):
        audit = _catalogue(self.candidate_values, self.candidate_specs, rows, minimum_observations)
        return [name for name, item in audit.items() if not item['reason']]

    def summary(self):
        selection = self.selection
        shifts = selection.loc[selection.baseline_reassigned, 'baseline_shift_days']
        features = self.manifest.drop_duplicates('source_column')
        included = features.loc[features.included]
        return {
            'n_source_patients': len(selection),
            'n_official_baselines': int(selection.original_baseline_episode_id.notna().sum()),
            'n_below_minimum': int(selection.original_clinical_coverage.lt(MIN_PATIENT_SUPPORT).sum()),
            'n_reassigned': int(selection.baseline_reassigned.sum()),
            'n_no_adequate_next_visit': int(selection.reason.isin([
                'NO_NEXT_CLINICAL_VISIT', 'INSUFFICIENT_NEXT_CLINICAL_SUPPORT', 'AMBIGUOUS_NEXT_VISIT_ORDER']).sum()),
            'n_eligible': int(selection.eligible.sum()),
            'n_excluded_final_panel': int(selection.reason.eq('INSUFFICIENT_FINAL_CLINICAL_SUPPORT').sum()),
            'baseline_shift_days': shifts.describe().dropna().to_dict(),
            'features_by_domain': included.clinical_domain.value_counts().to_dict(),
            'missingness_by_domain': [
                dict(domain=domain, n_features=len(block), missing_pre=float(1-block.coverage_pre.mean()),
                     missing_post=float(1-block.coverage_post.mean()))
                for domain, block in included.groupby('clinical_domain')],
        }


def _flag(series, name, *, null=False):
    tokens = series.astype('string').str.lower()
    values = tokens.map({'true': True, 'false': False, '1': True, '0': False, '1.0': True, '0.0': False})
    if (series.notna() & values.isna()).any() or (not null and values.isna().any()):
        raise ValueError(f'INVALID_GRAPH_EPISODE_FLAG: {name}')
    return values.fillna(False).astype(bool)


def _dates(series):
    return pd.to_datetime(series, format='mixed', errors='coerce', utc=True).dt.tz_localize(None).dt.normalize()


def _date_source(frame, column):
    if column not in frame:
        return pd.Series(pd.NaT, index=frame.index, dtype='datetime64[ns]')
    raw = frame[column]
    # Require a complete source date; pandas can otherwise turn a year into January 1.
    full = raw.astype('string').str.fullmatch(r'(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[T ].*)?|\d{1,2}[-/]\d{1,2}[-/]\d{4})')
    return _dates(raw.where(full.fillna(False)))


def _derive(frame, official):
    anchor = frame[INDEX_DATE]
    age = _numeric(frame.get('demo__age_at_baseline', pd.Series(np.nan, index=frame.index)), 0, 125)
    visit_age = _numeric(frame.get('demo__age_at_visit', pd.Series(np.nan, index=frame.index)), 0, 125)
    dob_age = _numeric((anchor-_date_source(frame, DOB_COLUMN)).dt.days/365.25, 0, 125)
    frame['demo__age_at_baseline'] = age.where(official, visit_age).fillna(dob_age)
    dx = _date_source(frame, HISTORY['history__disease_duration'])
    onset = pd.concat([_date_source(frame, name) for name in ONSET_COLUMNS], axis=1).min(axis=1)
    frame['history__disease_duration'] = (anchor-dx).dt.days.where(dx.le(anchor))/365.25
    frame['history__diagnostic_delay'] = (dx-onset).dt.days.where(onset.le(dx) & dx.le(anchor))/365.25


def _numeric(series, lower=None, upper=None):
    values = pd.to_numeric(series, errors='coerce').astype(float)
    values = values.where(np.isfinite(values))
    if lower is not None:
        values = values.where(values.ge(lower))
    if upper is not None:
        values = values.where(values.le(upper))
    return values


def _candidate(column, labs, exact, assay_rules):
    if FORBIDDEN.search(column):
        return None, 'OUT_OF_SCOPE'
    if stem := lab_stem(column):
        lab = stem.removeprefix('lab__')
        mapped = labs.get(lab)
        if INFECTION.search(lab) or (mapped and mapped[0] in {'INFECTIOUS_SCREENING','HLA_GENETIC'}):
            return None, 'SCREENING_OR_GENETIC_ASSAY'
        immune = bool(IMMUNE.search(lab) or (mapped and ('IMMUN' in mapped[0] or 'SERO' in mapped[0])))
        if mapped:
            group = mapped[0]
        elif immune:
            group = 'AUTOANTIBODY_SEROLOGY' if LAB_BINARY.search(lab) else 'IMMUNOGLOBULIN_COMPLEMENT'
        else:
            group = next((key for key, pattern in SYSTEMIC_GROUPS.items() if re.search(pattern,lab)), None)
        if group is None:
            return None, 'UNVERIFIED_ASSAY_DOMAIN'
        rule = assay_rules.get(stem, {})
        kind = 'continuous'
        if column.endswith('__text'):
            if rule.get('approval_status') == 'approved' and rule.get('ordinal_categories'):
                kind = 'ordinal'
            elif immune and LAB_BINARY.search(lab):
                kind = 'binary'
            else:
                return None, 'UNVERIFIED_TEXT_ENCODING'
        subdomain = mapped[1] if mapped else group
        if re.search(r'igg(?:_subclass_?|_)?[1-4](?:_|$)', lab):
            subdomain = 'IGG_SUBCLASSES'
        # Preserve distinct ANA titre/pattern and Ro52/Ro60 assays.
        construct = stem
        if kind=='binary' and re.search(r'(?:^|_)(?:ana|titer|titre|quantitative)(?:_|$)', lab):
            construct += '__status'
        threshold = .30 if immune or re.search(r'(?:^|_)(?:hs_?crp|high_sensitivity_c_reactive_protein)(?:_|$)', lab) else .70
        return dict(domain='IMMUNOLOGY' if immune else 'SYSTEMIC_LABS', group=group,
                    subdomain=subdomain, family='lab', construct=construct, kind=kind,
                    assay=stem, threshold=threshold, rule=rule), ''
    name = column.split('__', 1)[-1]
    family = column.split('__', 1)[0]
    lower, upper = 0, None
    if not column.startswith(('demo__', 'history__', 'ext__', 'pro__')):
        return None, 'UNVERIFIED_SOURCE'
    if column in {'demo__age_at_baseline','demo__sex','demo__race','demo__ethnicity'}:
        domain, subdomain, kind = 'DEMOGRAPHY','DEMOGRAPHY','continuous' if name=='age_at_baseline' else 'nominal'
    elif column in HISTORY:
        domain, subdomain, kind = 'HISTORY','DISEASE_HISTORY','continuous'
    elif family=='ext' and name in GLANDULAR:
        domain, subdomain = 'GLANDULAR', name.split('_')[0].upper()
        kind, upper = GLANDULAR[name]
    elif column=='ext__biopsy_focus_score':
        domain, subdomain, kind = 'HISTOPATHOLOGY','BIOPSY','quantized'
    elif re.fullmatch(r'ext__sgus_theander_(?:sg_us_)?final_score_grade', column):
        domain, subdomain, kind, upper = 'IMAGING','THEANDER','ordinal', 3
    elif re.fullmatch(r'ext__sgus_omeract_[lr]_(?:parotid|submandibular)_grade', column):
        domain, subdomain, kind, upper = 'IMAGING','OMERACT','ordinal', 3
    elif re.fullmatch(r'ext__sgus_jousse_joulin_(?:[lr]_)?(?:parotid|submandibular)_(?:[lr]_)?(?:total(?:_score)?|homogeneity|inhomogeneity|hyperechoic_bands|echogenicity)', column):
        domain, subdomain, kind = 'IMAGING','JOUSSE_JOULIN','ordinal'
    elif family=='ext' and name.removeprefix('sicca_') in SICCA and name.startswith('sicca_'):
        domain, subdomain, kind = 'SYMPTOMS_QOL','SICCA','binary'
    elif family=='pro' and name in PRO:
        domain, subdomain, kind = 'SYMPTOMS_QOL', 'SF36' if name.startswith('sf36_') else name.upper(), 'continuous'
        lower, upper = PRO_SCORE_RANGES[name]
        if name not in {'sf36_pcs','sf36_mcs'}:
            kind = 'discrete_score'
    elif exact.get(column, {}).get('encoding') == 'nominal' and family=='pro':
        domain, subdomain, kind = 'SYMPTOMS_QOL','PRO','nominal'
    else:
        return None, 'SUPPLEMENTARY_OR_UNVERIFIED'
    return dict(domain=domain, group='', subdomain=subdomain, family=family if family in {'ext','pro'} else 'clinical',
                construct=column, kind=kind, threshold=THRESHOLDS[domain], lower=lower, upper=upper,
                categories=exact.get(column, {}).get('categories')), ''


def _read_candidates(frame, lab_map, feature_metadata, assay_registry):
    labs = {row.lab: (LAB_GROUP_ALIASES.get(row.s4_group, row.s4_group), row.s4_subgroup)
            for row in lab_map.itertuples() if row.mapping_status == 'MAPPED'}
    expected = {stem: key for key, concept in assay_registry['concepts'].items()
                for stem in (concept['preferred_lab_stem'], *concept.get('approved_exact_aliases',()))}
    typed, specs, excluded = {}, {}, {}
    for column in sorted(frame):
        if not (column.startswith(('lab__','ext__','pro__','demo__','history__','sero__')) or FORBIDDEN.search(column)):
            continue
        spec, reason = _candidate(column, labs, feature_metadata, assay_registry['assays'])
        if spec is None:
            excluded[column] = reason
            continue
        raw = frame[column]
        kind = spec['kind']
        qc = 'pending_source_review' if 'assay' in spec else 'source_contract'
        if 'assay' in spec:
            assay = spec['assay']
            spec['expected_lab_concept'] = expected.get(assay,'')
            if kind in {'binary', 'ordinal'}:
                parsed = raw.map(lambda value: PHARMA.parse_result(value, spec['rule']))
                field = 'order' if kind=='ordinal' else 'category'
                labels = parsed.map(lambda result: result.get(field))
                values = labels.map(BINARY).astype(float) if kind=='binary' else labels.astype(float)
            else:
                values = _numeric(raw)
            for suffix in ('unit_conflict', 'conflict', 'qc_conflict'):
                if (key := f'{assay}__{suffix}') in frame:
                    conflict = clean(frame[key]).isin(['true','1','1.0','yes'])
                    values = values.mask(conflict)
            unit = next((frame[key] for suffix in ('unit', 'units', 'result_unit')
                         if (key := f'{assay}__{suffix}') in frame), None)
            spec['units'] = unit
        elif kind=='nominal':
            values = clean(raw).replace({'f': 'female', 'm': 'male'}) if column=='demo__sex' else clean(raw)
            values = values.mask(values.isin(['not reported','not disclosed','declined','indeterminate','not tested','unknown or not reported']))
            if spec['categories']:
                values = values.where(values.isin(spec['categories']))
            values = values.astype('string')
        elif kind=='binary':
            values = clean(raw).map(BINARY).astype(float)
        else:
            values = _numeric(raw, spec.get('lower'), spec.get('upper'))
            if kind in {'count', 'ordinal'}:
                values = values.where(values.mod(1).eq(0))
        stem = spec.get('assay', column)
        for companion in (stem+'__measurement_date', stem+'_measurement_date'):
            if companion in frame:
                reported = frame[companion]
                measured = _dates(reported)
                values = values.mask(reported.notna() & (measured.isna() | measured.gt(frame[INDEX_DATE])))
        typed[column], specs[column] = values, {**spec, 'qc': qc}
    return pd.DataFrame(typed, index=frame.index), specs, excluded


def _catalogue(typed, specs, rows, minimum_observations):
    audit = {}
    for column, spec in specs.items():
        observed = typed.loc[rows, column].dropna()
        count = len(observed)
        coverage = count/len(rows) if len(rows) else 0.
        reason = ''
        units = spec.get('units')
        if units is not None and units.loc[observed.index].dropna().astype(str).str.strip().nunique()>1:
            reason = 'INCOMPATIBLE_OR_UNRESOLVED_UNITS'
        elif count < minimum_observations:
            reason = 'INSUFFICIENT_VALID_OBSERVATIONS'
        elif coverage < spec['threshold']:
            reason = 'BELOW_DOMAIN_COVERAGE'
        elif observed.nunique()<2:
            reason = 'INSUFFICIENT_CLINICAL_VARIABILITY'
        audit[column] = dict(n=count, coverage=coverage, distinct=observed.nunique(), reason=reason, retained='')
    preferred = sorted(specs, key=lambda c: (c.startswith('lab__egfr_legacy_'), -audit[c]['coverage'], c.endswith('__text'), c))
    components = set()
    active = []
    for column in preferred:
        spec = specs[column]
        if audit[column]['reason']:
            continue
        if column.startswith('lab__egfr_legacy_') and 'lab__egfr_ckd_epi_2021__value' in active:
            audit[column].update(reason='REDUNDANT_LEGACY_ESTIMATE', retained='lab__egfr_ckd_epi_2021__value')
            continue
        if column in {'pro__sf36_pcs','pro__sf36_mcs'} and any(
                x.startswith('pro__sf36_') and x not in {'pro__sf36_pcs','pro__sf36_mcs'}
                and not audit[x]['reason'] for x in audit):
            audit[column]['reason'] = 'SF36_SUMMARY_SUPPLEMENTARY'
            continue
        if spec['subdomain']=='JOUSSE_JOULIN':
            component = re.sub(r'_[lr]_', '_', column)
            if 'total' not in column and (component in components or any(
                    'total' in x and not audit[x]['reason'] and re.search(r'(?:^|_)(parotid|submandibular)(?:_|$)', x).group(1) in column
                    for x in audit if specs[x]['subdomain']=='JOUSSE_JOULIN')):
                audit[column]['reason'] = 'REDUNDANT_INSTRUMENT_COMPONENT'
                continue
            components.add(component)
        for kept in active:
            other = specs[kept]
            same_construct = spec['construct']==other['construct']
            alias = spec['subdomain']==other['subdomain']=='THEANDER'
            comparable = (spec['subdomain']==other['subdomain']=='SALIVARY'
                          and {kept,column} <= {'ext__salivary_flow_stimulated','ext__salivary_total_stimulated_flow'})
            redundant = same_construct
            if alias or comparable:
                paired = typed.loc[rows, [kept, column]].dropna()
                if len(paired)>=minimum_observations:
                    redundant |= paired.iloc[:,0].eq(paired.iloc[:,1]).all()
                    if comparable and paired.nunique().min()>1:
                        redundant |= abs(paired.iloc[:,0].rank().corr(paired.iloc[:,1].rank()))>=.95
            if redundant:
                audit[column].update(reason='REDUNDANT_CONSTRUCT', retained=kept)
                break
        if not audit[column]['reason']:
            active.append(column)
    return audit


def _next_visit(episodes, official, clinical, order):
    same_or_after = episodes.loc[clinical.loc[episodes.index] & episodes[INDEX_DATE].ge(official[INDEX_DATE])]
    same_or_after = same_or_after.drop(index=official.name, errors='ignore')
    same_day = same_or_after[INDEX_DATE].eq(official[INDEX_DATE])
    if same_day.any():
        seq = order.loc[same_or_after.index[same_day]]
        if pd.isna(order.at[official.name]) or seq.isna().any() or seq.eq(order.at[official.name]).any():
            return None, 'AMBIGUOUS_NEXT_VISIT_ORDER'
        same_or_after = same_or_after.loc[~same_day | order.loc[same_or_after.index].gt(order.at[official.name])]
    if same_or_after.empty:
        return None, 'NO_NEXT_CLINICAL_VISIT'
    first = same_or_after.loc[same_or_after[INDEX_DATE].eq(same_or_after[INDEX_DATE].min())]
    if len(first)==1:
        return first.index[0], ''
    seq = order.loc[first.index]
    if seq.isna().any() or seq.eq(seq.min()).sum()!=1:
        return None, 'AMBIGUOUS_NEXT_VISIT_ORDER'
    return seq.idxmin(), ''


def _encode(typed, specs, pre, post, excluded, selected_support):
    manifest, values = [], {}
    for column in sorted(set(specs) | set(excluded)):
        spec = specs.get(column, {})
        final = post.get(column, {})
        reason = final.get('reason', excluded.get(column, ''))
        kind = spec.get('kind', 'unverified')
        variants = {column: None}
        if not reason:
            series = typed[column]
            if kind=='nominal':
                variants = {column+'__cat_'+re.sub(r'[^a-z0-9]+','_', level): level
                            for level in sorted(selected_support[column].dropna().unique())}
                if len(variants) != selected_support[column].nunique():
                    raise ValueError(f'AMBIGUOUS_GRAPH_NOMINAL_ENCODING: {column}')
            for name, level in variants.items():
                values[name] = series if level is None else series.eq(level).where(series.notna()).astype(float)
        for name, level in variants.items():
            manifest.append(dict(feature=name, source_column=column, included=not reason,
                technical_eligible=not reason, clinically_approved=False, clinical_approval_status='pending',
                clinical_domain=spec.get('domain','UNMAPPED'), family=spec.get('family','unmapped'),
                subdomain=spec.get('subdomain',''), derivation_group=spec.get('construct',column),
                lab=spec.get('assay',''), lab_group=spec.get('group',''), kind=kind,
                expected_lab_concept=spec.get('expected_lab_concept',''),
                encoding='one_hot' if kind=='nominal' else kind, category=level,
                representation_type='nominal' if kind=='nominal' else kind,
                source='Effective', source_namespace=column.split('__')[0], available=reason!='SOURCE_UNAVAILABLE',
                parseable=bool(final.get('n',0)), redundancy_pass=not reason.startswith('REDUNDANT'),
                temporal_status='baseline', unit_review_status=spec.get('qc','unverified'),
                pct_nonmissing_baseline=final.get('coverage',0.), n_nonmissing_baseline=final.get('n',0),
                n_unique_baseline=final.get('distinct',0), coverage_pre=pre.get(column,{}).get('coverage',0.),
                coverage_post=final.get('coverage',0.), threshold=spec.get('threshold'),
                valid_lower=spec.get('lower'), valid_upper=spec.get('upper'),
                lineage=('demo__age_at_baseline | demo__age_at_visit | ids__dob + clinical_anchor_date'
                    if column=='demo__age_at_baseline' else
                    ' | '.join([HISTORY[column], *ONSET_COLUMNS] if column.endswith('delay')
                               else [HISTORY[column],INDEX_DATE]) if column in HISTORY else column),
                exclusion_reason=reason, retained_feature=final.get('retained','')))
    return pd.DataFrame(manifest), values


def prepare_baseline(master, lab_map, feature_metadata=None, *, minimum_observations=20):
    missing = set(KEYS+[INDEX_DATE,'is_clinical_baseline']) - set(master)
    if missing:
        raise ValueError('MISSING_EFFECTIVE_GRAPH_COLUMNS: '+','.join(sorted(missing)))
    frame = master.copy().reset_index(drop=True)
    frame[KEYS] = frame[KEYS].astype('string')
    if frame[KEYS].isna().any().any() or frame[KEYS].apply(lambda c: c.str.strip().eq('')).any().any() or frame.duplicated(KEYS).any():
        raise ValueError('INVALID_OR_DUPLICATE_EFFECTIVE_EPISODE_KEYS')
    frame[INDEX_DATE] = _dates(frame[INDEX_DATE])
    if frame[INDEX_DATE].isna().any():
        raise ValueError('INVALID_EFFECTIVE_ANCHOR_DATE')
    official = _flag(frame.is_clinical_baseline, 'is_clinical_baseline')
    clinical = (_flag(frame.clinical_visit.fillna(True), 'clinical_visit') if 'clinical_visit' in frame
                else pd.Series(True, index=frame.index))
    if frame.loc[official,'patient_id'].duplicated().any() or (official & ~clinical).any():
        raise ValueError('INVALID_OFFICIAL_CLINICAL_BASELINE')
    if 'clinical_baseline_date' in frame:
        official_date = _dates(frame.loc[official,'clinical_baseline_date'])
        if not official_date.eq(frame.loc[official,INDEX_DATE]).all():
            raise ValueError('OFFICIAL_BASELINE_DATE_MISMATCH')
    order = _numeric(frame.get('clinical_visit_number', pd.Series(np.nan, index=frame.index)), 1)
    order = order.where(order.mod(1).eq(0))
    frame['is_clinical_baseline'] = official
    frame['clinical_visit'] = clinical
    derived = frame.copy()
    _derive(derived, official)
    typed, specs, excluded = _read_candidates(derived, lab_map, feature_metadata or {}, PHARMA.load_registry())
    for name, source in HISTORY.items():
        if source not in master or (name.endswith('delay') and not set(ONSET_COLUMNS)&set(master)):
            specs.pop(name)
            excluded[name] = 'SOURCE_UNAVAILABLE'
    pre = _catalogue(typed, specs, frame.index[official], minimum_observations)
    pre_clinical = [c for c in pre if not pre[c]['reason'] and specs[c]['domain'] in COVERAGE_DOMAINS]
    if not pre_clinical:
        raise ValueError('NO_PRELIMINARY_CLINICAL_CONSTRUCTS')
    counts = typed[pre_clinical].notna().sum(axis=1)
    coverage = counts/len(pre_clinical)
    records, selected = [], []
    for patient, episodes in frame.groupby('patient_id', sort=True):
        originals = episodes.loc[official.loc[episodes.index]]
        row = dict(patient_id=patient, original_baseline_episode_id=None, original_baseline_date=pd.NaT,
                   selected_baseline_episode_id=None, selected_baseline_date=pd.NaT,
                   original_protocol=None, selected_protocol=None, baseline_reassigned=False, baseline_shift_days=np.nan,
                   original_clinical_coverage=np.nan, selected_clinical_coverage=np.nan,
                   final_clinical_coverage=np.nan, preliminary_denominator=len(pre_clinical),
                   eligible=False, reason='NO_OFFICIAL_BASELINE')
        records.append(row)
        if originals.empty:
            continue
        original = originals.iloc[0]
        chosen = original.name
        row.update(original_baseline_episode_id=original.clinical_episode_id, original_baseline_date=original[INDEX_DATE],
                   original_clinical_coverage=coverage.at[chosen], original_protocol=original.get('demo__protocol'))
        if counts.at[chosen]*20 < len(pre_clinical):
            chosen, reason = _next_visit(episodes, original, clinical, order)
            if chosen is None:
                row.update(reason=reason)
                continue
            row.update(selected_clinical_coverage=coverage.at[chosen])
            if counts.at[chosen]*20 < len(pre_clinical):
                row.update(reason='INSUFFICIENT_NEXT_CLINICAL_SUPPORT')
                continue
        episode = frame.loc[chosen]
        row.update(selected_baseline_episode_id=episode.clinical_episode_id, selected_baseline_date=episode[INDEX_DATE],
                   baseline_reassigned=chosen!=original.name, selected_protocol=episode.get('demo__protocol'),
                   baseline_shift_days=(episode[INDEX_DATE]-original[INDEX_DATE]).days,
                   selected_clinical_coverage=coverage.at[chosen], reason='', eligible=True)
        selected.append(chosen)
    post = _catalogue(typed, specs, selected, minimum_observations)
    final_clinical = [c for c in post if not post[c]['reason'] and specs[c]['domain'] in COVERAGE_DOMAINS]
    if not final_clinical:
        raise ValueError('NO_FINAL_CLINICAL_CONSTRUCTS')
    eligible = []
    for row, index in zip((r for r in records if r['eligible']), selected):
        n = int(typed.loc[index, final_clinical].notna().sum())
        row['final_clinical_coverage'] = n/len(final_clinical)
        if n*20 < len(final_clinical):
            row.update(eligible=False, reason='INSUFFICIENT_FINAL_CLINICAL_SUPPORT')
        else:
            eligible.append(index)
    selection = pd.DataFrame(records).assign(final_denominator=len(final_clinical))
    if not eligible:
        raise ValueError('NO_PATIENTS_WITH_FINAL_CLINICAL_SUPPORT')
    final = [c for c in post if not post[c]['reason']]
    typed_candidates = typed
    selected_support = typed.loc[selected, final]
    typed = typed.loc[eligible, final].reset_index(drop=True)
    baseline = derived.loc[eligible].reset_index(drop=True)
    baseline['clinical_baseline_episode_id'] = baseline.clinical_episode_id
    baseline['clinical_baseline_date'] = baseline[INDEX_DATE]
    baseline['graph_baseline_selected'] = True
    for column in typed:
        baseline[column] = typed[column]
    manifest, values = _encode(typed, specs, pre, post, excluded, selected_support)
    candidates = typed_candidates.loc[eligible].reset_index(drop=True)
    candidates.index = pd.Index(baseline.patient_id, name='patient_id')
    training_specs = {name:{**spec, 'units':pd.Series(spec['units'].loc[eligible].to_numpy(),index=candidates.index)}
                      if spec.get('units') is not None else spec for name,spec in specs.items()}
    return Preparation(frame, baseline, typed, manifest, values, selection, candidates, training_specs)


def read_preparation(path, lab_map_path, metadata=None):
    lab_map = pd.read_csv(Path(lab_map_path)).fillna('')
    return prepare_baseline(pd.read_parquet(path), lab_map, metadata)
