"""Aggregate recruitment and calendar audit for the exact frozen baseline keys."""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import chi2_contingency, fisher_exact

from src.studies.graph._baseline_preparation import INDEX_DATE, KEYS, _date_source
from src.studies.graph._pipeline import digest
from ..stage02.s02_contracts import safe_artifact
from .s03_statistics import cliffs_delta

# Step 10's classify_spine_column/derive_public_name document this as the
# protocol of origin for an authoritative clinical episode.
EPISODE_PROTOCOL = 'spine__source_protocol'
UNKNOWN = 'unknown'


def load_enrollment(contract_path, inputs, protocols, release_id, effective_sha):
    """Link steward-reviewed enrollment records by frozen patient and episode."""
    payload = contract_path.read_bytes()
    contract = json.loads(payload)
    if not isinstance(contract, dict) or not isinstance(contract.get('fields'), dict):
        raise ValueError('UNVERIFIED_ENROLLMENT_CONTRACT')
    fields = contract['fields']
    if (contract.get('schema_version') != 'graph02.reviewed_enrollment.v1'
            or contract.get('release_id') != release_id or contract.get('effective_sha256') != effective_sha
            or contract.get('date_semantics') != 'actual_protocol_enrollment_date'
            or contract.get('protocol_semantics') != 'authoritative_enrollment_in_both_target_protocols'
            or not all(isinstance(contract.get(name), str) and contract[name].strip()
                       for name in ('source_id', 'schema_or_codebook', 'linkage_review'))
            or set(fields) != {*KEYS, 'protocol', 'enrollment_date'}
            or any(not isinstance(name, str) or not name for name in fields.values())
            or len(set(fields.values())) != len(fields)):
        raise ValueError('UNVERIFIED_ENROLLMENT_CONTRACT')
    source = safe_artifact(contract_path.parent, contract['artifact'])
    if source.suffix != '.parquet' or digest(source) != contract.get('sha256'):
        raise ValueError('ENROLLMENT_ARTIFACT_HASH_MISMATCH')
    frame = pd.read_parquet(source, columns=list(fields.values())).rename(columns={v: k for k, v in fields.items()})
    if digest(source) != contract['sha256'] or payload != contract_path.read_bytes():
        raise ValueError('ENROLLMENT_ARTIFACT_CHANGED_DURING_READ')
    return link_enrollment(frame, inputs.baseline, protocols), {
        'source_id': contract['source_id'], 'schema_or_codebook': contract['schema_or_codebook'],
        'linkage_review': contract['linkage_review'], 'date_semantics': contract['date_semantics'],
        'protocol_semantics': contract['protocol_semantics'], 'fields': fields,
        'key': KEYS, 'source_sha256': contract['sha256'], 'contract_sha256': digest(contract_path),
    }


def link_enrollment(frame, baseline, protocols):
    keys = baseline[KEYS].reset_index(drop=True)
    frame = frame.copy()
    frame[KEYS] = frame[KEYS].astype('string')
    known_patient = frame.patient_id.isin(baseline.index)
    linked = frame.merge(keys, on=KEYS, how='inner', validate='many_to_one')
    n_linked = len(linked)
    linked['protocol'] = linked.protocol.astype('string').str.strip().str.upper()
    linked['date'] = _date_source(linked, 'enrollment_date')
    invalid_date_rows = int((linked.enrollment_date.notna() & linked.date.isna()).sum())
    unresolved_protocol = set(linked.loc[~linked.protocol.isin(protocols), 'patient_id'])
    resolved = linked.loc[linked.protocol.isin(protocols), ['patient_id', 'protocol', 'date']]
    # Exact repeated evidence contributes once. A date conflict within one
    # patient/protocol invalidates that date without erasing known enrollment.
    dedup = resolved.drop_duplicates()
    by_patient = {}
    conflict_count = 0
    for patient, part in dedup.groupby('patient_id'):
        dates = part.groupby('protocol').date.agg(['nunique', 'min'])
        conflict_count += int(dates['nunique'].gt(1).sum())
        if len(dates) == 2:
            group = 'both'
        elif patient not in unresolved_protocol:
            group = dates.index[0] + ' only'
        else:
            group = UNKNOWN
        year = dates['min'].min().year if group != UNKNOWN and dates['nunique'].eq(1).all() else np.nan
        by_patient[patient] = (group, year)
    result = pd.DataFrame.from_dict(by_patient, orient='index', columns=['enrollment_protocol', 'enrollment_year'])
    result = result.reindex(baseline.index)
    result['enrollment_protocol'] = result.enrollment_protocol.fillna(UNKNOWN)
    result['enrollment_year'] = pd.to_numeric(result.enrollment_year)
    qc = dict(n_patients=len(result), n_patients_linked=linked.patient_id.nunique(), n_linked_rows=n_linked,
              n_cohort_rows_not_linked_to_selected_episode=int(known_patient.sum()) - n_linked,
              n_source_rows_without_keys=int(frame[KEYS].isna().any(axis=1).sum()),
              n_exact_duplicate_evidence_rows_removed=len(resolved)-len(dedup), n_protocol_date_conflicts=conflict_count,
              n_invalid_date_rows=invalid_date_rows, n_noncanonical_protocol_patients=len(unresolved_protocol),
              n_missing_protocol=int(result.enrollment_protocol.eq(UNKNOWN).sum()),
              n_missing_enrollment_year=int(result.enrollment_year.isna().sum()))
    return result, qc


def episode_protocol(inputs, effective_path, effective_sha, protocols):
    if not effective_path.is_file():
        return None, {'status': 'NOT_ESTIMABLE', 'reason': 'FROZEN_EFFECTIVE_UNAVAILABLE'}
    if digest(effective_path) != effective_sha:
        raise ValueError('FROZEN_SCREEN_EFFECTIVE_HASH_MISMATCH')
    if EPISODE_PROTOCOL not in pq.read_schema(effective_path).names:
        return None, {'status': 'NOT_ESTIMABLE', 'reason': 'FROZEN_EPISODE_PROTOCOL_FIELD_UNAVAILABLE'}
    frame = pd.read_parquet(effective_path, columns=[*KEYS, EPISODE_PROTOCOL])
    if digest(effective_path) != effective_sha:
        raise ValueError('FROZEN_SCREEN_EFFECTIVE_CHANGED_DURING_READ')
    frame[KEYS] = frame[KEYS].astype('string')
    frame = frame.loc[frame.patient_id.isin(inputs.baseline.index)]
    linked = inputs.baseline[KEYS].reset_index(drop=True).merge(
        frame, on=KEYS, how='left', validate='one_to_one', indicator=True).set_index('patient_id')
    if not linked['_merge'].eq('both').all():
        raise ValueError('FROZEN_EPISODE_PROTOCOL_LINKAGE_MISMATCH')
    labels = linked[EPISODE_PROTOCOL].astype('string').str.strip().str.upper()
    labels = labels.where(labels.isin(protocols), UNKNOWN).fillna(UNKNOWN)
    return labels, dict(status='AVAILABLE' if labels.ne(UNKNOWN).any() else 'NOT_ESTIMABLE',
                        field=EPISODE_PROTOCOL, key=KEYS, n_patients_linked=len(linked),
                        n_missing_or_noncanonical=int(labels.eq(UNKNOWN).sum()), source_sha256=effective_sha,
                        semantics='protocol of origin for the authoritative baseline clinical episode')


def eras(years, bands):
    result = pd.Series('out of range', index=years.index).mask(years.isna(), UNKNOWN)
    for lower, upper in bands:
        result.loc[years.between(lower, upper)] = f'{lower}–{upper}'
    return result


def protected(counts, minimum):
    return any(count < minimum for count in counts)


def distribution_rows(table, cells, memberships, minimum):
    """Conservatively withhold linked partitions and margins as a single table."""
    primary = {'C0': cells['C0'], 'complement': cells['covered non-C0'] + cells['uncovered']}
    cross = cells.T
    # Entirely absent categories remain explicit but contain no percentages.
    # Suppress linked views together if any observed category has a protected
    # cell in the atomic (mutually exclusive) membership partition.
    active = cross.loc[cross.sum(axis=1).gt(0)]
    withheld = protected(active.to_numpy().ravel(), minimum)
    rows = []
    for group, counts in {**primary, 'covered non-C0': cells['covered non-C0'],
                          'uncovered': cells['uncovered']}.items():
        observed = counts.drop(index=UNKNOWN, errors='ignore').sum()
        for category, count in counts.items():
            common = dict(table=table, group=group, category=category)
            if withheld or category not in active.index:
                rows.append(dict(**common, status='WITHHELD', reason='PROTECTED_CELL_OR_LINKED_MARGIN'))
                continue
            total_category = primary['C0'][category] + primary['complement'][category]
            rows.append(dict(**common, status='DESCRIPTIVE', count=count, denominator=memberships[group],
                             percent=100 * count / memberships[group], observed_denominator=observed,
                             observed_percent=100 * count / observed if category != UNKNOWN and observed else None,
                             percent_c0_within_category=100 * primary['C0'][category] / total_category))
    observed = pd.DataFrame(primary).drop(index=UNKNOWN, errors='ignore')
    observed = observed.loc[observed.sum(axis=1).gt(0)].T
    if not withheld and observed.shape[1] >= 2 and observed.sum(axis=1).gt(0).all():
        chi2 = chi2_contingency(observed, correction=False).statistic
        stats = dict(cramers_v=np.sqrt(chi2 / observed.to_numpy().sum()), n_observed=observed.to_numpy().sum())
        if observed.shape == (2, 2):
            fisher = fisher_exact(observed)
            stats.update(fisher_p_descriptive=fisher.pvalue, fisher_odds_ratio=fisher.statistic,
                         fisher_first_category=observed.columns[0], fisher_second_category=observed.columns[1])
        rows.append(dict(table=table, group='C0 vs complement', status='DESCRIPTIVE', **stats))
    else:
        rows.append(dict(table=table, group='C0 vs complement', status='WITHHELD' if withheld else 'NOT_ESTIMABLE',
                         reason='PROTECTED_CELL_OR_LINKED_MARGIN' if withheld else 'INSUFFICIENT_LEVELS'))
    return rows, withheld


def _year_support(years, partition):
    c0 = set(years.loc[partition.eq('C0')].dropna())
    other = set(years.loc[partition.ne('C0')].dropna())
    return bool(c0 & other), len(c0 & other)


def audit_recruitment(inputs, policy, minimum, *, contract_path, effective_path, effective_sha, release_id):
    baseline = inputs.baseline
    c0, rest = inputs.contrasts['principal']
    _, covered_rest = inputs.contrasts['covered']
    partition = pd.Series('uncovered', index=baseline.index)
    partition.loc[sorted(c0)] = 'C0'
    partition.loc[sorted(covered_rest)] = 'covered non-C0'
    groups = ['C0', 'covered non-C0', 'uncovered']
    memberships = {label: int(partition.eq(label).sum()) for label in groups} | {'complement': len(rest)}
    protocols = policy['protocols']
    qc = {'enrollment': {'status': 'NOT_ESTIMABLE', 'reason': 'VERIFIED_LINKED_ENROLLMENT_SOURCE_REQUIRED',
                         'source_needed': 'Reviewed protocol enrollment records with actual enrollment dates linked to selected episodes'},
          'baseline_calendar_year': dict(status='AVAILABLE', field=INDEX_DATE, key=KEYS,
                                         semantics='selected clinical baseline episode calendar year'),
          'privacy_class': 'INTERNAL_RESTRICTED', 'minimum_cell': minimum}
    rows, dimensions = [], {}
    yearly = {'baseline_calendar_year': baseline[INDEX_DATE].dt.year}
    if contract_path:
        try:
            (enrollment, counts), provenance = load_enrollment(contract_path, inputs, protocols, release_id, effective_sha)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            qc['enrollment'].update(reason='ENROLLMENT_SOURCE_UNVERIFIED', error_type=type(exc).__name__)
        else:
            qc['enrollment'] = dict(status='AVAILABLE' if enrollment.enrollment_protocol.ne(UNKNOWN).any() else 'NOT_ESTIMABLE',
                                    **provenance, **counts)
            dimensions['enrollment_protocol'] = (enrollment.enrollment_protocol, [*(p + ' only' for p in protocols), 'both', UNKNOWN])
            yearly['enrollment_year'] = enrollment.enrollment_year
    qc['enrollment_year'] = dict(status='AVAILABLE' if 'enrollment_year' in yearly and yearly['enrollment_year'].notna().any()
                                 else 'NOT_ESTIMABLE', rule=policy['dual_enrollment_date_rule'])
    try:
        episode, qc['baseline_episode_protocol'] = episode_protocol(inputs, effective_path, effective_sha, protocols)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        episode = None
        qc['baseline_episode_protocol'] = dict(status='NOT_ESTIMABLE', reason='FROZEN_EPISODE_PROTOCOL_UNVERIFIED',
                                               error_type=type(exc).__name__)
    if episode is not None:
        dimensions['baseline_episode_protocol'] = (episode, [*protocols, UNKNOWN])
    for name, years in yearly.items():
        categories = sorted(years.dropna().unique())
        annual = years.astype('Int64').astype('string').fillna(UNKNOWN)
        atomic = pd.crosstab(annual, partition).reindex(columns=groups, fill_value=0)
        use_bands = atomic.empty or protected(atomic.to_numpy().ravel(), minimum)
        band_categories = [f'{a}–{b}' for a, b in policy['era_bands']] + ['out of range', UNKNOWN]
        bands = eras(years, policy['era_bands'])
        dimensions[name] = (bands, band_categories) if use_bands else (annual, [str(int(x)) for x in categories] + [UNKNOWN])
        dimensions[name + '_era'] = (bands, band_categories)
        left, right = years.loc[sorted(c0)].dropna(), years.loc[sorted(rest)].dropna()
        within = [(int((years.notna() & partition.eq(g)).sum()), int((years.isna() & partition.eq(g)).sum())) for g in groups]
        missing = [n for _, n in within]
        withheld = protected([n for n, _ in within] + ([*missing] if any(missing) else []), minimum)
        if not withheld:
            overlap, n_overlap_years = _year_support(years, partition)
            for label, part in [('C0', left), ('complement', right),
                                *((g, years.loc[partition.eq(g)].dropna()) for g in groups[1:])]:
                q1, q3 = part.quantile([.25, .75])
                rows.append(dict(table=name + '_numeric', group=label, status='DESCRIPTIVE', n_observed=len(part),
                                 median=part.median(), q1=q1, q3=q3, iqr=q3-q1))
            rows.append(dict(table=name + '_numeric', group='C0 vs complement', status='DESCRIPTIVE',
                             cliffs_delta=cliffs_delta(left.to_numpy(), right.to_numpy()),
                             overlapping_years=overlap, n_overlapping_years=n_overlap_years))
        else:
            rows.append(dict(table=name + '_numeric', status='WITHHELD' if len(left) and len(right) else 'NOT_ESTIMABLE',
                             reason='PROTECTED_OR_INSUFFICIENT_YEAR_SUPPORT'))
    for name in ('enrollment_protocol', 'enrollment_year'):
        if name not in dimensions:
            rows.append(dict(table=name, status='NOT_ESTIMABLE', reason=qc['enrollment']['reason']))
    ethnicity = baseline['demo__ethnicity'].astype('string').str.strip().replace('', pd.NA).fillna(UNKNOWN)
    age = pd.to_numeric(baseline['demo__age_at_baseline'], errors='coerce')
    for name, (labels, categories) in dimensions.items():
        if not name.endswith('_era'):
            cells = pd.crosstab(labels, partition).reindex(index=categories, columns=groups, fill_value=0)
            table, _ = distribution_rows(name, cells, memberships, minimum)
            rows.extend(table)
        if name in yearly:
            continue  # Stratify demographics on the fixed era bands.
        strata = pd.crosstab([labels, ethnicity], partition).reindex(columns=groups, fill_value=0)
        # Joint table guard includes every atomic cell and prevents subtraction
        # through the two overlapping membership views or neighboring categories.
        show_ethnicity = not strata.empty and not protected(strata.to_numpy().ravel(), minimum)
        for category in categories:
            subset = labels.eq(category)
            observed_age = [age.loc[subset & partition.eq(g)].dropna() for g in groups]
            observed_support = [len(part) for part in observed_age]
            age_missing = [int((subset & partition.eq(g)).sum()) - n for g, n in zip(groups, observed_support)]
            show_age = not protected(observed_support + (age_missing if any(age_missing) else []), minimum)
            for ethnic_group in sorted(set(ethnicity) | {UNKNOWN}):
                key = (category, ethnic_group)
                common = dict(table=name + '_ethnicity', category=category, ethnicity=ethnic_group)
                if show_ethnicity and key in strata.index:
                    for label, count in strata.loc[key].items():
                        rows.append(dict(**common, group=label, count=count, status='DESCRIPTIVE'))
                    rows.append(dict(**common, group='complement', count=strata.loc[key, groups[1:]].sum(),
                                     status='DESCRIPTIVE'))
                else:
                    rows.append(dict(**common, status='WITHHELD', reason='PROTECTED_OR_LINKED_CELL'))
            if show_age:
                for label, part in zip([*groups, 'complement'], [*observed_age, pd.concat(observed_age[1:])]):
                    rows.append(dict(table=name + '_age', category=category, group=label, status='DESCRIPTIVE',
                                     n_observed=len(part), median=part.median(),
                                     q1=part.quantile(.25), q3=part.quantile(.75), overlapping_group_support=True))
            else:
                rows.append(dict(table=name + '_age', category=category, status='WITHHELD',
                                 reason='PROTECTED_OR_INSUFFICIENT_AGE_SUPPORT'))
    # Source linkage counts are internal QC. Do not emit small positive counts
    # or a mix of totals and margins from which they can be recovered.
    enrollment = qc['enrollment']
    count_fields = [key for key in enrollment if key.startswith('n_')]
    if any(0 < enrollment[key] < minimum for key in count_fields):
        for key in count_fields:
            enrollment[key] = None
        enrollment['linkage_count_status'] = 'WITHHELD_LINKED_COUNTS'
    episode_qc = qc['baseline_episode_protocol']
    if 0 < episode_qc.get('n_missing_or_noncanonical', 0) < minimum:
        episode_qc['n_missing_or_noncanonical'] = None
        episode_qc['linkage_count_status'] = 'WITHHELD_LINKED_COUNTS'
    return rows, qc
