"""Read the frozen Screen contracts used by the prespecified Graph03 analysis."""
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.studies.graph._baseline_preparation import INDEX_DATE, KEYS, _date_source, _flag
from src.studies.graph._pipeline import digest
from ..stage02.s02_contracts import MANIFEST as COMPANION, safe_artifact
from .s03_profiles import numeric

# Share the read-only Graph02 audit definitions for this exact Screen release.
# Neither this module nor the CLI invokes its replay or sensitivity runner.
_frozen = import_module('src.studies.graph.02_graph_information_support')
RELEASE = _frozen.RELEASE
RELEASE_ID = _frozen.RELEASE_ID
EXPERIMENT_ID = _frozen.EXPERIMENT_IDS['I0', 0]
EXPECTED_COMMUNITIES = dict(zip((f'C{i}' for i in range(6)), _frozen.COMMUNITY_SIZES))
EXPECTED_CONTRASTS = {
    'principal': (71, 88), 'covered': (71, 60), 'hard': (46, 63),
    'support70': (40, 67), 'support80': (34, 54), 'C2_secondary': (29, 130),
}
ENDPOINT_RANGES = {
    'essdai__total': 123, 'esspri__total': 10,
    'esspri__dryness': 10, 'esspri__fatigue': 10, 'esspri__pain': 10,
}
ENDPOINTS = ('essdai__total', 'esspri__total')


class ScreenRelease(_frozen.Release):
    def read(self, name, **options):
        safe_artifact(self.path, name)
        result = super().read(name, **options)
        if hasattr(self, 'hashes') and name != COMPANION and name not in self.verified:
            raise ValueError(f'UNPINNED_SCREEN_ARTIFACT: {name}')
        return result


@dataclass
class ScreenInputs:
    release: ScreenRelease
    mapping: list
    communities: dict
    contrasts: dict
    baseline: pd.DataFrame
    features: pd.DataFrame
    support: pd.DataFrame
    distance: pd.Series


def align_memberships(nodes, membership, patients):
    groups, _ = _frozen.node_members(nodes)
    r0 = membership.loc[membership.representation_id.eq('R0')]
    if set(r0.patient_id) != patients:
        raise ValueError('FROZEN_SCREEN_MEMBERSHIP_COHORT_MISMATCH')
    active = r0.loc[_flag(r0.community_membership, 'community_membership')]
    _frozen.columns(active, [], ('patient_id', 'community_id'))
    csv_groups = active.groupby('community_id').patient_id.agg(set).to_dict()
    if len(groups) != len(csv_groups) or len(groups) != len(EXPECTED_COMMUNITIES):
        raise ValueError('FROZEN_SCREEN_COMMUNITY_COUNT_MISMATCH')
    communities, mapping, used = {}, [], set()
    for label, count in EXPECTED_COMMUNITIES.items():
        # The prespecified reconstruction communities have distinct sizes.
        # Size identifies the candidate label, exact set equality verifies it.
        candidates = [key for key, ids in groups.items() if len(ids) == count]
        if len(candidates) != 1:
            raise ValueError(f'FROZEN_SCREEN_NODE_UNION_UNRESOLVED: {label}')
        node_id = candidates[0]
        ids = groups[node_id]
        matches = [key for key, members in csv_groups.items() if members == ids]
        if len(matches) != 1 or matches[0] in used or not ids <= patients:
            raise ValueError(f'FROZEN_SCREEN_MEMBERSHIP_SET_MISMATCH: {label}')
        communities[label] = ids
        used.add(matches[0])
        mapping.append(dict(community=label, mapper_community_id=node_id,
                            membership_community_id=matches[0], n_patients=count))
    return communities, mapping


def populations(communities, patients, hard, support):
    hard_c0, hard_other = hard
    covered = set().union(*communities.values())
    if hard_c0 & hard_other or not (hard_c0 | hard_other) <= covered <= patients:
        raise ValueError('FROZEN_SCREEN_HARD_OR_COVERED_INCONSISTENT')
    c0, c2 = communities['C0'], communities['C2']
    restrictions = {
        'principal': patients, 'covered': covered,
        'support70': set(support.index[support.ge(.70)]),
        'support80': set(support.index[support.ge(.80)]), 'C2_secondary': patients,
    }
    contrasts = {}
    for name, retained in restrictions.items():
        focal = c2 if name == 'C2_secondary' else c0
        contrasts[name] = focal & retained, retained - focal
    contrasts['hard'] = hard
    for name in EXPECTED_CONTRASTS:
        if tuple(map(len, contrasts[name])) != EXPECTED_CONTRASTS[name]:
            raise ValueError(f'FROZEN_SCREEN_CONTRAST_COUNT_MISMATCH: {name}')
    return {name: contrasts[name] for name in EXPECTED_CONTRASTS}


def read_screen(directory):
    release = ScreenRelease(Path(directory).resolve())
    if not release.compatibility or _frozen.MANIFEST not in release.verified:
        raise ValueError('FROZEN_SCREEN_COMPANION_REQUIRED')
    if release.manifest.get('reference_status') != 'PASS':
        raise ValueError('FROZEN_SCREEN_REFERENCE_UNAVAILABLE')
    attempts = release.read(_frozen.TABLES['attempts'])
    reference = _frozen.experiment(attempts, 'I0', 0)
    nodes = release.read(_frozen.PARQUETS['nodes'])
    nodes = nodes.loc[nodes.experiment_id.eq(EXPERIMENT_ID)]
    membership = release.read('02_graph_patient_membership.csv', dtype={'community_id': 'string'})
    obs = _frozen.observation(release)
    patients = set(obs.observed.index)
    communities, mapping = align_memberships(nodes, membership, patients)

    hard = release.read(_frozen.PARQUETS['membership'])
    hard = hard.loc[hard.experiment_id.eq(EXPERIMENT_ID)]
    _frozen.columns(hard, ['hard'], ('patient_id', 'community_id'))
    hard = hard.loc[_flag(hard.hard, 'hard')]
    _frozen.columns(hard, [], ('patient_id',))
    for entry in mapping:
        assigned = set(hard.loc[hard.community_id.eq(entry['mapper_community_id']), 'patient_id'])
        if not assigned <= communities[entry['community']]:
            raise ValueError('FROZEN_SCREEN_HARD_MEMBERSHIP_OUTSIDE_NODE_UNION')
    if not hard.community_id.isin([row['mapper_community_id'] for row in mapping]).all():
        raise ValueError('FROZEN_SCREEN_UNKNOWN_HARD_COMMUNITY')
    support = _frozen.support_metrics(obs.observed, obs.applicability, obs.domains)
    hard_c0 = set(hard.loc[hard.community_id.eq(mapping[0]['mapper_community_id']), 'patient_id'])
    contrasts = populations(communities, patients, (hard_c0, set(hard.patient_id) - hard_c0),
                            support['balanced_support', 'CLINICAL'])

    nominal = obs.features.loc[obs.features.kind.eq('nominal'), 'feature']
    baseline = release.read('02_graph_baseline_raw.csv',
                            dtype={KEYS[1]: 'string', **dict.fromkeys(nominal, 'string')},
                            keep_default_na=False, na_values=[''])
    _frozen.columns(baseline, [INDEX_DATE, KEYS[1]], ('patient_id',))
    baseline = baseline.set_index('patient_id', drop=False).sort_index()
    baseline[INDEX_DATE] = _date_source(baseline, INDEX_DATE)
    selection = release.read('02_baseline_selection.csv', dtype={'selected_baseline_episode_id': 'string'})
    _frozen.columns(selection, ['eligible', 'selected_baseline_episode_id', 'selected_baseline_date'], ('patient_id',))
    selection = selection.loc[_flag(selection.eligible, 'eligible')].set_index('patient_id').sort_index()
    if (set(baseline.index) != patients or not baseline.index.equals(selection.index)
            or baseline[KEYS[1]].isna().any() or baseline[INDEX_DATE].isna().any()
            or not baseline[KEYS[1]].eq(selection.selected_baseline_episode_id).fillna(False).all()
            or not baseline[INDEX_DATE].eq(_date_source(selection, 'selected_baseline_date')).all()):
        raise ValueError('FROZEN_SCREEN_SELECTED_BASELINE_MISMATCH')

    columns = ['feature', 'kind', 'domain', 'units']
    features = obs.features.loc[obs.features.feature.isin(obs.observed.columns), columns].drop_duplicates()
    _frozen.columns(features, columns, ('feature',))
    panel = obs.features.loc[obs.features.panel.eq('R0') & obs.features.feature.isin(obs.observed.columns)]
    if not panel.feature_set_id.eq(reference.feature_set_id).all():
        raise ValueError('FROZEN_SCREEN_R0_FEATURE_SET_MISMATCH')
    eligible = panel.loc[_flag(panel.eligible, 'R0 eligible'), 'feature']
    features['in_r0_input_panel'] = features.feature.isin(eligible)
    features = features.set_index('feature').sort_index()
    observed = obs.observed.reindex(index=baseline.index, columns=features.index)
    if not set(features.index) <= set(baseline) or not baseline[features.index].notna().eq(observed).all().all():
        raise ValueError('FROZEN_SCREEN_OBSERVED_BASELINE_MISMATCH')

    lens = release.read(_frozen.PARQUETS['lens'])
    lens = lens.loc[lens.experiment_id.eq(EXPERIMENT_ID)]
    _frozen.columns(lens, ['lens_1', 'lens_2'], ('patient_id',))
    coordinates = lens.set_index('patient_id')[['lens_1', 'lens_2']]
    if set(coordinates.index) != patients or not np.isfinite(coordinates.to_numpy()).all():
        raise ValueError('FROZEN_SCREEN_LENS_MISMATCH')
    distance = pd.Series(np.linalg.norm(coordinates - coordinates.mean(), axis=1), index=coordinates.index)
    return ScreenInputs(release, mapping, communities, contrasts, baseline, features, support, distance)


def read_effective(inputs, override=None):
    """Load observed episode-linked scores from the same Effective bytes as Graph02."""
    identity = inputs.release.compatibility['source_inputs']['integrated']
    if identity['sha256'] != inputs.release.manifest['source_input_hash']:
        raise ValueError('FROZEN_SCREEN_EFFECTIVE_HASH_CONTRACT_MISMATCH')
    path = Path(override or identity['path'])
    if not path.is_file():
        if override is not None:
            raise ValueError('EXPLICIT_EFFECTIVE_INPUT_NOT_FOUND')
        return inputs.baseline.copy(), pd.DataFrame(), 'FROZEN_EFFECTIVE_UNAVAILABLE'
    if digest(path) != identity['sha256']:
        raise ValueError('FROZEN_SCREEN_EFFECTIVE_HASH_MISMATCH')
    structural = KEYS + [INDEX_DATE, 'clinical_visit']
    schema = set(pq.read_schema(path).names)
    if not set(KEYS + [INDEX_DATE]) <= schema:
        raise ValueError('FROZEN_SCREEN_EFFECTIVE_EPISODE_SCHEMA_MISMATCH')
    master = pd.read_parquet(path, columns=[c for c in [*structural, *ENDPOINT_RANGES] if c in schema])
    if digest(path) != identity['sha256']:
        raise ValueError('FROZEN_SCREEN_EFFECTIVE_CHANGED_DURING_READ')
    master[KEYS] = master[KEYS].astype('string')
    master = master.loc[master.patient_id.isin(inputs.baseline.index)].copy()
    _frozen.columns(master, [], KEYS)
    master[INDEX_DATE] = _date_source(master, INDEX_DATE)
    for name, maximum in ENDPOINT_RANGES.items():
        if name in master:
            values = numeric(master[name])
            master[name] = values.where(values.between(0, maximum))
    selected = inputs.baseline[KEYS].reset_index(drop=True).merge(master, on=KEYS, how='left', validate='one_to_one').set_index('patient_id')
    if not selected[INDEX_DATE].reindex(inputs.baseline.index).eq(inputs.baseline[INDEX_DATE]).all():
        raise ValueError('FROZEN_SCREEN_EFFECTIVE_SELECTED_EPISODE_MISMATCH')
    baseline = inputs.baseline.copy()
    for name in ENDPOINT_RANGES:
        if name in selected:
            baseline[name] = selected[name].reindex(baseline.index)
    return baseline, master, 'AVAILABLE'
