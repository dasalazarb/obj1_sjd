#!/usr/bin/env python3
"""Audit information support in the frozen Graph02 Screen R0/I0/NATIVE reference."""
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
import json
import sys
from time import monotonic

import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.studies.graph._baseline_preparation import COVERAGE_DOMAINS, DISCRETE, FORBIDDEN, _flag
from src.studies.graph._pipeline import digest, git_commit, load_pipeline, save_table, stage_outputs
from src._internal.studies.graph.stage02 import s02_legacy as legacy
from src._internal.studies.graph.stage02.s02_contracts import MANIFEST as GRAPH03_MANIFEST
from src._internal.studies.graph.stage02.s02_feature_registry import construct_weights
from src._internal.studies.graph.stage02.s02_mapper_engine import analyze
from src._internal.studies.graph.stage02.s02_reconstruction import TypedImputer
from src._internal.studies.graph.stage02.s02_reconstruction_data import (
    APPLICABILITY, MISSING_REASONS, NotEstimable, child_seed, encode_completed, fingerprint, make_bundle,
)
from src._internal.studies.graph.stage02.s02_reconstruction_run import (
    MANIFEST, PARQUETS, TABLES, ReconstructionStudy, dependency_versions, load_protocol,
)
from src._internal.studies.graph.stage02.s02_representations import build_space
from src._internal.studies.graph.stage02.s02_resampling import match_sets

RELEASE_ID = '16f1031bef75281d6bed7e20'
RELEASE = ROOT / 'outputs' / 'graph02_reconstruction' / 'clinical' / 'screen' / RELEASE_ID / 'release'
OUTPUT = ROOT / 'outputs' / 'graph02_information_support'
SOURCE_COMMIT = 'fb12a93dc96b98eb6cfff07432467462a42e46c2'
EXPERIMENT_IDS = {
    ('I0', 0): '2dcf315208c09f3d19f858ed',
    ('I3', 0): 'b21bdafcd3f80498be2ddc9f',
    ('I3', 1): '0e2cff8464e99afe96ab104c',
    ('I3', 2): '24e04538d5d3c43766388f6e',
}
COMMUNITY_SIZES = [71, 51, 29, 28, 11, 3]
DOMAIN_SIZES = dict(SYSTEMIC_LABS=52, IMMUNOLOGY=24, SYMPTOMS_QOL=15, GLANDULAR=6,
                    IMAGING=5, HISTOPATHOLOGY=1, DEMOGRAPHY=4)
PRIORITY_DOMAINS = ('IMAGING', 'IMMUNOLOGY', 'SYMPTOMS_QOL')
N_PATIENTS, N_COVERED, N_HARD, N_ENCODED = 159, 131, 109, 113
MATCH_THRESHOLD, MIN_CANDIDATE, MIN_REFERENCE = .50, 8, 3
MAX_PATTERNS, MIN_RECEIVERS = 20, 5
RTOL, ATOL = 1e-5, 1e-7
SUMMARY = '02_information_support_summary.md'
RESULTS = '02_information_support_results.csv'
FIGURES = ('02_information_support_a_missingness.png', '02_information_support_a_centrality.png',
           '02_information_support_b_projection.png', '02_information_support_c_recovery.png')


def require(condition, reason):
    if not condition:
        raise NotEstimable(reason)


def columns(frame, required, key=()):
    missing = (set(required) | set(key)) - set(frame)
    require(not missing, 'MISSING_ARTIFACT_COLUMNS:' + frame.attrs.get('artifact', 'dataframe')
            + ':' + ','.join(sorted(missing)))
    if key:
        require(not frame[list(key)].isna().any().any() and not frame.duplicated(list(key)).any(),
                'MISSING_OR_DUPLICATE_ARTIFACT_KEYS')
    return frame


class Release:
    def __init__(self, path):
        self.path = path
        self.verified = set()
        self.unhashed = set()
        self.manifest = self.read(MANIFEST)
        require(isinstance(self.manifest, dict) and self.manifest.get('schema_version') == 'graph02.reconstruction.v2'
                and self.manifest.get('git_commit') == SOURCE_COMMIT and self.manifest.get('profile') == 'screen'
                and self.manifest.get('stage') == 'release' and self.manifest.get('run_id')
                and self.manifest.get('reference_config_id') == 'R0/I0/NATIVE'
                and self.manifest.get('n_patients') == N_PATIENTS
                and self.manifest.get('n_features') == sum(DOMAIN_SIZES.values())
                and type(self.manifest.get('seed')) is int, 'FROZEN_RELEASE_IDENTITY_MISMATCH')
        self.hashes = self.manifest.get('sha256_by_artifact', {})
        self.compatibility = {}
        if (path / GRAPH03_MANIFEST).is_file():
            companion = self.read(GRAPH03_MANIFEST)
            entry = companion.get('reconstruction_v2', {})
            require(not entry or (entry.get('manifest') == MANIFEST and entry.get('sha256') == digest(path / MANIFEST)),
                    'FROZEN_MANIFEST_CHECKSUM_MISMATCH')
            self.compatibility = companion
            if entry:
                self.verified.add(MANIFEST)
        if MANIFEST not in self.verified:
            self.unhashed.add(MANIFEST)

    def read(self, name, **options):
        path = self.path / name
        require(path.is_file(), 'MISSING_INPUT_' + name)
        if hasattr(self, 'hashes'):
            entry = self.compatibility.get('reconstruction_v2', {})
            expected = {hashes[name] for hashes in (
                self.hashes, self.compatibility.get('baseline_artifacts', {}),
                self.compatibility.get('sha256_by_artifact', {}), entry.get('sha256_by_current_artifact', {}),
            ) if name in hashes}
            if expected:
                require(expected == {digest(path)}, 'INPUT_CHECKSUM_MISMATCH_' + name)
                self.verified.add(name)
            else:
                self.unhashed.add(name)
        if path.suffix == '.json':
            return json.loads(path.read_text())
        if path.suffix == '.parquet':
            frame = pd.read_parquet(path)
            if 'patient_id' in frame:
                frame['patient_id'] = frame.patient_id.astype('string')
            frame.attrs['artifact'] = name
            return frame
        dtypes = {'patient_id': 'string', **options.pop('dtype', {})}
        frame = pd.read_csv(path, dtype=dtypes, float_precision='round_trip', **options)
        frame.attrs['artifact'] = name
        return frame


def experiment(frame, method, draw):
    result = frame.loc[frame.kind.eq('values') & frame.status.eq('PASS') & frame.representation.eq('R0')
                       & frame.method.eq(method) & frame.panel.eq('NATIVE') & frame.draw.eq(draw)]
    require(len(result) == 1, 'MISSING_OR_AMBIGUOUS_R0_I0_I3_EXPERIMENT')
    row = result.iloc[0]
    require(row.experiment_id == EXPERIMENT_IDS[method, draw] and row.n_eligible == N_PATIENTS
            and row.n_processed == N_PATIENTS and row.n_features == N_ENCODED,
            'R0_I0_I3_EXPERIMENT_ID_OR_DIMENSIONS_MISMATCH')
    return row


def node_members(frame):
    columns(frame, ['node_support', 'community_id'], ('node_id', 'patient_id'))
    require(len(frame) > 0 and frame.community_id.notna().all(), 'NO_VALID_MAPPER_NODES')
    groups = {}
    nodes = {}
    for node, block in frame.groupby('node_id', sort=False):
        members = set(block.patient_id)
        require(block.community_id.nunique() == 1 and block.node_support.eq(len(members)).all(),
                'INCONSISTENT_MAPPER_NODE')
        community = int(block.community_id.iloc[0])
        groups.setdefault(community, set()).update(members)
        nodes[node] = (community, members)
    return groups, nodes


def align_communities(reference, candidate):
    ref = sorted(k for k, group in reference.items() if len(group) >= MIN_REFERENCE)
    cand = sorted(k for k, group in candidate.items() if len(group) >= MIN_CANDIDATE)
    matches, scores = match_sets([reference[k] for k in ref], [candidate[k] for k in cand])
    matched = {ref[r['reference']]: cand[r['candidate']] for r in matches if r['jaccard'] > 0}
    maxima = {k: float(scores[i].max()) if cand else np.nan for i, k in enumerate(ref)}
    return matched, maxima


def jaccard(left, right):
    return len(left & right) / len(left | right) if left or right else np.nan


@dataclass
class Reference:
    row: pd.Series
    communities: dict
    nodes: dict
    covered: set
    attempts: pd.DataFrame
    all_nodes: pd.DataFrame


def reference_topology(release):
    attempts = columns(release.read(TABLES['attempts']),
                       ['kind', 'status', 'representation', 'method', 'panel', 'draw',
                        'feature_set_id', 'n_eligible', 'n_processed', 'n_features', 'experiment_id'])
    row = experiment(attempts, 'I0', 0)
    all_nodes = columns(release.read(PARQUETS['nodes']), ['experiment_id'])
    groups, nodes = node_members(all_nodes.loc[all_nodes.experiment_id.eq(row.experiment_id)])
    covered = set().union(*groups.values())
    require([len(groups.get(k, ())) for k in range(len(COMMUNITY_SIZES))] == COMMUNITY_SIZES
            and len(groups) == len(COMMUNITY_SIZES) and len(covered) == N_COVERED,
            'FROZEN_COMMUNITY_OR_COVERAGE_COUNTS_MISMATCH')
    return Reference(row, groups, nodes, covered, attempts, all_nodes)


def populations(ref, patients, log):
    c0 = ref.communities[0]
    all_patients = set(patients)
    require(ref.covered <= all_patients, 'REFERENCE_NODE_PATIENTS_OUTSIDE_COHORT')
    log.add('reference', 'cohort', n_eligible=len(patients), n_c0=len(c0), n_non_c0=len(patients) - len(c0),
            n_covered=len(ref.covered), n_uncovered=len(patients) - len(ref.covered))
    for community, members in sorted(ref.communities.items()):
        log.add('reference', 'community_size', community=community, n=len(members))
    return {
        'C0 vs all non-C0': (c0, all_patients - c0),
        'C0 vs covered non-C0': (c0, ref.covered - c0),
    }


def check_alternatives(ref, patients, log):
    core = ref.communities[0].copy()
    for draw in range(3):
        row = experiment(ref.attempts, 'I3', draw)
        groups, _ = node_members(ref.all_nodes.loc[ref.all_nodes.experiment_id.eq(row.experiment_id)])
        require(set().union(*groups.values()) <= set(patients), 'I3_NODE_PATIENTS_OUTSIDE_COHORT')
        matched, _ = align_communities(ref.communities, groups)
        require(matched.get(0) == 0 and jaccard(ref.communities[0], groups[0]) >= MATCH_THRESHOLD,
                'FROZEN_I3_C0_MATCH_MISMATCH')
        core &= groups[0]
        log.add('reference', 'I3 match', draw=draw, experiment_id=row.experiment_id, community=0,
                n=len(groups[0]), intersection=len(ref.communities[0] & groups[0]),
                jaccard=jaccard(ref.communities[0], groups[0]))
    log.add('reference', 'C0 core and periphery', n_core=len(core), n_peripheral=len(ref.communities[0] - core))
    return core


def hard_populations(release, ref, patients, log):
    frame = columns(release.read(PARQUETS['membership']), ['hard', 'experiment_id'])
    frame = frame.loc[frame.experiment_id.eq(ref.row.experiment_id)]
    columns(frame, [], ('patient_id', 'community_id'))
    # Softmax can give nonzero probability outside a patient's node union.
    # Only actual hard assignments must belong to their assigned community.
    assignments = frame.loc[_flag(frame.hard, 'hard')]
    columns(assignments, [], ('patient_id',))
    for community, block in assignments.groupby('community_id'):
        require(set(block.patient_id) <= ref.communities.get(community, set()), 'HARD_MEMBERSHIP_OUTSIDE_NODE_UNION')
    valid = set(assignments.patient_id)
    c0 = set(assignments.loc[assignments.community_id.eq(0), 'patient_id'])
    require(len(valid) == N_HARD and valid <= ref.covered <= set(patients), 'FROZEN_HARD_ASSIGNMENT_COUNT_MISMATCH')
    log.add('reference', 'hard assignments', n_hard=len(valid), n_hard_c0=len(c0),
            n_covered_without_hard=len(ref.covered - valid), n_c0_with_any_hard=len(ref.communities[0] & valid))
    return c0, valid - c0


def graph03_contract(release, ref, patients, log):
    frame = columns(release.read('02_graph_patient_membership.csv'), ['representation_id', 'community_membership'])
    frame = frame.loc[frame.representation_id.eq('R0') & _flag(frame.community_membership, 'community_membership')]
    columns(frame, [], ('patient_id', 'community_id'))
    require(set(frame.patient_id) <= set(patients), 'GRAPH03_MEMBERSHIP_OUTSIDE_COHORT')
    groups = frame.groupby('community_id').patient_id.agg(set)
    same = sorted(map(sorted, groups)) == sorted(map(sorted, ref.communities.values()))
    log.add('reference', 'Graph03 node-union equivalence', status='EQUIVALENT' if same else 'DIFFERENT',
            n_communities=len(groups), n_reference_communities=len(ref.communities))
    return same


@dataclass
class Observation:
    features: pd.DataFrame
    domains: dict
    observed: pd.DataFrame
    applicability: pd.DataFrame
    opportunity: pd.DataFrame
    reasons: pd.DataFrame


def observation(release):
    features = columns(release.read(TABLES['features'], dtype={'levels': 'string', 'encoded': 'string'}),
                       ['panel', 'feature', 'domain', 'family', 'eligible', 'feature_set_id', 'kind', 'levels', 'encoded'])
    mask = columns(release.read(PARQUETS['observed']),
                   ['observed', 'applicability', 'collection_opportunity', 'missing_reason'], ('patient_id', 'feature'))
    mask_features = set(mask.feature)
    mapping = features.loc[features.feature.isin(mask_features), ['feature', 'domain', 'family']].drop_duplicates()
    columns(mapping, [], ('feature',))
    require(set(mapping.feature) == mask_features and mapping.notna().all().all(), 'MISSING_OR_INCONSISTENT_FEATURE_MAP')
    domains = {domain: sorted(block.feature) for domain, block in mapping.groupby('domain')}
    require({d: len(f) for d, f in domains.items()} == DOMAIN_SIZES, 'FROZEN_OBSERVATION_DOMAIN_COUNTS_MISMATCH')
    require(mask.patient_id.nunique() == N_PATIENTS and len(mask) == N_PATIENTS * sum(DOMAIN_SIZES.values()),
            'FROZEN_OBSERVATION_MASK_DIMENSIONS_MISMATCH')
    mask['observed'] = _flag(mask.observed, 'observed')
    require(mask.applicability.isin(APPLICABILITY).all() and mask.missing_reason.isin(MISSING_REASONS).all()
            and mask.observed.eq(mask.missing_reason.eq('OBSERVED')).all()
            and mask.applicability.eq('NOT_APPLICABLE').eq(mask.missing_reason.eq('NOT_APPLICABLE')).all()
            and not (mask.observed & mask.applicability.eq('NOT_APPLICABLE')).any()
            and (mask.collection_opportunity.isna() | mask.collection_opportunity.isin([True, False])).all(),
            'INCONSISTENT_OBSERVATION_EVIDENCE')
    matrices = [mask.pivot(index='patient_id', columns='feature', values=name) for name in
                ('observed', 'applicability', 'collection_opportunity', 'missing_reason')]
    return Observation(features, domains, *matrices)


def support_metrics(observed, applicability, domains):
    metrics = {}
    for domain, names in {'ALL': list(observed), **domains}.items():
        block = observed[names]
        state = applicability[names]
        count = block.sum(axis=1)
        structural = state.eq('NOT_APPLICABLE').sum(axis=1)
        unknown = state.eq('UNKNOWN').sum(axis=1)
        denominator = len(names) - structural
        metrics['missingness', domain] = 1 - count / len(names)
        metrics['observation', domain] = count / len(names)
        metrics['structural', domain] = structural / len(names)
        metrics['unknown_applicability', domain] = unknown / len(names)
        metrics['unknown_cells', domain] = unknown
        metrics['support_nonstructural', domain] = count / denominator.where(denominator > 0)
    clinical = sorted(COVERAGE_DOMAINS)
    adjusted = pd.DataFrame({d: metrics['support_nonstructural', d] for d in clinical})
    metrics['balanced_support', 'CLINICAL'] = adjusted.mean(axis=1)
    metrics['balanced_support_raw', 'CLINICAL'] = pd.DataFrame({d: metrics['observation', d] for d in clinical}).mean(axis=1)
    metrics['non_evaluable_domains', 'CLINICAL'] = adjusted.isna().sum(axis=1)
    return pd.DataFrame(metrics, index=observed.index)


def baseline_reassignment(release, patients):
    frame = columns(release.read('02_baseline_selection.csv', dtype={
        'original_baseline_episode_id': 'string', 'selected_baseline_episode_id': 'string',
    }), ['eligible', 'baseline_reassigned', 'original_baseline_episode_id', 'selected_baseline_episode_id'], ('patient_id',))
    frame = frame.loc[_flag(frame.eligible, 'eligible')].set_index('patient_id')
    require(set(frame.index) == set(patients) and
            frame[['original_baseline_episode_id', 'selected_baseline_episode_id']].notna().all().all(),
            'BASELINE_SELECTION_COHORT_OR_EPISODE_MISMATCH')
    reassigned = _flag(frame.baseline_reassigned, 'baseline_reassigned')
    require(reassigned.eq(frame.original_baseline_episode_id.ne(frame.selected_baseline_episode_id)).all(),
            'BASELINE_REASSIGNMENT_FLAG_MISMATCH')
    return reassigned, frame.selected_baseline_episode_id


def reference_lens(release, ref, patients):
    frame = columns(release.read(PARQUETS['lens']), ['experiment_id', 'lens_1', 'lens_2'])
    frame = frame.loc[frame.experiment_id.eq(ref.row.experiment_id)]
    columns(frame, [], ('patient_id',))
    lens = frame.set_index('patient_id')[['lens_1', 'lens_2']]
    require(set(lens.index) == set(patients) and np.isfinite(lens.to_numpy()).all(), 'INVALID_FROZEN_LENS')
    return lens


def description(series):
    x = series.dropna()
    lo, hi = (x.quantile(.25), x.quantile(.75)) if len(x) else (np.nan, np.nan)
    constant = len(x) > 0 and x.nunique() == 1
    sd = 0. if len(x) > 1 and constant else x.std()
    mean = x.iloc[0] if constant else x.mean()
    return dict(n=len(x), mean=mean, sd=sd, median=x.median(), q1=lo, q3=hi, iqr=hi-lo)


def compare(log, metric, domain, values, groups, *, rate=False):
    results = {}
    for contrast, (left, right) in groups.items():
        a, b = (description(values.reindex(sorted(group))) for group in (left, right))
        difference = a['mean'] - b['mean'] if a['n'] and b['n'] else np.nan
        pooled = sqrt((a['sd'] ** 2 + b['sd'] ** 2) / 2)
        smd = difference / pooled if pooled > 0 else np.nan
        separation = pooled == 0 and difference != 0
        if pooled == 0:
            smd = float(np.copysign(np.inf, difference)) if separation else 0.
        material = bool(abs(smd) >= .20) if pd.notna(smd) else None
        row = log.add('A', 'contrast', contrast=contrast, metric=metric, domain=domain,
                      n_left_total=len(left), n_right_total=len(right), difference=difference,
                      difference_pp=100 * difference if rate else np.nan, smd=smd,
                      smd_status='CONSTANT_SEPARATION' if separation else 'PASS' if pd.notna(smd) else 'NOT_ESTIMABLE',
                      **{f'left_{k}': v for k, v in a.items()}, **{f'right_{k}': v for k, v in b.items()})
        if metric == 'baseline_reassigned':
            row.update(left_reassigned=int(values.reindex(sorted(left)).sum()),
                       right_reassigned=int(values.reindex(sorted(right)).sum()))
        if metric in {'unknown_cells', 'non_evaluable_domains'}:
            row.update(left_count=int(values.reindex(sorted(left)).sum()), right_count=int(values.reindex(sorted(right)).sum()))
        results[contrast] = material
    return results


def centrality(log, support, distances, groups, geometry):
    compare(log, 'distance_to_reference_center', geometry, distances, groups)
    for metric, domain in [('missingness', 'ALL'), ('balanced_support', 'CLINICAL'),
                           *[('missingness', d) for d in PRIORITY_DOMAINS]]:
        paired = pd.concat([support[metric, domain], distances], axis=1, ignore_index=True).dropna()
        rho = (float(spearmanr(paired[0], paired[1]).statistic)
               if len(paired) >= 3 and paired.nunique().min() > 1 else np.nan)
        log.add('A', 'Spearman', metric=metric, domain=domain, geometry=geometry, n=len(paired), rho=rho,
                status='PASS' if np.isfinite(rho) else 'NOT_ESTIMABLE')


def availability_audit(log, support, groups):
    material = {}
    for metric, domain in support:
        rate = metric not in {'unknown_cells', 'non_evaluable_domains'}
        result = compare(log, metric, domain, support[metric, domain], groups, rate=rate)
        if metric == 'missingness':
            material[domain] = result['C0 vs all non-C0']
    global_material = material['ALL']
    priority = [material[d] for d in PRIORITY_DOMAINS]
    if global_material is True or priority.count(True) >= 2:
        status = 'MATERIAL'
    elif global_material is False and priority.count(True) + priority.count(None) < 2:
        status = 'NO_MATERIAL_IMBALANCE'
    else:
        status = 'NOT_ESTIMABLE'
    log.add('A', 'prespecified SMD rule', status=status, n_material_priority_domains=priority.count(True),
            n_estimable_priority_domains=3-priority.count(None))
    return status


@dataclass
class FrozenPanel:
    bundle: object
    encoded: list
    registry: pd.DataFrame
    families: dict
    config: dict
    protocol: object


def panel_features(obs, ref):
    panel = obs.features.loc[obs.features.panel.eq('R0')].copy()
    columns(panel, [], ('feature',))
    require(len(panel) > 0 and panel.feature_set_id.eq(ref.row.feature_set_id).all(),
            'FROZEN_R0_FEATURE_SET_MISMATCH')
    panel = panel.loc[_flag(panel.eligible, 'R0 eligible')].set_index('feature').sort_index()
    require(panel.encoded.notna().all() and set(panel.index) <= set(obs.observed),
            'FROZEN_R0_SOURCE_PANEL_MISMATCH')
    encoded = [name for entry in panel.encoded for name in entry.split('|')]
    require(len(set(encoded)) == len(encoded) == N_ENCODED
            and not any(FORBIDDEN.search(name) or 'hscrp' in name.lower().replace('_', '') for name in encoded),
            'FROZEN_R0_ENCODING_OR_EXCLUDED_FEATURE_MISMATCH')
    return panel, encoded


def frozen_panel(release, obs, ref, panel, encoded, selection, log):
    cfg = load_pipeline()
    manifest = release.manifest
    protocol = load_protocol(profile=manifest['profile'], seed=manifest['seed'])
    require(protocol.sha256 == manifest.get('config_sha256'), 'FROZEN_RECONSTRUCTION_CONFIG_MISMATCH')
    pipeline_hash = release.compatibility.get('config_sha256')
    require(pipeline_hash == cfg['_config_sha256'], 'FROZEN_PIPELINE_CONFIG_UNVERIFIED_OR_MISMATCH')
    config = dict(cfg['sensitivity'], analysis_mode=cfg['analysis']['mode'], feature_policy=cfg['analysis']['feature_policy'],
                  random_seed=protocol.seed)
    require(config['community_detection']['minimum_patients'] == MIN_CANDIDATE
            and protocol.settings['minimum_match_patients'] == MIN_REFERENCE
            and protocol.settings['match_jaccard'] == MATCH_THRESHOLD, 'FROZEN_MATCHING_CONFIG_MISMATCH')

    # The snapshot already contains the QC'd source values. The encoded registry
    # preserves category spelling and order, including levels absent in a subset.
    registry = columns(release.read('02_graph_clinical_domain_registry.csv', dtype={'category': 'string'},
                                    keep_default_na=False, na_values=['']),
                       ['source_column', 'category', 'family', 'technical_family', 'clinical_domain', 'subdomain',
                        'derivation_group', 'role', 'unit', 'encoding', 'threshold'], ('feature',))
    registry_index = registry.set_index('feature')
    require(set(encoded) <= set(registry_index.index), 'R0_ENCODING_MISSING_FROM_CLINICAL_REGISTRY')
    encoded = registry.loc[registry.feature.isin(encoded), 'feature'].tolist()
    baseline_columns = {'patient_id', 'clinical_episode_id', *panel.index}
    baseline = columns(release.read('02_graph_baseline_raw.csv', keep_default_na=False, na_values=[''],
                       usecols=lambda name: name in baseline_columns,
                       dtype={'clinical_episode_id': 'string',
                              **{name: 'string' for name in panel.index[panel.kind.eq('nominal')]}}),
                       ['clinical_episode_id', *panel.index], ('patient_id',)).set_index('patient_id')
    require(set(baseline.index) == set(obs.observed.index)
            and fingerprint(baseline.index.tolist()) == manifest.get('cohort_id') == ref.row.get('cohort_id')
            and baseline.clinical_episode_id.notna().all(), 'FROZEN_BASELINE_COHORT_MISMATCH')
    if selection is not None:
        require(baseline.clinical_episode_id.eq(selection.reindex(baseline.index)).all(),
                'BASELINE_SNAPSHOT_EPISODE_MISMATCH')
    values = baseline.loc[:, panel.index].copy()
    metadata = []
    for name, row in panel.iterrows():
        feature_names = tuple(row.encoded.split('|'))
        reg = registry_index.loc[list(feature_names)]
        require(reg.source_column.eq(name).all() and reg.technical_family.eq(row.family).all()
                and reg.clinical_domain.eq(row.domain).all(), 'R0_CLINICAL_REGISTRY_INCONSISTENT')
        encoding, levels = (), ()
        if row.kind == 'nominal':
            require(reg.encoding.str.startswith('one_hot').all() and reg.category.notna().all()
                    and reg.category.is_unique and pd.notna(row.levels), 'INVALID_FROZEN_NOMINAL_ENCODING')
            levels = tuple(row.levels.split('|'))
            encoding = tuple(reg.category)
            require(set(encoding) <= set(levels), 'FROZEN_CATEGORY_MISMATCH')
        else:
            require(len(feature_names) == 1, 'INVALID_FROZEN_NUMERIC_ENCODING')
            values[name] = values[name].astype(float)
            if row.kind == 'binary':
                levels = (0., 1.)
            elif row.kind in DISCRETE:
                levels = tuple(sorted(values[name].dropna().unique()))
        require('|'.join(map(str, levels)) == (row.levels if pd.notna(row.levels) else ''),
                'FROZEN_FEATURE_LEVELS_MISMATCH')
        feature = reg.iloc[0]
        metadata.append(dict(feature=name, kind=row.kind, levels=levels, encoded=feature_names, encoding=encoding,
                             family=row.family, domain=row.domain, role=row.role, units=feature.unit,
                             construct=feature.derivation_group, subdomain=feature.subdomain))
    evidence = (matrix.loc[values.index, values.columns] for matrix in (obs.applicability, obs.opportunity, obs.reasons))
    applicability, opportunity, reasons = evidence
    require(values.notna().eq(obs.observed.loc[values.index, values.columns]).all().all(),
            'BASELINE_SNAPSHOT_OBSERVATION_MISMATCH')
    bundle = make_bundle(values, pd.DataFrame(metadata).set_index('feature'),
                         applicability=applicability, opportunity=opportunity, reasons=reasons)
    require(ReconstructionStudy.feature_id(bundle) == ref.row.feature_set_id, 'FROZEN_TYPED_PANEL_FINGERPRINT_MISMATCH')
    families = {name: legacy.family_name(registry_index.at[name, 'family']) for name in encoded}
    require(np.isfinite(list(construct_weights(registry, encoded).values())).all(), 'INVALID_FROZEN_CONSTRUCT_WEIGHTS')
    log.add('reference', 'frozen fit configuration', seed=protocol.seed, n_source_features=len(panel),
            n_encoded_features=len(encoded), feature_set_id=ref.row.feature_set_id,
            pca_variance_target=config['pca']['variance_target'], pca_max_components=config['pca']['max_components'],
            minimum_observations=protocol.settings['min_observations'], minimum_fraction=protocol.settings['min_fraction'],
            **config['mapper'], community_resolution=1.0, community_method=config['community_detection']['method'])
    return FrozenPanel(bundle, encoded, registry, families, config, protocol)


def fit_r0(frozen, bundle, seed, *, retain_transform=False):
    imputer = TypedImputer('I0', frozen.protocol.settings, seed).fit(bundle)
    result = imputer.transform(bundle)
    encoded = encode_completed(bundle, result.values, frozen.encoded)
    require(np.isfinite(encoded.to_numpy()).all(), 'INCOMPLETE_TYPED_REPRESENTATION')
    # The Effective clinical registry carries the threshold marker and all
    # construct metadata consumed by build_space for the historical S3 route.
    space = build_space('R0', encoded, frozen.families, frozen.config, frozen.registry, frozen.registry,
                        result.values, {}, {}, retain_transform=retain_transform)
    return imputer, space


def project(frozen, imputer, space, bundle):
    filled = imputer.transform(bundle).values
    encoded = encode_completed(bundle, filled, frozen.encoded)
    require(np.isfinite(encoded.to_numpy()).all(), 'MASKED_R0_COMPLETION_INCOMPLETE')
    return space.legacy_rep.project(encoded)


def replay(frozen, ref, lens, log):
    seed = child_seed(frozen.protocol.seed, 'values', ref.row.feature_set_id, 'I0', 0, '')
    require(seed == ref.row.get('seed'), 'FROZEN_I0_EXPERIMENT_SEED_MISMATCH')
    imputer, space = fit_r0(frozen, frozen.bundle, seed, retain_transform=True)
    original = project(frozen, imputer, space, frozen.bundle)
    require(np.allclose(original, space.cluster, rtol=RTOL, atol=ATOL), 'UNMASKED_PROJECTION_DOES_NOT_MATCH_FIT')
    target = lens.loc[frozen.bundle.values.index].to_numpy()
    actual = original[:, :2]
    signs = np.where(np.sum(actual * target, axis=0) < 0, -1, 1)
    errors = np.abs(actual * signs - target)
    agrees = np.allclose(actual * signs, target, rtol=RTOL, atol=ATOL)
    log.add('B', 'reference replay', status='PASS' if agrees else 'NOT_ESTIMABLE_REFERENCE_REPLAY',
            n=len(lens), max_abs_error=float(errors.max()), pc1_sign=signs[0], pc2_sign=signs[1],
            rtol=RTOL, atol=ATOL, n_components=original.shape[1], seed=seed,
            explained_variance=float(space.legacy_rep.pca.explained_variance_ratio_.sum()),
            full_geometry='NO_EXACT_EXPERIMENT_ARTIFACT_AT_SOURCE_COMMIT')
    require(agrees, 'REFERENCE_LENS_REPLAY_MISMATCH')
    return imputer, space, np.r_[signs, np.ones(original.shape[1] - 2)], original


def weighted_audit(log, frozen, space, obs, groups):
    weights = {column: (weight / block.sigma) ** 2
               for block in space.legacy_rep.fitted_blocks for column, weight in zip(block.medians.index, block.weights)}
    source_weights = frozen.bundle.metadata.encoded.map(lambda names: sum(weights[name] for name in names))
    observed = obs.observed[source_weights.index]
    nonstructural = obs.applicability[source_weights.index].ne('NOT_APPLICABLE')
    numerator = observed.mul(source_weights).sum(axis=1)
    denominator = nonstructural.mul(source_weights).sum(axis=1)
    weighted = numerator / denominator.where(denominator > 0)
    compare(log, 'R0_weighted_support', 'R0', weighted, groups, rate=True)
    return weighted


def fixed_distances(points, center, node_centers, c0_center):
    return {
        'center': np.linalg.norm(points - center, axis=1),
        'C0_nearest_node': cdist(points, node_centers).min(axis=1),
        'C0_union_center': np.linalg.norm(points - c0_center, axis=1),
    }


def projection_experiment(log, frozen, fit, ref, obs, support, *, artifacts=None):
    imputer, space, signs, original = fit
    score = support['balanced_support', 'CLINICAL']
    receivers = sorted(set(score.index[score.ge(.80)]) & (ref.covered - ref.communities[0]))
    donors = sorted(score.index[score.lt(.80)])
    seed = child_seed(frozen.protocol.seed, 'information_support', 'artificial_masking')
    rng = np.random.default_rng(seed)
    sampled = rng.choice(donors, min(len(donors), MAX_PATTERNS), replace=False).tolist()
    log.add('B', 'sampling', n_receivers=len(receivers), n_available_patterns=len(donors),
            n_sampled_patterns=len(sampled), seed=seed, minimum_receivers=MIN_RECEIVERS, maximum_patterns=MAX_PATTERNS)
    require(len(receivers) >= MIN_RECEIVERS and sampled, 'INSUFFICIENT_RECEIVERS_OR_MISSINGNESS_PATTERNS')

    ids = frozen.bundle.values.index
    recipient = frozen.bundle.slice(receivers)
    original = pd.DataFrame(original * signs, index=ids)
    c0_center = original.loc[sorted(ref.communities[0])].mean().to_numpy()
    node_centers = np.array([original.loc[sorted(members)].mean().to_numpy()
                            for community, members in ref.nodes.values() if community == 0])
    center = original.mean().to_numpy()
    before = original.loc[receivers].to_numpy()
    original_obs = obs.observed.loc[receivers]
    recipient_observed = recipient.observed
    names = recipient.values.columns
    donor_absence = ~obs.observed.loc[sampled, names] & obs.applicability.loc[sampled, names].ne('NOT_APPLICABLE')
    empty_mask = pd.DataFrame(False, index=recipient_observed.index, columns=names)
    unmasked = project(frozen, imputer, space, recipient.hide(empty_mask)) * signs
    require(np.allclose(unmasked, before, rtol=RTOL, atol=ATOL), 'NO_OCCLUSION_CHANGED_REFERENCE_PROJECTION')
    log.add('B', 'no-mask projection check', status='PASS', n=len(receivers))
    records = []
    no_hidden = 0
    coordinates = [f'PC{i + 1}' for i in range(before.shape[1])]
    for pattern_id, donor in enumerate(sampled):
        hidden = recipient_observed & donor_absence.loc[donor]
        effective = hidden.any(axis=1)
        no_hidden += int((~effective).sum())
        if not effective.any():
            continue
        masked = recipient.hide(hidden)
        require(masked.values.where(~hidden).equals(recipient.values.where(~hidden))
                and masked.observed.equals(recipient_observed & ~hidden), 'UNMASKED_SOURCE_CELL_CHANGED')
        after = project(frozen, imputer, space, masked) * signs
        observed_after = original_obs.copy()
        observed_after.loc[:, names] &= ~hidden
        masked_support = support_metrics(observed_after, obs.applicability.loc[receivers], obs.domains)
        record = pd.DataFrame({'n_hidden': hidden.sum(axis=1)}, index=recipient.values.index)
        tracked = [('CLINICAL', ('balanced_support', 'CLINICAL')), ('ALL', ('observation', 'ALL')),
                   *[(domain, ('support_nonstructural', domain)) for domain in sorted(COVERAGE_DOMAINS)]]
        for domain, key in tracked:
            record[f'support_before_{domain}'] = support.loc[receivers, key]
            record[f'support_after_{domain}'] = masked_support[key]
            record[f'delta_support_{domain}'] = record[f'support_after_{domain}'] - record[f'support_before_{domain}']
        for geometry, dims in [('lens_2d', slice(2)), ('embedding_retained', slice(None))]:
            distances = [fixed_distances(x[:, dims], center[dims], node_centers[:, dims], c0_center[dims])
                         for x in (before, after)]
            for key, prior in distances[0].items():
                changed = distances[1][key]
                record[f'before_{geometry}_{key}'] = prior
                record[f'after_{geometry}_{key}'] = changed
                record[f'delta_{geometry}_{key}'] = changed - prior
        if artifacts is not None:
            record['pattern_id'] = pattern_id
            for i, component in enumerate(coordinates):
                record[f'before_{component}'] = before[:, i]
                record[f'after_{component}'] = after[:, i]
        records.append(record.loc[effective])
    log.add('B', 'effective perturbations', n_no_effective_mask=no_hidden,
            n_pairs=len(receivers)*len(sampled), n_effective_pairs=len(receivers)*len(sampled)-no_hidden)
    require(records, 'NO_EFFECTIVE_MASKS')
    pairs = pd.concat(records)
    patient_summary = pairs.groupby(level=0).median()
    require(len(patient_summary) >= MIN_RECEIVERS, 'INSUFFICIENT_RECEIVERS_WITH_EFFECTIVE_MASKS')
    for metric in patient_summary:
        if metric == 'pattern_id' or metric.startswith(('before_PC', 'after_PC')):
            continue
        values = patient_summary[metric].dropna()
        raw_pairs = pairs[metric].dropna()
        delta = metric.startswith('delta_')
        log.add('B', 'patient-level median across masks', metric=metric, **description(values),
                n_pairs=len(raw_pairs), p_patients_negative=values.lt(0).mean() if delta else np.nan,
                p_pairs_negative=raw_pairs.lt(0).mean() if delta else np.nan)
    if artifacts is not None:
        artifacts.update(pairs=pairs, components=coordinates, center=center, c0_center=c0_center,
                         c0_node_centers=node_centers, units='Frozen PCA score units')
    return patient_summary


def recovery_rows(log, label, reference, candidates, retained, recovered_coverage):
    restricted = {i: block & retained for i, block in reference.items()}
    matches, local_maxima = align_communities(restricted, candidates)
    for i in (0, 2):
        group = restricted[i]
        match = matches.get(i)
        candidate = candidates[match] if match is not None else set()
        overlap = len(group & candidate)
        score = jaccard(group, candidate) if match is not None else np.nan
        log.add('C', 'community match', cohort=label, community=i,
                status='NOT_ESTIMABLE' if len(group) < MIN_REFERENCE else
                       'RECOVERED' if score >= MATCH_THRESHOLD else 'NOT_RECOVERED',
                n_original=len(reference[i]), n_reference_retained=len(group), candidate=match,
                n_candidate=len(candidate) if match is not None else np.nan, n_intersection=overlap,
                jaccard=score, local_max_jaccard=local_maxima.get(i, np.nan),
                retained_fraction=overlap/len(group) if group else np.nan,
                original_fraction=overlap/len(reference[i]), n_covered=recovered_coverage,
                coverage=recovered_coverage/len(retained), n_communities=len(candidates))


def subset_counts(log, score, retained, ref, label, threshold=None):
    n_c0 = len(retained & ref.communities[0])
    log.add('C', 'retained cohort', cohort=label, threshold=threshold, n_retained=len(retained), n_c0=n_c0,
            n_non_c0=len(retained)-n_c0, n_excluded=len(score)-len(retained), n_missing_score=int(score.isna().sum()),
            n_c0_excluded=len(ref.communities[0])-n_c0, **description(score.loc[sorted(retained)]))


def subset_mapper(log, frozen, ref, retained, label, *, artifacts=None):
    require(len(retained) >= max(MIN_REFERENCE, frozen.config['mapper']['min_samples']),
            'TOO_FEW_PATIENTS_FOR_FROZEN_I0_PCA_MAPPER')
    bundle = frozen.bundle.slice(frozen.bundle.values.index[frozen.bundle.values.index.isin(retained)])
    support = bundle.support()
    settings = frozen.protocol.settings
    no_observations = int(support.n_observed.eq(0).sum())
    low_support = int((support.n_observed.lt(settings['min_observations'])
                       | ~support.observed_fraction.ge(settings['min_fraction'])).sum())
    log.add('C', 'subset feature support', cohort=label, n_features_without_observations=no_observations,
            n_features_below_original_support=low_support, n_source_features=len(support),
            n_constant_sources=int(support.n_levels.eq(1).sum()))
    require(not no_observations, 'FROZEN_FEATURE_WITHOUT_SUBSET_OBSERVATIONS')
    require(not low_support, 'FROZEN_FEATURE_BELOW_ORIGINAL_SUPPORT')
    try:
        _, space = fit_r0(frozen, bundle, frozen.protocol.seed)
    except (legacy.BlockNotEstimable, np.linalg.LinAlgError) as exc:
        raise NotEstimable('INSUFFICIENT_VARIATION_FOR_FROZEN_PCA') from exc
    except ValueError as exc:
        if str(exc).startswith('S3 PCA could not reach'):
            raise NotEstimable('FROZEN_PCA_VARIANCE_TARGET_NOT_REACHED') from exc
        raise
    require(np.ptp(space.lens, axis=0).max() > 0, 'DEGENERATE_SUBSET_MAPPER_LENS')
    settings = frozen.config['mapper']
    try:
        eps = legacy.CANON.eps_kdist(space.cluster, settings['eps_k_neighbors'], settings['eps_percentile'])
    except ValueError as exc:
        raise NotEstimable('DEGENERATE_SUBSET_MAPPER_DISTANCE') from exc
    mapped = analyze(space, frozen.config)
    ids = bundle.values.index
    candidates = {i: set(ids[sorted(block)]) for i, block in enumerate(mapped['community_sets'])}
    log.add('C', 'fitted Mapper', cohort=label, status='PASS', n_encoded_features=len(space.features),
            n_constant_encoded=int(space.raw.nunique().le(1).sum()), n_components=space.cluster.shape[1],
            explained_variance=float(space.legacy_rep.pca.explained_variance_ratio_.sum()), dbscan_epsilon=eps,
            n_covered=int(mapped['covered'].sum()), n_communities=len(candidates),
            n_supported_communities=int(mapped['supported'].sum()))
    recovery_rows(log, label, ref.communities, candidates, retained, int(mapped['covered'].sum()))
    if artifacts is not None:
        artifacts.update(ids=ids, lens=space.lens, mapped=mapped)


class Results:
    def __init__(self):
        self.rows = []

    def add(self, experiment, section, **fields):
        row = dict(experiment=experiment, section=section, **fields)
        self.rows.append(row)
        return row

    def select(self, experiment, section):
        return [row for row in self.rows if row['experiment'] == experiment and row['section'] == section]

    def check(self, experiment, section, run, *, not_estimable='NOT_ESTIMABLE', **fields):
        try:
            return run()
        except NotEstimable as exc:
            self.add(experiment, section, status=not_estimable, reason=str(exc), **fields)
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError, np.linalg.LinAlgError) as exc:
            # Parser and model exceptions can echo clinical values. Record only their type.
            self.add(experiment, section, status='FAILED', reason=type(exc).__name__, **fields)
        return None


def draw_figures(log, folder, support, groups, lens_distances, projection):
    import matplotlib.pyplot as plt

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(folder / filename, dpi=150, bbox_inches='tight')
        plt.close(fig)

    if support is not None and groups:
        left, right = groups['C0 vs all non-C0']
        labels = ['ALL', *DOMAIN_SIZES]
        short_labels = ['All', 'Systemic labs', 'Immunology', 'Symptoms / QoL',
                        'Glandular', 'Imaging', 'Histopathology', 'Demography']
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for offset, name, group in [(-.2, 'C0', left), (.2, 'Non-C0', right)]:
            y = [100*support.loc[sorted(group), ('missingness', domain)].mean() for domain in labels]
            ax.bar(x+offset, y, .4, label=f'{name} (n={len(group)})')
        ax.set(xticks=x, xticklabels=short_labels, ylabel='Mean missingness (% of original variables)',
               title='A · Baseline missingness by domain and group')
        ax.tick_params(axis='x', labelrotation=25)
        ax.legend(frameon=False)
        save(fig, FIGURES[0])

        if lens_distances is not None:
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            for name, group in [('C0', left), ('Non-C0', right)]:
                ids = sorted(group)
                ax.scatter(100*support.loc[ids, ('balanced_support', 'CLINICAL')], lens_distances.loc[ids],
                           s=18, alpha=.6, label=f'{name} (n={len(group)})')
            ax.set(xlabel='Balanced clinical information support (%)',
                   ylabel='Distance to the frozen PC1–PC2 center', title='A · Support and lens centrality')
            ax.legend(frameon=False)
            save(fig, FIGURES[1])

    if projection is not None:
        fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
        x = 100*projection.delta_support_CLINICAL
        for row, (geometry, title) in enumerate([('lens_2d', 'PC1–PC2'), ('embedding_retained', 'Retained PCA')]):
            for col, (metric, target) in enumerate([('center', 'center'), ('C0_nearest_node', 'nearest C0 node centroid')]):
                ax = axes[row, col]
                ax.scatter(x, projection[f'delta_{geometry}_{metric}'], s=24, alpha=.7)
                ax.axhline(0, color='0.5', linewidth=.8)
                ax.set_title(f'{title} · {target}')
                ax.set_ylabel('Distance after − before')
                if row == 1:
                    ax.set_xlabel('Support after − before (pp)')
        fig.suptitle(f'B · Frozen projection after artificial masking (n={len(projection)} patient medians)')
        save(fig, FIGURES[2])

    retained = log.select('C', 'retained cohort')
    if retained:
        matches = {row['cohort']: row for row in log.select('C', 'community match') if row['community'] == 0}
        x = np.arange(len(retained))
        labels = [row['cohort'] for row in retained]
        c0 = [row['n_c0'] for row in retained]
        non_c0 = [row['n_non_c0'] for row in retained]
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        axes[0].bar(x, c0, label='Original C0')
        axes[0].bar(x, non_c0, bottom=c0, label='Original non-C0')
        axes[0].set(ylabel='Patients retained', xticks=x, xticklabels=labels)
        axes[0].legend(frameon=False)
        axes[1].axhline(MATCH_THRESHOLD, color='0.5', linestyle='--', label='Recovery threshold')
        for i, label in enumerate(labels):
            row = matches.get(label, {})
            if np.isfinite(row.get('jaccard', np.nan)):
                axes[1].scatter(i, row['jaccard'])
            else:
                status = row.get('status', 'NOT_ESTIMABLE')
                axes[1].annotate('No match' if status == 'NOT_RECOVERED' else 'Not estimable', (i, .1), ha='center', fontsize=8)
        axes[1].set(ylabel='Jaccard vs restricted original C0', ylim=(0, 1.05), xticks=x, xticklabels=labels)
        axes[1].legend(frameon=False)
        fig.suptitle('C · I0 / R0 / NATIVE sensitivity by clinical support threshold')
        save(fig, FIGURES[3])


def number(value, decimals=3):
    if pd.isna(value):
        return '—'
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        if np.isinf(value):
            return '+∞' if value > 0 else '−∞'
        if 0 < abs(value) < 10**(-decimals):
            return f'{value:.2e}'
        return f'{value:.{decimals}f}'
    return str(value)


def table(headers, rows):
    if not rows:
        return ['No estimable rows.']
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
            *['| ' + ' | '.join(number(x).replace('|', '/') for x in row) + ' |' for row in rows]]


def select_table(log, experiment, section, fields, *, only=lambda row: True):
    return table([label for label, _ in fields],
                 [tuple(row.get(key) for _, key in fields) for row in log.select(experiment, section) if only(row)])


def interpretation(log):
    a_rows = log.select('A', 'prespecified SMD rule')
    a = a_rows[0]['status'] if a_rows else 'NOT_ESTIMABLE'
    smds = {row['domain']: row['smd'] for row in log.select('A', 'contrast')
            if row['contrast'] == 'C0 vs all non-C0' and row['metric'] == 'missingness'}
    excess_missingness = (smds.get('ALL', np.nan) >= .20
                          or sum(smds.get(domain, np.nan) >= .20 for domain in PRIORITY_DOMAINS) >= 2)
    b = {row['metric']: row['median'] for row in log.select('B', 'patient-level median across masks')}
    c = [row for row in log.select('C', 'community match') if row['cohort'] != 'ALL' and row['community'] == 0]
    center_deltas = [b.get(f'delta_{space}_center', np.nan) for space in ('lens_2d', 'embedding_retained')]
    node_deltas = [b.get(f'delta_{space}_C0_nearest_node', np.nan) for space in ('lens_2d', 'embedding_retained')]
    recovered = any(row['status'] == 'RECOVERED' for row in c)
    evaluable = [row for row in c if row['status'] != 'NOT_ESTIMABLE']
    c_evaluation = (len(evaluable) == 2
                    and all(row['n_reference_retained'] >= MIN_CANDIDATE for row in evaluable))

    if a == 'NOT_ESTIMABLE' or not b or not evaluable:
        conclusion = 'The available experiments provide insufficient evidence to resolve the information-support hypothesis.'
    elif a == 'NO_MATERIAL_IMBALANCE' and all(delta >= 0 for delta in center_deltas) and recovered:
        conclusion = 'The prespecified imbalance was absent, median masked projections did not move toward the center in either space, and C0 was recovered in a high-support subset. These findings support exploratory characterization in Graph03, with residual availability bias still possible.'
    elif a == 'MATERIAL' and all(delta < 0 for delta in center_deltas) and recovered:
        conclusion = 'Availability meets the prespecified threshold for a principal limitation. Masked projections became more central in both spaces and C0 was recovered in a high-support subset, consistent with a mixture of clinical structure and information availability.'
    elif a == 'MATERIAL' and excess_missingness and all(delta < 0 for delta in node_deltas) and c_evaluation and not recovered:
        conclusion = 'Greater global missingness in C0, movement toward C0 after masking, and failure to recover C0 at either support threshold point to sensitivity to reconstruction and availability. Present C0 as exploratory.'
    else:
        conclusion = 'Report the diagnostics separately. The observed directions and the high-support comparisons do not resolve the relationship between clinical structure and information availability.'
        if a == 'MATERIAL':
            conclusion += ' Availability meets the prespecified threshold for a principal limitation.'
    return conclusion


def report(path, log, release, release_path):
    manifest = release.manifest if release is not None else {}
    config = log.select('reference', 'frozen fit configuration')
    verified = ', '.join(sorted(release.verified)) if release and release.verified else 'none'
    unhashed = ', '.join(sorted(release.unhashed)) if release and release.unhashed else 'none'
    statuses = [row for row in log.rows if row.get('reason') or row['section'] == 'experiment']
    lines = [
        '# Graph02 information support sensitivity', '',
        f'Frozen release folder `{release_path.relative_to(ROOT) if release_path.is_relative_to(ROOT) else RELEASE_ID}`.',
        f'Manifest run ID `{manifest.get("run_id", "unavailable")}`. Generation commit `{SOURCE_COMMIT}`.',
        f'Source seed `{manifest.get("seed", "unavailable")}`. Implementation commit `{git_commit()}`.',
        f'Reconstruction configuration SHA-256 `{manifest.get("config_sha256", "unavailable")}`.',
        f'Pipeline configuration SHA-256 `{release.compatibility.get("config_sha256", "unavailable") if release else "unavailable"}`.',
        f'Inputs with verified SHA-256 checksums include {verified}.',
        f'Inputs read without a declared checksum include {unhashed}.',
        'Frozen release dependencies are ' + json.dumps(manifest.get('dependencies', {}), sort_keys=True) + '.',
        'Execution dependencies are ' + json.dumps(dependency_versions(), sort_keys=True) + '.',
        '', '## Frozen reference and Graph03 compatibility', '',
        *select_table(log, 'reference', 'experiment identity', [('Experiment ID', 'experiment_id'),
                      ('Feature set ID', 'feature_set_id'), ('Representation', 'representation'),
                      ('Imputer', 'method'), ('Panel', 'panel'), ('Draw', 'draw')]), '',
        *select_table(log, 'reference', 'cohort', [('Eligible', 'n_eligible'), ('C0', 'n_c0'), ('Non-C0', 'n_non_c0'),
                      ('Covered', 'n_covered'), ('Uncovered', 'n_uncovered')]), '',
        *select_table(log, 'reference', 'community_size', [('Community', 'community'), ('Node-union size', 'n')]), '',
        *select_table(log, 'reference', 'hard assignments', [('Valid hard', 'n_hard'), ('Hard C0', 'n_hard_c0'),
                      ('Covered without valid hard', 'n_covered_without_hard'), ('C0 union with valid hard', 'n_c0_with_any_hard')]), '',
        *select_table(log, 'reference', 'I3 match', [('Draw', 'draw'), ('Experiment ID', 'experiment_id'),
                      ('Matched ID', 'community'), ('Candidate size', 'n'), ('Intersection', 'intersection'), ('Jaccard', 'jaccard')]), '',
        *select_table(log, 'reference', 'C0 core and periphery', [('All-draw core', 'n_core'), ('Periphery', 'n_peripheral')]), '',
        *select_table(log, 'reference', 'Graph03 node-union equivalence', [('Historical contract', 'status'),
                      ('Historical communities', 'n_communities'), ('Frozen communities', 'n_reference_communities')]),
        '', 'Graph03 should use the explicitly frozen R0/I0/NATIVE node union for C0 vs non-C0, '
        'with covered and hard-assignment sensitivities and C2 as secondary. An unequal historical contract requires '
        'an explicit reader change before those comparisons.', '',
    ]
    if config:
        omitted = {'experiment', 'section'}
        entries = [(key, value) for key, value in config[0].items() if key not in omitted]
        lines.extend(['Frozen configuration used for the fit', '', *table(['Setting', 'Value'], entries), ''])

    key_contrasts = [row for row in log.select('A', 'contrast')
                     if row['metric'] in {'baseline_reassigned', 'balanced_support', 'balanced_support_raw',
                                          'R0_weighted_support', 'R0_source_missingness', 'distance_to_reference_center'}
                     or row['metric'] == 'missingness']
    lines.extend(['## A · Availability and centrality', '',
                  'C0 is the union of its Mapper nodes. Hard C0 is compared with other valid hard assignments. '
                  'The main comparator includes uncovered patients. The balanced score averages the six clinical domains '
                  'with nonzero denominators, counting unknown applicability and missed collection opportunities in the '
                  'denominator and excluding structural inapplicability. The raw balanced score uses fixed domain denominators.',
                  'Weighted R0 support sums (construct multiplier / family first singular value)² across encoded '
                  'columns of each source, after robust scaling, and divides weighted observed support by weighted nonstructural support.',
                  '', *select_table(log, 'A', 'panel availability', [('Domain', 'domain'), ('Original features', 'n_source_features'),
                                   ('Raw missingness', 'mean'), ('Structural inapplicability', 'structural_fraction'),
                                   ('Unknown applicability', 'unknown_fraction')]), '',
                  *select_table(log, 'A', 'R0 panel counts', [('Global original features', 'n_global_source_features'),
                                ('Effective R0 original features', 'n_source_features'), ('R0 encoded features', 'n_encoded_features')]),
                  '', *select_table(log, 'A', 'prespecified SMD rule', [('Rule outcome', 'status'),
                                   ('Material priority domains', 'n_material_priority_domains'),
                                   ('Estimable priority domains', 'n_estimable_priority_domains')]), '',
                  'Signed SMD uses the two sample SDs with equal weight. Missingness is materially imbalanced if its '
                  'absolute global SMD reaches 0.20 or at least two of imaging, immunology and symptoms/QoL reach 0.20. '
                  'Constant separation has infinite signed SMD. A positive missingness SMD means more missingness in C0.',
                  '', *table(['Contrast', 'Metric', 'Domain / space', 'n left / N', 'n right / N',
                              'Left mean ± SD', 'Right mean ± SD', 'Left median [IQR]', 'Right median [IQR]', 'Δ pp', 'SMD'], [
                      (r['contrast'], r['metric'], r['domain'], f"{r['left_n']}/{r['n_left_total']}",
                       f"{r['right_n']}/{r['n_right_total']}",
                       f"{number(r['left_mean'])} ± {number(r['left_sd'])}", f"{number(r['right_mean'])} ± {number(r['right_sd'])}",
                       f"{number(r['left_median'])} [{number(r['left_iqr'])}]",
                       f"{number(r['right_median'])} [{number(r['right_iqr'])}]", r['difference_pp'], r['smd']) for r in key_contrasts]),
                  '', *table(['Contrast', 'Reassigned left', 'Reassigned right', 'Δ pp'], [
                      (r['contrast'], f"{r['left_reassigned']}/{r['left_n']}",
                       f"{r['right_reassigned']}/{r['right_n']}", r['difference_pp'])
                      for r in key_contrasts if r['metric'] == 'baseline_reassigned']),
                  '', *select_table(log, 'A', 'Spearman', [('Space', 'geometry'), ('Metric', 'metric'), ('Domain', 'domain'),
                                   ('n', 'n'), ('ρ', 'rho')]), '',
                  'The aggregate CSV includes observation, structural inapplicability, unknown applicability and '
                  'nonstructural support by domain, including counts and evaluable denominators. A negative correlation '
                  'between missingness and distance is consistent with centralization.',
                  '', '## B · Artificial masking with frozen projection', '',
                  *select_table(log, 'B', 'reference replay', [('Status', 'status'), ('n', 'n'), ('PC1 sign', 'pc1_sign'),
                                ('PC2 sign', 'pc2_sign'), ('Maximum absolute error', 'max_abs_error'),
                                ('Relative tolerance', 'rtol'), ('Absolute tolerance', 'atol'),
                                ('Retained PCs', 'n_components'), ('Explained variance', 'explained_variance'),
                                ('Full-space reference', 'full_geometry')]), '',
                  *select_table(log, 'B', 'sampling', [('Receivers', 'n_receivers'), ('Available patterns', 'n_available_patterns'),
                                ('Sampled patterns', 'n_sampled_patterns'), ('Seed', 'seed')]), '',
                  *select_table(log, 'B', 'effective perturbations', [('Total pairs', 'n_pairs'),
                                ('Effectively masked pairs', 'n_effective_pairs'), ('No effective mask', 'n_no_effective_mask')]), '',
                  *select_table(log, 'B', 'patient-level median across masks', [('Metric', 'metric'), ('Patients', 'n'),
                                ('Median', 'median'), ('Q1', 'q1'), ('Q3', 'q3'), ('Patients with negative Δ', 'p_patients_negative'),
                                ('Pairs with negative Δ (descriptive)', 'p_pairs_negative')],
                                only=lambda r: r['metric'].startswith('delta_') or r['metric'] == 'n_hidden'), '',
                  'Recipients were covered non-C0 patients with support ≥0.80. Up to 20 real missingness patterns '
                  'came from patients with support <0.80, sampled without replacement and without conditioning on C0. '
                  'The projection reuses the fitted I0, scaling, weighting and PCA. Center and C0 centroids remain '
                  'fixed. A negative distance change indicates movement toward a target. These distances do not assign '
                  'community membership or identify the real missingness mechanism.',
                  '', '## C · High-support topology', '',
                  *select_table(log, 'C', 'retained cohort', [('Cohort', 'cohort'), ('Threshold', 'threshold'),
                                ('Retained', 'n_retained'), ('C0', 'n_c0'), ('Non-C0', 'n_non_c0'), ('Excluded', 'n_excluded'),
                                ('Score NA', 'n_missing_score'), ('Median support', 'median'), ('Q1', 'q1'), ('Q3', 'q3')]), '',
                  *select_table(log, 'C', 'community match', [('Cohort', 'cohort'), ('Community', 'community'),
                                ('Status', 'status'), ('Original n', 'n_original'), ('Restricted n', 'n_reference_retained'),
                                ('Candidate ID', 'candidate'), ('Candidate n', 'n_candidate'), ('Intersection', 'n_intersection'),
                                ('Jaccard', 'jaccard'), ('Max local Jaccard', 'local_max_jaccard'),
                                ('Retention / restricted', 'retained_fraction'), ('Retention / original', 'original_fraction'),
                                ('Covered n', 'n_covered'), ('Coverage', 'coverage'), ('Communities', 'n_communities')]), '',
                  *select_table(log, 'C', 'fitted Mapper', [('Cohort', 'cohort'), ('Constant encoded columns', 'n_constant_encoded'),
                                ('Retained PCs', 'n_components'), ('Explained variance', 'explained_variance'),
                                ('DBSCAN ε', 'dbscan_epsilon'), ('Supported communities', 'n_supported_communities')]), '',
                  'The fit preserves sources, categories, settings and the release seed. I0, scaling, family '
                  'normalization, PCA and DBSCAN ε follow the original fitting rules within each subset. Hungarian '
                  'matching uses candidates with ≥8 patients and restricted references with ≥3. Jaccard ≥0.50 marks '
                  'exploratory recovery. With few retained C0 patients, a failure to recover is inconclusive. Restriction '
                  'also changes clinical composition, density, geometry and sample size.',
                  '', '## Interpretation and decision', '',
                  interpretation(log),
                  'Retain the frozen C0 for exploratory longitudinal characterization. The SMD rule, artificial masking '
                  'and subset refits address different questions and are not combined into a significance test.',
                  '', '## Execution status and elapsed time', '',
                  *table(['Experiment', 'Section', 'Cohort', 'Status', 'Reason', 'Seconds', 'New Mapper graphs'],
                         [(r['experiment'], r['section'], r.get('cohort'), r.get('status'), r.get('reason'),
                           r.get('seconds'), r.get('n_new_graphs'))
                          for r in statuses]), ''])
    path.write_text('\n'.join(lines))


def run(release_path=RELEASE, output=OUTPUT):
    """Run only this sensitivity. Path arguments support isolated verification."""
    release_path = release_path.resolve()
    output = output.resolve()
    figures = output / 'figures'
    require(not output.is_relative_to(release_path) and not release_path.is_relative_to(output)
            and not figures.is_symlink(),
            'SENSITIVITY_OUTPUT_MUST_BE_OUTSIDE_FROZEN_RELEASE')
    log = Results()
    release = log.check('reference', 'release identity', lambda: Release(release_path))
    ref = log.check('reference', 'node unions', lambda: reference_topology(release)) if release else None
    if ref is not None:
        log.add('reference', 'experiment identity', experiment_id=ref.row.experiment_id,
                feature_set_id=ref.row.feature_set_id, representation='R0', method='I0', panel='NATIVE',
                draw=0, seed=release.manifest['seed'])

    def owned(kind, name):
        return name in (FIGURES if kind == 'figures' else (SUMMARY, RESULTS))

    started = monotonic()
    obs = log.check('A', 'observation inputs', lambda: observation(release)) if release else None
    groups, support, lens, lens_distances, selection, selected = {}, None, None, None, None, None
    reassignment, hard, core = None, None, None
    if obs is not None and ref is not None:
        groups = log.check('A', 'analysis populations', lambda: populations(ref, obs.observed.index, log)) or {}
    if groups:
        patients = obs.observed.index
        core = log.check('reference', 'I3 alternatives and C0 core', lambda: check_alternatives(ref, patients, log))
        if core and core != ref.communities[0]:
            groups['C0 core vs periphery'] = (core, ref.communities[0] - core)
        hard = log.check('A', 'hard comparison', lambda: hard_populations(release, ref, patients, log))
        if hard is not None:
            groups['Hard C0 vs hard non-C0'] = hard
        log.check('reference', 'historical Graph03 contract', lambda: graph03_contract(release, ref, patients, log))
        reassignment = log.check('A', 'baseline reassignment', lambda: baseline_reassignment(release, patients))
        if reassignment is not None:
            flags, selection = reassignment
            compare(log, 'baseline_reassigned', 'ALL', flags.astype(float), groups, rate=True)
        support = support_metrics(obs.observed, obs.applicability, obs.domains)
        for domain, size in {'ALL': sum(DOMAIN_SIZES.values()), **DOMAIN_SIZES}.items():
            log.add('A', 'panel availability', domain=domain, n_source_features=size,
                    n=len(support), mean=support['missingness', domain].mean(),
                    structural_fraction=support['structural', domain].mean(),
                    unknown_fraction=support['unknown_applicability', domain].mean())
        availability_audit(log, support, groups)
        selected = log.check('reference', 'effective R0 panel', lambda: panel_features(obs, ref))
        if selected is not None:
            panel, encoded = selected
            log.add('A', 'R0 panel counts', n_source_features=len(panel), n_encoded_features=len(encoded),
                    n_global_source_features=obs.observed.shape[1])
            compare(log, 'R0_source_missingness', 'R0', 1-obs.observed[panel.index].mean(axis=1), groups, rate=True)
        lens = log.check('A', 'reference lens', lambda: reference_lens(release, ref, patients))
        if lens is not None:
            lens_distances = pd.Series(np.linalg.norm(lens - lens.mean(), axis=1), index=lens.index)
            centrality(log, support, lens_distances, groups, 'lens_2d')
    a_seconds = monotonic() - started
    a_status = 'PASS' if all(item is not None for item in (support, reassignment, hard, lens, core, selected)) else 'PARTIAL'
    if support is None:
        a_status = 'NOT_ESTIMABLE'
    log.add('A', 'experiment', status=a_status, seconds=a_seconds,
            reason='FROZEN_TOPOLOGY_OR_OBSERVATION_UNAVAILABLE' if support is None else '')

    started = monotonic()
    frozen = None
    if selected is not None:
        frozen = log.check('reference', 'frozen baseline and model inputs',
                           lambda: frozen_panel(release, obs, ref, *selected, selection, log))
    fit = None
    if frozen is not None and lens is not None:
        fit = log.check('B', 'replay checks', lambda: replay(frozen, ref, lens, log),
                        not_estimable='NOT_ESTIMABLE_REFERENCE_REPLAY')
    projection = None
    if fit is not None:
        audit_start = monotonic()
        _, space, _, original = fit
        distances = pd.Series(np.linalg.norm(original - original.mean(axis=0), axis=1), index=frozen.bundle.values.index)
        centrality(log, support, distances, groups, 'embedding_retained')
        weighted_audit(log, frozen, space, obs, groups)
        a_supplement_seconds = monotonic() - audit_start
        projection = log.check('B', 'artificial masking', lambda: projection_experiment(log, frozen, fit, ref, obs, support))
    else:
        a_supplement_seconds = 0.
        log.add('A', 'retained-space centrality and R0 weighting', status='NOT_ESTIMABLE', reason='R0_REPLAY_UNAVAILABLE')
    log.select('A', 'experiment')[0]['seconds'] += a_supplement_seconds
    b_status = ('NOT_ESTIMABLE_REFERENCE_REPLAY' if fit is None else
                'NOT_ESTIMABLE' if projection is None else 'PASS')
    log.add('B', 'experiment', status=b_status, seconds=monotonic()-started-a_supplement_seconds,
            reason='FROZEN_MODEL_OR_LENS_UNAVAILABLE_OR_UNVERIFIED' if fit is None else '')

    started = monotonic()
    if support is not None:
        score = support['balanced_support', 'CLINICAL']
        patients = set(score.index)
        subset_counts(log, score, patients, ref, 'ALL')
        recovery_rows(log, 'ALL', ref.communities, ref.communities, patients, len(ref.covered))
        for label, threshold in [('SUPPORT70', .70), ('SUPPORT80', .80)]:
            retained = set(score.index[score.notna() & score.ge(threshold)])
            subset_counts(log, score, retained, ref, label, threshold)
            if frozen is not None:
                log.check('C', 'subset fit', lambda: subset_mapper(log, frozen, ref, retained, label), cohort=label)
            else:
                log.add('C', 'subset fit', cohort=label, status='NOT_ESTIMABLE', reason='FROZEN_MODEL_INPUTS_UNAVAILABLE')
    fitted = len(log.select('C', 'fitted Mapper'))
    log.add('C', 'experiment', status={0: 'NOT_ESTIMABLE', 1: 'PARTIAL', 2: 'PASS'}[fitted],
            n_new_graphs=fitted, seconds=monotonic()-started,
            reason='FROZEN_TOPOLOGY_OR_OBSERVATION_UNAVAILABLE' if support is None else '')

    with stage_outputs({'report': output, 'figures': figures}, owned,
                       failure=('report', '02_information_support_failure.json'), completion=output/SUMMARY) as staging:
        draw_figures(log, staging['figures'], support, groups, lens_distances, projection)
        report(staging['report']/SUMMARY, log, release, release_path)
        save_table(staging['report']/RESULTS, log.rows)
    return log


def main():
    matplotlib.use('Agg')
    with threadpool_limits(limits=1):
        log = run()
    for row in log.rows:
        if row['section'] == 'experiment':
            print(f"{row['experiment']} {row['status']} ({row['seconds']:.2f} s)")
    print(f"Graph02 information support summary: {OUTPUT / SUMMARY}")
    return int(any(row.get('status') == 'FAILED' for row in log.rows))


if __name__ == '__main__':
    sys.exit(main())
