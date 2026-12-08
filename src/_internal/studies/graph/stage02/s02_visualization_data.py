"""Read and validate frozen Mapper evidence without running reconstruction."""

from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location

from src.studies.graph._pipeline import GRAPH
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pandas as pd

from src.studies.graph._baseline_preparation import _flag
from src.studies.graph._pipeline import digest
from .s02_reconstruction_data import fingerprint
from .s02_reconstruction_evaluation import valid_membership
from .s02_resampling import match_sets


def load_information_support():
    name = 'src.studies.graph._graph02_information_support'
    if name not in sys.modules:
        path = GRAPH / '02_graph_information_support.py'
        spec = spec_from_file_location(name, path)
        module = module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


audit = load_information_support()
FEATURE_SET = 'e80eec372d9682b1004cc01ea6665c3ac53791d4db1079a38422221f4b2784db'
REFERENCE_SEED = 20261130
AUDIT_COMMIT = '6b25f3419c7850985eb7e1ef8aaea2fa9dd7ef01'
REPRESENTATIONS = dict(R0='Family-balanced PCA', R1='Laboratory-balanced PCA', R2='Hierarchical MFA',
                       R3='Gower + metric MDS lens', R4='FAMD')
METHODS = dict(I0='Median/mode', I1='MICE-PMM', I2='Low-rank + ABB', I3='MissForest',
               I4='Mixed KNN', I5='Native factorial', I6='Marginal ABB hot deck')
SUBSETS = {'SUPPORT70': (.70, 107, 87, 5, 5, .833, .094),
           'SUPPORT80': (.80, 88, 71, 4, 4, .802, .093)}
ERRORS = (OSError, ValueError, TypeError, LookupError, ArithmeticError, RuntimeError, AttributeError)
TOPOLOGY = ('attempts', 'nodes', 'edges', 'lens', 'membership')
TOPOLOGY_FILES = tuple(audit.TABLES.get(k) or audit.PARQUETS[k] for k in TOPOLOGY)


def safe_reason(exc):
    # Exceptions from readers or models can include raw values.
    return str(exc) if isinstance(exc, audit.NotEstimable) else type(exc).__name__


def select_experiment(attempts, representation, method, panel, draw):
    query = attempts.kind.eq('values') & attempts.representation.eq(representation)
    query &= attempts.method.eq(method) & attempts.panel.eq(panel) & attempts.draw.eq(draw)
    rows = attempts.loc[query]
    audit.require(len(rows) == 1, 'MISSING_OR_AMBIGUOUS_VALUES_EXPERIMENT')
    return rows.iloc[0]


@dataclass
class Topology:
    row: pd.Series
    nerve: nx.Graph
    lens: pd.DataFrame
    nodes: dict
    communities: dict
    hard: pd.Series
    cohort: str = 'ALL'

    @property
    def covered(self):
        return set().union(*self.communities.values())

    @property
    def title(self):
        r = self.row
        extra = f' · {self.cohort}' if self.cohort != 'ALL' else ''
        return f'{r.representation} / {r.method} / {r.panel} · draw {int(r.draw)}{extra}'

    @property
    def supported(self):
        return sum(len(members) >= audit.MIN_CANDIDATE for members in self.communities.values())


def validate_topology(row, lens, nodes, edges, membership, cohort='ALL'):
    audit.columns(lens, ['lens_1', 'lens_2'], ('patient_id',))
    lens = lens.set_index('patient_id')[['lens_1', 'lens_2']].sort_index()
    patients = set(lens.index)
    audit.require(len(patients) == int(row.n_processed) == int(row.n_eligible) and
                  np.isfinite(lens.to_numpy()).all(), 'INVALID_LENS_OR_COHORT')
    groups, node_members = audit.node_members(nodes) if len(nodes) else ({}, {})
    covered = set().union(*groups.values())
    audit.require(covered <= patients, 'NODE_PATIENTS_OUTSIDE_LENS')
    nerve = nx.Graph()
    nerve.add_nodes_from(sorted(node_members))
    audit.columns(edges, ['n_intersection', 'weight'], ('source_node', 'target_node'))
    for edge in edges.itertuples(index=False):
        a, b = edge.source_node, edge.target_node
        audit.require(a in node_members and b in node_members and a != b and not nerve.has_edge(a, b),
                      'INVALID_OR_DUPLICATE_MAPPER_EDGE')
        actual = len(node_members[a][1] & node_members[b][1])
        audit.require(actual > 0 and actual == edge.n_intersection and
                      np.isfinite(edge.weight) and edge.weight > 0, 'INVALID_MAPPER_EDGE_OVERLAP')
        nerve.add_edge(a, b, weight=float(edge.weight), n_intersection=actual)
    audit.columns(membership, ['hard'], ('patient_id', 'community_id'))
    audit.require(set(membership.patient_id) <= patients and
                  set(membership.community_id) <= groups.keys(), 'MEMBERSHIP_OUTSIDE_TOPOLOGY')
    hard = membership.loc[_flag(membership.hard, 'hard')]
    audit.columns(hard, [], ('patient_id',))
    for group, block in hard.groupby('community_id'):
        audit.require(len(groups[group]) >= audit.MIN_CANDIDATE and set(block.patient_id) <= groups[group],
                      'HARD_MEMBERSHIP_OUTSIDE_SUPPORTED_NODE_UNION')
    counts = dict(n_covered=len(covered), n_assigned=len(hard), n_nodes=len(nerve),
                  n_edges=nerve.number_of_edges(), n_components=nx.number_connected_components(nerve),
                  n_communities=len(groups))
    for field, count in counts.items():
        audit.require(field not in row or count == row[field], 'TOPOLOGY_COUNT_MISMATCH_' + field)
    return Topology(row, nerve, lens, node_members, groups, hard.set_index('patient_id').community_id, cohort)


class Screen:
    def __init__(self, release):
        self.release = release
        audit.require(release.manifest['seed'] == REFERENCE_SEED, 'FROZEN_RELEASE_SEED_MISMATCH')
        self.ref = audit.reference_topology(release)
        self.attempts = self.ref.attempts.loc[self.ref.attempts.kind.eq('values')]
        audit.columns(self.attempts, ['cohort_id'], ('experiment_id',))
        audit.require(self.ref.row.feature_set_id == FEATURE_SET, 'FROZEN_REFERENCE_FEATURE_SET_MISMATCH')
        self.tables = {'nodes': self.ref.all_nodes}
        self.reference = self.graph(self.ref.row)
        audit.require(len(self.reference.hard) == audit.N_HARD and len(self.reference.covered - set(self.reference.hard.index))
                      == 22 and len(self.reference.lens) - len(self.reference.covered) == 28,
                      'FROZEN_REFERENCE_ASSIGNMENT_COUNTS_MISMATCH')

    def graph(self, row):
        audit.require(row.status == 'PASS' and row.kind == 'values' and row.cohort_id == self.release.manifest['cohort_id'],
                      'EXPERIMENT_NOT_FROM_FROZEN_VALUES_COHORT')
        blocks = []
        for key in ('lens', 'nodes', 'edges', 'membership'):
            if key not in self.tables:
                self.tables[key] = self.release.read(audit.PARQUETS[key])
            frame = audit.columns(self.tables[key], ['experiment_id'])
            blocks.append(frame.loc[frame.experiment_id.eq(row.experiment_id)])
        topology = validate_topology(row, *blocks)
        if hasattr(self, 'reference'):
            audit.require(topology.lens.index.equals(self.reference.lens.index), 'SCREEN_PATIENT_COHORT_MISMATCH')
        return topology


def graph03_labels(release, reference):
    frame = audit.columns(release.read('02_graph_patient_membership.csv'),
                          ['patient_id', 'community_id', 'representation_id', 'community_membership'])
    frame = frame.loc[frame.representation_id.eq('R0')]
    frame = frame.loc[_flag(frame.community_membership, 'community_membership')]
    audit.columns(frame, [], ('patient_id', 'community_id'))
    groups = {int(key): set(block.patient_id) for key, block in frame.groupby('community_id')}
    audit.require(groups.keys() == reference.communities.keys(), 'GRAPH03_COMMUNITY_LABELS_MISMATCH')
    mapping = {}
    for label, members in reference.communities.items():
        equal = [historic for historic, group in groups.items() if members == group]
        audit.require(len(equal) == 1, 'GRAPH03_EXACT_MEMBERSHIP_MISMATCH')
        mapping[label] = equal[0]
    audit.require(len(set(mapping.values())) == len(groups), 'GRAPH03_AMBIGUOUS_LABEL_MAPPING')
    return [dict(screen_community=key, graph03_community=mapping[key], n_patients=len(reference.communities[key]))
            for key in sorted(mapping)]


def community_matches(reference, topology):
    patients = set(topology.lens.index)
    restricted = {key: value & patients for key, value in reference.communities.items()}
    candidates = topology.communities
    left = sorted(key for key, value in restricted.items() if len(value) >= audit.MIN_REFERENCE)
    right = sorted(key for key, value in candidates.items() if len(value) >= audit.MIN_CANDIDATE)
    pairs, _ = match_sets([restricted[key] for key in left], [candidates[key] for key in right])
    assigned = {(left[pair['reference']], right[pair['candidate']]) for pair in pairs}
    rows = []
    for label, source in sorted(restricted.items()):
        for local, candidate in sorted(candidates.items()):
            score = audit.jaccard(source, candidate)
            selected = (label, local) in assigned
            if len(source) < audit.MIN_REFERENCE or len(candidate) < audit.MIN_CANDIDATE:
                status = 'NOT_ESTIMABLE'
            elif selected:
                status = 'RECOVERED' if score >= audit.MATCH_THRESHOLD else 'BELOW_THRESHOLD'
            else:
                status = 'UNMATCHED'
            rows.append(dict(experiment_id=topology.row.experiment_id, reference_id=reference.row.experiment_id,
                             cohort=topology.cohort, reference=label, candidate=local, assigned=selected,
                             status=status, jaccard=score, n_original=len(reference.communities[label]),
                             n_reference=len(source), n_candidate=len(candidate),
                             n_intersection=len(source & candidate), n_union=len(source | candidate)))
    return pd.DataFrame(rows)


def recovered_labels(matches):
    return {int(row.candidate): int(row.reference) for row in matches.itertuples(index=False)
            if row.status == 'RECOVERED'}


def subset_topology(reference, label, artifacts):
    ids, mapped = artifacts['ids'], artifacts['mapped']
    lens = pd.DataFrame(artifacts['lens'], columns=['lens_1', 'lens_2']).assign(patient_id=list(ids))
    node_labels = {node: c for c, group in enumerate(mapped['communities']) for node in group}
    nodes = pd.DataFrame([(node, ids[i], len(members), node_labels[node])
                          for node, members in mapped['nodes'].items() for i in sorted(members)],
                         columns=['node_id', 'patient_id', 'node_support', 'community_id'])
    edges = pd.DataFrame([(a, b, data['weight'], len(mapped['nodes'][a] & mapped['nodes'][b]))
                          for a, b, data in mapped['nerve'].edges(data=True)],
                         columns=['source_node', 'target_node', 'weight', 'n_intersection'])
    hard, _, _ = valid_membership(mapped)
    membership = pd.DataFrame([(ids[i], int(hard[i]), True) for i in np.flatnonzero(np.isfinite(hard))],
                              columns=['patient_id', 'community_id', 'hard'])
    row = reference.row.copy()
    for key, value in dict(experiment_id=fingerprint(reference.row.experiment_id, label)[:24],
                           n_processed=len(ids), n_eligible=len(ids), n_covered=int(mapped['covered'].sum()),
                           n_assigned=len(membership), n_nodes=len(mapped['nodes']), n_edges=len(edges),
                           n_communities=len(mapped['community_sets']), n_components=len(mapped['components'])).items():
        row[key] = value
    graph = validate_topology(row, lens, nodes, edges, membership, cohort=label)
    expected = {c: set(ids[sorted(members)]) for c, members in enumerate(mapped['community_sets'])}
    audit.require(graph.communities == expected and graph.covered == set(ids[mapped['covered']]) and
                  graph.supported == int(mapped['supported'].sum()), 'SUBSET_MAPPER_MEMBERSHIP_MISMATCH')
    return graph


class AuditResults:
    """The A/B/C report has no checksum manifest in the original run."""

    def __init__(self, folder, release=None):
        self.folder = folder
        summary_path, results_path = (folder / name for name in (audit.SUMMARY, audit.RESULTS))
        self.hashes = {}
        for path in (summary_path, results_path):
            audit.require(path.is_file(), 'MISSING_INPUT_' + path.name)
            self.hashes[path.name] = digest(path)
        summary = summary_path.read_text()
        # Require the report's provenance even when its underlying Parquets are unavailable.
        audit.require(all(token in summary for token in (audit.SOURCE_COMMIT, AUDIT_COMMIT, audit.RELEASE_ID)),
                      'INFORMATION_SUPPORT_REPORT_PROVENANCE_MISMATCH')
        self.rows = audit.columns(pd.read_csv(results_path, float_precision='round_trip'), ['experiment', 'section'])
        reference = self.one('reference', 'experiment identity')
        audit.require(reference.experiment_id == audit.EXPERIMENT_IDS['I0', 0] and
                      reference.feature_set_id == FEATURE_SET and reference.seed == REFERENCE_SEED,
                      'INFORMATION_SUPPORT_REFERENCE_MISMATCH')
        if release:
            audit.require(all(f'`{release.manifest[key]}`' in summary for key in ('run_id', 'config_sha256')),
                          'INFORMATION_SUPPORT_RELEASE_PROVENANCE_MISMATCH')

    def one(self, experiment, section, **filters):
        selected = self.rows.experiment.eq(experiment) & self.rows.section.eq(section)
        for key, value in filters.items():
            selected &= self.rows[key].eq(value)
        rows = self.rows.loc[selected]
        audit.require(len(rows) == 1, 'MISSING_OR_AMBIGUOUS_AUDIT_RESULT_' + section.upper().replace(' ', '_'))
        return rows.iloc[0]


def assert_values(observed, reference, fields, reason, *, atol=1e-10):
    audit.require(all(np.isclose(observed[key], reference[key], rtol=0, atol=atol, equal_nan=True)
                      for key in fields), reason)
