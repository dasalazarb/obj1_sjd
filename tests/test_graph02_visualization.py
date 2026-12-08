"""Small synthetic fixtures for Graph02's read-only visualization contracts."""

import importlib
import json
import stat

import numpy as np
import pandas as pd
import pytest

from src._internal.studies.graph.stage02 import s02_visualization_plots as plots
from src._internal.studies.graph.stage02.s02_visualization_catalog import Catalog, protected_output
from src._internal.studies.graph.stage02.s02_visualization_data import (
    audit, community_matches, graph03_labels, recovered_labels, select_experiment, validate_topology,
)

entry = importlib.import_module('src.studies.graph.02_graph_visualization')


@pytest.fixture
def topology_inputs():
    ids = [f'synthetic-{i:02d}' for i in range(17)]
    row = pd.Series(dict(experiment_id='test', representation='R0', method='I0', panel='NATIVE', draw=0,
                         n_eligible=17, n_processed=17, n_covered=15, n_assigned=2, n_nodes=3, n_edges=1,
                         n_components=2, n_communities=2))
    lens = pd.DataFrame(dict(patient_id=ids, lens_1=np.linspace(-1, 1, 17), lens_2=np.sin(np.arange(17))))
    nodes = pd.DataFrame([(node, patient, group, len(members))
                          for node, group, members in [('a', 0, ids[:8]), ('b', 1, ids[7:15]), ('c', 0, ids[3:4])]
                          for patient in members], columns=['node_id', 'patient_id', 'community_id', 'node_support'])
    edges = pd.DataFrame([('a', 'b', 1, 1/15)], columns=['source_node', 'target_node', 'n_intersection', 'weight'])
    membership = pd.DataFrame([(ids[0], 0, True), (ids[10], 1, True), (ids[0], 1, False)],
                              columns=['patient_id', 'community_id', 'hard'])
    return row, lens, nodes, edges, membership


def test_topology_uses_ids_and_distinguishes_hard_soft_and_uncovered(topology_inputs):
    row, lens, nodes, edges, membership = topology_inputs
    graph = validate_topology(row, lens.sample(frac=1, random_state=6), nodes, edges, membership)
    assert set(graph.nerve) == {'a', 'b', 'c'}
    assert graph.nerve.degree('c') == 0
    assert len(graph.covered) == 15
    assert len(graph.covered - set(graph.hard.index)) == 13
    assert len(set(graph.lens.index) - graph.covered) == 2
    assert set(graph.hard) == {0, 1}
    assert 'synthetic-00' not in graph.communities[1]
    assert np.allclose(plots.graph_positions(graph, 'lens')['a'], lens.iloc[:8][['lens_1', 'lens_2']].mean())


def test_rejects_bad_edge_and_duplicate_hard(topology_inputs):
    row, lens, nodes, edges, membership = topology_inputs
    with pytest.raises(audit.NotEstimable, match='EDGE_OVERLAP'):
        validate_topology(row, lens, nodes, edges.assign(n_intersection=2), membership)
    with pytest.raises(audit.NotEstimable, match='DUPLICATE'):
        validate_topology(row, lens, nodes, edges, membership.assign(hard=True))


def test_matching_handles_permuted_overlapping_unions_and_graph03_sets(topology_inputs):
    row, lens, nodes, edges, membership = topology_inputs
    reference = validate_topology(*topology_inputs)
    candidate = validate_topology(row, lens, nodes.assign(community_id=1-nodes.community_id), edges,
                                  membership.assign(community_id=1-membership.community_id))
    assert recovered_labels(community_matches(reference, candidate)) == {0: 1, 1: 0}
    historical = nodes[['patient_id', 'community_id']].drop_duplicates().assign(
        representation_id='R0', community_membership=True)
    historical['community_id'] = 1-historical.community_id

    class Release:
        def read(self, _):
            return historical

    assert graph03_labels(Release(), reference) == [
        dict(screen_community=0, graph03_community=1, n_patients=8),
        dict(screen_community=1, graph03_community=0, n_patients=8),
    ]
    historical.loc[0, 'patient_id'] = 'different'
    with pytest.raises(audit.NotEstimable, match='EXACT_MEMBERSHIP'):
        graph03_labels(Release(), reference)


def test_value_selection_never_substitutes_draw_or_nonvalue():
    base = dict(representation='R0', method='I5', panel='NATIVE', draw=0, kind='values', status='NOT_ESTIMABLE')
    rows = pd.DataFrame([base, {**base, 'kind': 'fusion', 'status': 'PASS'},
                         {**base, 'draw': 1, 'status': 'PASS'}])
    assert select_experiment(rows, 'R0', 'I5', 'NATIVE', 0).status == 'NOT_ESTIMABLE'
    with pytest.raises(audit.NotEstimable, match='AMBIGUOUS'):
        select_experiment(pd.concat([rows, rows]), 'R0', 'I5', 'NATIVE', 0)


def test_restricted_renderer_exports_png_pdf_and_local_payload(tmp_path, topology_inputs):
    graph = validate_topology(*topology_inputs)
    output = tmp_path / 'rendered'
    catalog = Catalog(output)
    catalog.figure('synthetic', '01_imputation_graphs/test_graph', 'Synthetic Mapper', 'Synthetic evidence for testing.',
                   lambda: plots.panel_graphs([(graph, {0: 0}, None)], 'lens', 1), n=17, patient_level=True)
    assert {row['status'] for row in catalog.rows} == {'PASS'}
    png = output / catalog.rows[0]['path']
    pdf = output / catalog.rows[1]['path']
    from PIL import Image
    with Image.open(png) as image:
        assert image.info['dpi'][0] == pytest.approx(300, abs=.1)
    assert pdf.read_bytes().startswith(b'%PDF')
    catalog.graph(graph, {0: 0}, None, None, None)
    path = output / catalog.graphs[0]['path']
    payload = json.loads(path.read_text())
    assert len(payload['markers']) == 17
    assert sum(marker[3] for marker in payload['markers']) == 2
    assert 'synthetic-' not in path.read_text() and 'synthetic-' not in catalog.html()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_missing_inputs_leave_originals_and_report_blocked(tmp_path):
    release, source, output = (tmp_path / name for name in ('release', 'abc', 'output'))
    release.mkdir()
    source.mkdir()
    output.mkdir()
    original = output / 'preserved.png'
    original.write_bytes(b'previous figure fixture')
    with pytest.raises(audit.NotEstimable, match='OVERLAPS'):
        protected_output(source / 'nested', (release, source))
    # Place the release under its own run directory to mirror the real hierarchy.
    frozen = release / 'run' / 'release'
    assert entry.run(frozen, source, output) is False
    assert original.read_bytes() == b'previous figure fixture'
    assert 'PARTIAL / BLOCKED' in (output / entry.SUMMARY).read_text()
    manifest = pd.read_csv(output / 'figure_manifest.csv')
    assert manifest.set_index('figure_id').loc['Figure 4', 'status'] == 'NOT_ESTIMABLE'


def test_masking_validation_requires_patient_medians_and_balanced_pairs():
    recovered = audit.Results()
    recovered.add('B', 'sampling', n_receivers=36, n_available_patterns=71, n_sampled_patterns=20, seed=2794802369)
    recovered.add('B', 'effective perturbations', n_pairs=720, n_effective_pairs=720, n_no_effective_mask=0)
    recovered.add('B', 'patient-level median across masks', metric='delta_lens_2d_center', n=36, n_pairs=720,
                  median=-.006, q1=-.01, q3=-.001, p_patients_negative=29/36)

    class Results:
        def one(self, experiment, section, **filters):
            return pd.Series(next(row for row in recovered.select(experiment, section)
                                  if all(row[key] == value for key, value in filters.items())))

    visual = object.__new__(entry.Visualization)
    visual.results = Results()
    pairs = pd.DataFrame(dict(pattern_id=np.tile(np.arange(20), 36)), index=np.repeat(np.arange(36), 20))
    artifacts = dict(pairs=pairs, components=[f'PC{i}' for i in range(1, 6)])
    visual.validate_masking(recovered, artifacts)
    invalid = pairs.copy()
    invalid.iloc[1, 0] = 0
    with pytest.raises(audit.NotEstimable, match='PAIR_CONTRACT'):
        visual.validate_masking(recovered, dict(artifacts, pairs=invalid))
