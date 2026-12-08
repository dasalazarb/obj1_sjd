#!/usr/bin/env python3
"""Render the frozen Graph02 Screen and the existing A/B/C sensitivity locally."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src._internal.studies.graph.stage02 import s02_visualization_plots as plots
from src._internal.studies.graph.stage02 import s02_visualization_robustness as robust
from src._internal.studies.graph.stage02.s02_visualization_catalog import Catalog, SUMMARY, protected_output
from src._internal.studies.graph.stage02.s02_visualization_data import (
    AuditResults, ERRORS, METHODS, REPRESENTATIONS, SUBSETS, TOPOLOGY_FILES, Screen, assert_values, audit,
    community_matches, graph03_labels, recovered_labels, safe_reason, select_experiment, subset_topology,
)
from src.studies.graph._pipeline import output_lock, stage_destinations

OUTPUT = ROOT / 'outputs' / 'graph02_visualization'
IMPUTATION = '01_imputation_graphs'
REPRESENTATION = '02_representation_graphs'
INFORMATION = '03_information_support'
PAPER = '06_manuscript_figures'
A = f'{INFORMATION}/A_availability'
B = f'{INFORMATION}/B_artificial_masking'
C = f'{INFORMATION}/C_high_support'
ABC = (audit.RESULTS, audit.SUMMARY)
OBSERVATION = (audit.PARQUETS['observed'], audit.TABLES['features'])
FROZEN_PANEL = ('02_graph_baseline_raw.csv', '02_baseline_selection.csv', '02_graph_clinical_domain_registry.csv')
IMPUTATION_COUNTS = {'I0': (1, 131, 6), 'I1': (3, 111, 5), 'I2': (3, 118, 4), 'I3': (3, 120, 5),
                     'I4': (3, 116, 5), 'I6': (3, 116, 5)}
REPRESENTATION_COUNTS = {'R0': (131, 6), 'R1': (114, 4), 'R2': (117, 5), 'R3': (108, 4), 'R4': (115, 6)}
MAGNITUDE_CAPTION = ('Frozen R0/I0/NATIVE reference (71 C0 and 88 non-C0 patients) and 36 masked receivers. '
                     'The masked changes were about 8.7% (2D) and 4.7% (5D) of the observed difference using rounded values. '
                     'The observed differences were about 11.5 and 21.5 times the masked changes, respectively. '
                     'The comparison uses a between-group difference of means and a median of within-patient changes. '
                     'It does not estimate a causal fraction.')
CHANGES_CAPTION = ('Each point is one receiver’s median change across the 20 frozen patterns. The figure shows '
                   'medians and quartiles for distances to the frozen global center, nearest C0 node centroid and '
                   'C0 node-union centroid. The 720 receiver–pattern pairs are repeated observations.')
RECOVERY_CAPTION = ('R0/I0/NATIVE fits in 159, 107 and 88 patients using balanced clinical support thresholds of .70 '
                    'and .80. Hungarian Jaccard matching uses original node unions restricted to eligible patients '
                    'and a .50 recovery threshold. This is a restriction sensitivity across fits at baseline. '
                    'Recovery describes persistence of structure under a change in cohort composition and density.')
MATCH_CAPTION = ('Cells show Jaccard and intersection/union. Sizes are unique patients per community. '
                 'A check marks Hungarian assignments at or above .50. An asterisk marks assignments below .50. '
                 'Candidate unions smaller than eight and reference unions smaller than three are ineligible.')
SUPPORT_CAPTION = ('C0 has 71 and non-C0 has 88 patients. Points represent patients, boxes show the median and quartiles '
                   'and triangles show means. Clinical support averages evaluable nonstructural fractions over six domains. '
                   'R0 support weights nonstructural source cells by the frozen representation scaling.')
FIG3_CAPTION = (SUPPORT_CAPTION + ' Domain imbalance uses signed SMD with ±.20 guides. Core and periphery are the '
                'intersection with all three recovered MissForest C0 unions and the remaining reference C0 members. '
                + MAGNITUDE_CAPTION + ' ' + CHANGES_CAPTION)


def make_plot(rows, cols, size, draw):
    fig, axes = plots.canvas(rows, cols, size=size)
    draw(axes)
    return fig


def require_data(value, reason):
    audit.require(value is not None, reason)
    return value


class Visualization:
    def __init__(self, release_path, audit_path, output):
        self.catalog = Catalog(output)
        self.diagnostics = []
        self.log = audit.Results()
        self.release = self.check('Frozen release', lambda: audit.Release(release_path))
        self.screen = self.check('Screen topology preflight', lambda: Screen(self.release)) if self.release else None
        self.results = self.check('Original A/B/C results', lambda: AuditResults(audit_path, self.release))
        self.labels = self.check('Graph03 exact label audit', lambda: graph03_labels(self.release, self.screen.reference)) if self.screen else None
        self.entries = {}
        self.match_tables = []
        self.obs = self.support = self.weighted = self.core = self.groups = None
        self.frozen = self.fit = self.projection = self.magnitude = None
        self.retained = self.recovery = None
        self.notes = []
        self.topology_meta = dict(sources=TOPOLOGY_FILES, patient_level=True, n=159)

    def check(self, label, action):
        try:
            return action()
        except ERRORS as exc:
            self.diagnostics.append(f'{label}: {safe_reason(exc)}')
            return None

    def load_graph(self, representation, method, panel, draw):
        query = f'{representation}/{method}/{panel} draw {draw}'
        row = self.check(query, lambda: select_experiment(self.screen.attempts, representation, method, panel, draw))
        if row is None:
            return f'{query}\nManifest row unavailable'
        if row.status != 'PASS':
            reason = str(row.reason) if pd.notna(row.reason) else ''
            status = 'SKIPPED' if row.status in ('SCREEN_ONLY', 'SKIPPED_BY_GATE', 'NOT_APPLICABLE', 'PLANNED') else 'NOT_ESTIMABLE'
            self.catalog.add(query, status=status, reason=f'{row.status} · {reason}', experiments=[row.experiment_id],
                             **self.topology_meta, filters=f'kind=values; {query}')
            return f'{query}\n{row.status}\n{reason.replace("_", " ")}'
        return self.check(query, lambda: self.screen.graph(row)) or f'{query}\nTopology validation failed'

    def entry(self, graph, reference, label_map):
        if isinstance(graph, str):
            return graph
        if graph.row.experiment_id == reference.row.experiment_id:
            matches = None
            labels = label_map
        else:
            matches = community_matches(reference, graph)
            labels = {local: label_map[ref] for local, ref in recovered_labels(matches).items() if ref in label_map}
            self.match_tables.append(matches)
        item = graph, labels, matches
        self.entries[graph.row.experiment_id] = item
        return item

    def graph_set(self, name, folder, basename, title, entries, cols, filters, *, pcs=None, caption='', sources=()):
        good = [entry[0] for entry in entries if not isinstance(entry, str)]
        missing = [entry.replace('\n', ' · ') for entry in entries if isinstance(entry, str)]
        for view in ('nerve', 'lens'):
            identifier = f'{name} {view}'
            meta = dict(experiments=[g.row.experiment_id for g in good],
                        sources=(*TOPOLOGY_FILES, *sources), filters=filters, patient_level=True,
                        n='|'.join(str(n) for n in dict.fromkeys(len(g.lens) for g in good)))
            if good:
                self.catalog.figure(identifier, f'{folder}/{basename}_{view}', f'{title} · {view}',
                                    f'{caption} {plots.graph_caption(view)}'.strip(),
                                    lambda: plots.panel_graphs(entries, view, cols, pcs=pcs),
                                    partial=' | '.join(missing), **meta)
            else:
                self.catalog.add(identifier, status='NOT_ESTIMABLE', reason=' | '.join(missing) or 'NO_VALID_TOPOLOGY', **meta)

    def screen_figures(self):
        ref = self.screen.reference
        palette = {label: label for label in ref.communities}
        native_filter = 'values/PASS; R0/NATIVE; each successful draw'
        self.imputation = []
        self.i3 = {}
        for method, (expected_draws, covered, communities) in IMPUTATION_COUNTS.items():
            eligible = self.screen.attempts
            eligible = eligible.loc[eligible.representation.eq('R0') & eligible.method.eq(method) & eligible.panel.eq('NATIVE')]
            draws = sorted(map(int, eligible.loc[eligible.status.eq('PASS'), 'draw'].tolist()))
            if len(draws) != expected_draws:
                self.diagnostics.append(f'{method} · R0/NATIVE PASS draws: found {len(draws)}, expected {expected_draws}.')
            primary = self.load_graph('R0', method, 'NATIVE', 0)
            if not isinstance(primary, str) and (len(primary.covered), len(primary.communities)) != (covered, communities):
                self.diagnostics.append(f'{method} · draw-0 coverage or community counts differ from the original inventory.')
            primary_entry = self.entry(primary, ref, palette)
            self.imputation.append(primary_entry)
            supplement = []
            for draw in draws:
                item = primary_entry if draw == 0 else self.entry(self.load_graph('R0', method, 'NATIVE', draw), ref, palette)
                if not isinstance(item, str):
                    graph = item[0]
                    token = f'imputation_R0_{method}_NATIVE_draw{draw:02d}'
                    self.graph_set(token, f'{IMPUTATION}/draws', token, f'{method} {METHODS[method]}', [item], 1, native_filter)
                    if method == 'I3':
                        self.i3[graph.row.experiment_id] = draw
                supplement.append(item)
            if supplement and method != 'I0':
                self.graph_set(f'{method} draws', IMPUTATION, f'imputation_{method}_draws', METHODS[method],
                               supplement, min(3, len(supplement)), native_filter)
        self.load_graph('R0', 'I5', 'NATIVE', 0)
        self.graph_set('Imputation draw 0', IMPUTATION, 'imputation_draw00', 'Imputation methods on the native R0 panel',
                       self.imputation, 3, 'kind=values; R0/NATIVE/draw=0; I0/I1/I2/I3/I4/I6',
                       caption='The six panels use 159 eligible patients each. I5 has a separate manifest entry.')
        common = self.load_graph('R0', 'I0', 'COMMON', 0)
        common_entry = self.entry(common, ref, palette)
        common_rows, native_rows = [common_entry], [self.entry(ref, ref, palette)]
        if not isinstance(common_entry, str):
            common, common_labels, _ = common_entry
            self.check('COMMON feature manifest', lambda: self.validate_common_panel(common))
        for rep in list(REPRESENTATIONS)[1:]:
            alternative = self.load_graph(rep, 'I0', 'COMMON', 0)
            if not isinstance(alternative, str) and not isinstance(common_entry, str):
                if alternative.row.feature_set_id != common.row.feature_set_id:
                    alternative = f'{rep}/I0/COMMON\nFeature set differs from COMMON reference'
                elif (len(alternative.covered), len(alternative.communities)) != REPRESENTATION_COUNTS[rep]:
                    self.diagnostics.append(f'{rep} · COMMON coverage or community counts differ from the original inventory.')
                if not isinstance(alternative, str):
                    alternative = self.entry(alternative, common, common_labels)
            elif not isinstance(alternative, str):
                alternative = f'{rep}/I0/COMMON\nCOMMON reference unavailable for matching'
            common_rows.append(alternative)
            native_rows.append(self.entry(self.load_graph(rep, 'I0', 'NATIVE', 0), ref, palette))
        self.graph_set('Representation COMMON', REPRESENTATION, 'representation_I0_COMMON_draw00',
                       'Representations on common features', common_rows, 3, 'values/PASS; I0/COMMON/draw=0; R0–R4',
                       caption='Each panel has 159 eligible patients. R3 clusters using Gower distances and uses a metric MDS lens. '
                               'Matching uses the COMMON R0 reference, which is explicitly aligned to NATIVE.',
                       sources=(audit.TABLES['features'],))
        self.graph_set('Representation NATIVE', REPRESENTATION, 'representation_I0_NATIVE_draw00',
                       'Representations on native features', native_rows, 3, 'values/PASS; I0/NATIVE/draw=0; R0–R4',
                       caption='The source panel can differ across representations. Each panel has 159 eligible patients.')
        if self.i3:
            matches = pd.concat([self.entries[e][2] for e in self.i3], ignore_index=True)
            self.catalog.figure('MissForest recovery', f'{IMPUTATION}/missforest_C0_C2_recovery',
                                'MissForest recovery across three draws',
                                'R0/I3/NATIVE, 159 eligible patients per draw. Labels are Jaccard and '
                                'intersection/reference/candidate counts. Dashed line marks .50.',
                                lambda: make_plot(1, 1, (7, 4.5), lambda ax: plots.i3_recovery(ax[0, 0], matches, self.i3)),
                                experiments=list(self.i3), filters='R0/I3/NATIVE; C0 and C2; all successful draws', **self.topology_meta)
            expected = {0: [.5444, .5227, .5824], 2: [.5135, .4200, .4259]}
            for community, scores in expected.items():
                rows = matches.loc[matches.assigned & matches.reference.eq(community)].copy()
                rows['draw'] = rows.experiment_id.map(self.i3)
                actual = rows.sort_values('draw').jaccard.to_numpy()
                if len(actual) != len(scores) or not np.allclose(actual, scores, atol=.00005, rtol=0):
                    self.diagnostics.append(f'MissForest C{community} match differs from the frozen rounded values.')
        for item in self.entries.values():
            graph, _, matches = item
            if graph.row.representation == 'R0' and graph.row.panel == 'NATIVE' and matches is not None and len(matches):
                self.matrix(f'Imputation matching {graph.row.method} draw {int(graph.row.draw)}',
                            f'{IMPUTATION}/matching/{graph.row.experiment_id}', [item])

    def validate_common_panel(self, graph):
        features = self.release.read(audit.TABLES['features'])
        common = features.loc[features.panel.eq('COMMON')]
        audit.columns(common, ['feature_set_id', 'eligible'], ('feature',))
        audit.require(len(common) and common.feature_set_id.eq(graph.row.feature_set_id).all() and
                      audit._flag(common.eligible, 'COMMON eligible').any(), 'COMMON_SOURCE_PANEL_MISMATCH')
        audit.require((len(graph.covered), len(graph.communities)) == REPRESENTATION_COUNTS['R0'],
                      'COMMON_REFERENCE_COUNTS_MISMATCH')

    def matrix(self, identifier, basename, entries, *, sources=()):
        def draw(axes):
            image = None
            for ax, (graph, _, matches) in zip(axes[0], entries):
                image = plots.matching_matrix(ax, matches, graph.title)
            axes[0, 0].figure.colorbar(image, ax=list(axes[0]), shrink=.78)
        graphs = [item[0] for item in entries]
        self.catalog.figure(identifier, basename, 'Community overlap and assigned recovery', MATCH_CAPTION,
                            lambda: make_plot(1, len(entries), (5.1*len(entries), 4.5), draw),
                            sources=(*TOPOLOGY_FILES, *sources), experiments=[g.row.experiment_id for g in graphs],
                            patient_level=False, n='|'.join(str(len(g.lens)) for g in graphs),
                            filters='node unions; reference restricted to eligible patients; Hungarian thresholds 3/8/.50')

    def availability(self):
        ref, graph = self.screen.ref, self.screen.reference
        self.obs = self.check('Observation mask', lambda: audit.observation(self.release))
        if self.obs is None:
            return
        self.groups = self.check('Support population', lambda: audit.populations(ref, self.obs.observed.index, self.log))
        if self.groups is None:
            return
        self.support = audit.support_metrics(self.obs.observed, self.obs.applicability, self.obs.domains)
        self.core = self.check('C0 core', lambda: audit.check_alternatives(ref, self.obs.observed.index, self.log))
        if self.core is not None and len(self.core) != 36:
            self.diagnostics.append('C0 core count differs from 36.')
        audit.availability_audit(self.log, self.support, self.groups)
        if self.results is not None:
            self.check('A availability means', self.validate_availability)
        selected = self.check('Effective R0 features', lambda: audit.panel_features(self.obs, ref))
        selection = self.check('Baseline episode selection', lambda: audit.baseline_reassignment(self.release, self.obs.observed.index))
        if selected:
            self.frozen = self.check('Frozen fit inputs', lambda: audit.frozen_panel(
                self.release, self.obs, ref, *selected, selection[1] if selection else None, self.log))
        if self.frozen is not None:
            self.fit = self.check('Frozen R0 replay', lambda: audit.replay(self.frozen, ref, graph.lens, self.log))
        if self.fit is not None:
            _, space, _, coordinates = self.fit
            variance = space.legacy_rep.pca.explained_variance_ratio_.sum()
            if coordinates.shape[1] != 5 or not np.isclose(variance, .810, atol=.0005, rtol=0):
                self.diagnostics.append('Replayed retained PCA dimensionality or explained variance differs from Screen.')
                self.fit = None
            else:
                self.weighted = audit.weighted_audit(self.log, self.frozen, space, self.obs, self.groups)
                if self.results is not None:
                    self.check('A representation-weighted means', lambda: self.validate_availability(weighted=True))
                replay_row = self.log.select('B', 'reference replay')[0]
                self.notes.append('Frozen R0 replay: verified stored PC1–PC2; retained PCA replayed in 5D '
                                  f'({variance:.3%} variance; maximum stored lens error {replay_row["max_abs_error"]:.2g}).')
        self.a_figures()

    def validate_availability(self, *, weighted=False):
        metrics = [('R0_weighted_support', 'R0')] if weighted else [('missingness', 'ALL'), ('balanced_support', 'CLINICAL')]
        for metric, domain in metrics:
            filters = dict(contrast='C0 vs all non-C0', metric=metric, domain=domain)
            original = self.results.one('A', 'contrast', **filters)
            row, = [row for row in self.log.select('A', 'contrast') if all(row[k] == v for k, v in filters.items())]
            assert_values(row, original, ('left_n', 'right_n', 'left_mean', 'right_mean', 'smd'),
                          'INFORMATION_SUPPORT_AVAILABILITY_MISMATCH', atol=1e-7)

    def missingness(self):
        if self.results:
            rows = [self.results.one('A', 'contrast', contrast='C0 vs all non-C0', metric='missingness', domain=key)
                    for key in plots.DOMAIN_LABELS]
        else:
            aggregate = {row['domain']: row for row in self.log.select('A', 'contrast')
                         if row['contrast'] == 'C0 vs all non-C0' and row['metric'] == 'missingness'}
            rows = [aggregate[key] for key in plots.DOMAIN_LABELS]
        return pd.DataFrame(rows)

    def missingness_figure(self):
        self.catalog.figure('A2', f'{A}/A2_domain_imbalance', 'Domain imbalance',
                            'C0 and non-C0 mean source-cell missingness. Points show signed SMD with zero and ±.20 guides. '
                            'Overall contrast uses 107 original variables in 159 patients.',
                            lambda: make_plot(1, 2, (10, 4.8), lambda ax: plots.audit_missingness(ax[0], self.missingness())),
                            sources=ABC if self.results else (*TOPOLOGY_FILES, *OBSERVATION), n=159,
                            experiments=[audit.EXPERIMENT_IDS['I0', 0]],
                            filters='A C0 vs all non-C0; missingness over all source cells by domain')

    def a_figures(self):
        graph = self.screen.reference
        groups = self.groups['C0 vs all non-C0']
        score = self.support['balanced_support', 'CLINICAL']
        if self.core is not None:
            self.core_groups = self.core, groups[0] - self.core, groups[1]
        common = dict(experiments=[graph.row.experiment_id], n=159, filters='R0/I0/NATIVE/draw=0; C0 node union vs all others')
        obs = (*TOPOLOGY_FILES, *OBSERVATION)
        weighted = (*obs, *FROZEN_PANEL)
        def panel(key, stem, title, caption, build, sources, *, partial='', patient_level=True):
            self.catalog.figure(key, f'{A}/{stem}', title, caption, build, sources=sources,
                                partial=partial, patient_level=patient_level, **common)

        partial = 'R0_WEIGHTED_REPLAY_UNAVAILABLE' if self.weighted is None else ''
        panel('A1', 'A1_availability', 'Information availability by metric', SUPPORT_CAPTION,
              lambda: make_plot(1, 1, (9.6, 4.5), lambda ax: plots.support_panel(ax[0, 0], self.support, self.weighted, groups)),
              weighted, partial=partial)
        panel('A3', 'A3_observation_heatmap', 'Observation and applicability',
              'All 159 patients and 107 original variables, ordered by C0 node-union membership and balanced clinical support.',
              lambda: make_plot(1, 1, (10.8, 5.8), lambda ax: plots.observation_heatmap(ax[0, 0], self.obs, self.support, groups[0])), obs)
        distances = [(pd.Series(np.linalg.norm(graph.lens - graph.lens.mean(), axis=1), index=graph.lens.index), 'Stored PC1–PC2')]
        if self.fit is not None:
            coordinates = self.fit[3]
            distances.append((pd.Series(np.linalg.norm(coordinates - coordinates.mean(axis=0), axis=1),
                                        index=self.frozen.bundle.values.index), 'Replayed retained PCA (5D)'))
        def centrality(axes):
            for ax, (distance, label) in zip(axes[0], distances):
                plots.support_distance(ax, score, distance, groups, label)
        panel('A4', 'A4_support_centrality', 'Information support and radial centrality',
              'Distances use the center of the same 159 patients within each geometry. Spearman coefficients are descriptive '
              'for the pooled cohort and for each group. The stored lens verifies the first two components of the replay.',
              lambda: make_plot(1, len(distances), (5.3*len(distances), 4.7), centrality), weighted,
              partial='RETAINED_PCA_REPLAY_UNAVAILABLE' if len(distances) == 1 else '')
        def overlays():
            values = [(score, 'Balanced clinical domain support')]
            if self.weighted is not None:
                values.append((self.weighted, 'R0-weighted support'))
            fig, axes = plots.canvas(1, len(values), size=(4.8*len(values), 4.7))
            for ax, (series, title) in zip(axes[0], values):
                plots.draw_graph(ax, graph, {}, 'nerve', support=series, legend=ax is axes[0, 0])
                ax.set_title(title + '\n' + ax.get_title())
            normal = matplotlib.colors.Normalize(0, 100)
            fig.colorbar(matplotlib.cm.ScalarMappable(norm=normal, cmap='viridis'), ax=list(axes[0]),
                         label='Median support among unique node members (%)', shrink=.78)
            return fig
        panel('A5', 'A5_node_support', 'Information support on the reference Mapper', plots.graph_caption('nerve'),
              overlays, weighted, partial=partial)
        if self.core is not None:
            panel('A6', 'A6_core_periphery', 'Support in the C0 core and periphery',
                  'Core membership is shared by reference C0 and the three recovered MissForest C0 unions. '
                  'The remaining reference C0 members form the periphery. Box plots show medians, quartiles and means.',
                  lambda: make_plot(1, 2, (8.7, 4.5), lambda ax: plots.core_panel(ax[0], score, self.weighted, self.core_groups)),
                  weighted, partial=partial)

    def validate_masking(self, recovered, artifacts):
        prior = self.results
        for section, fields in [
            ('sampling', ('n_receivers', 'n_available_patterns', 'n_sampled_patterns', 'seed')),
            ('effective perturbations', ('n_pairs', 'n_effective_pairs', 'n_no_effective_mask')),
        ]:
            row, = recovered.select('B', section)
            assert_values(row, prior.one('B', section), fields, 'FROZEN_MASKING_COUNTS_MISMATCH')
        sampling, = recovered.select('B', 'sampling')
        audit.require(tuple(sampling[k] for k in ('n_receivers', 'n_available_patterns', 'n_sampled_patterns', 'seed')) ==
                      (36, 71, 20, 2794802369), 'MASKING_SAMPLING_CONTRACT_MISMATCH')
        pairs = artifacts['pairs']
        audit.require(len(pairs) == 720 and pairs.index.nunique() == 36 and
                      pairs.groupby(level=0).pattern_id.nunique().eq(20).all() and len(artifacts['components']) == 5,
                      'MASKING_PAIR_CONTRACT_MISMATCH')
        fields = ['n', 'n_pairs', 'median', 'q1', 'q3', 'p_patients_negative']
        for row in recovered.select('B', 'patient-level median across masks'):
            if row['metric'].startswith(('delta_lens_2d_', 'delta_embedding_retained_')):
                old = prior.one('B', 'patient-level median across masks', metric=row['metric'])
                assert_values(row, old, fields, 'FROZEN_MASKING_DISTANCE_SUMMARY_MISMATCH', atol=1e-7)

    def masking_magnitude(self):
        values = []
        for geometry in plots.GEOMETRIES:
            distance = self.results.one('A', 'contrast', contrast='C0 vs all non-C0',
                                        metric='distance_to_reference_center', domain=geometry)
            masking = self.results.one('B', 'patient-level median across masks', metric=f'delta_{geometry}_center')
            audit.require(distance.difference < 0 and masking['median'] < 0 and masking.n == 36,
                          'FROZEN_CENTRALITY_MAGNITUDE_MISMATCH')
            values.append((abs(distance.difference), abs(masking['median'])))
        return values

    def b_figures(self):
        if self.results is not None:
            self.magnitude = self.check('B1 stored magnitude', self.masking_magnitude)
        if self.magnitude:
            self.catalog.figure('B1', f'{B}/B1_magnitude', 'Observed centrality difference and artificial-masking shift',
                                MAGNITUDE_CAPTION,
                                lambda: make_plot(1, 1, (7.6, 4.5), lambda ax: plots.magnitude_panel(ax[0, 0], self.magnitude)),
                                sources=ABC, n='159|36', experiments=[audit.EXPERIMENT_IDS['I0', 0]],
                                filters='A distance contrast C0 vs all non-C0; B median patient radial change; 2D and 5D')
        if self.fit is None or self.results is None:
            return
        recovered, artifacts = audit.Results(), {}
        def recover():
            projection = audit.projection_experiment(recovered, self.frozen, self.fit, self.screen.ref,
                                                     self.obs, self.support, artifacts=artifacts)
            self.validate_masking(recovered, artifacts)
            return projection
        self.projection = self.check('Focal B recovery', recover)
        if self.projection is None:
            return
        self.notes.append('B masking replay: 36 receivers × 20 patterns, 720 effective pairs; '
                          'seed 2794802369 and patient-level distributions agree with the original CSV.')
        for geometry in plots.GEOMETRIES:
            self.notes.append(f'B {geometry}: {self.projection[f"delta_{geometry}_center"].lt(0).mean():.1%} '
                              'of receiver medians moved toward the frozen global center.')
        self.notes.append(f'B 5D: {self.projection.delta_embedding_retained_C0_nearest_node.lt(0).mean():.1%} '
                          'of receiver medians moved toward the nearest C0 node centroid.')
        graph = self.screen.reference
        metadata = dict(experiments=[graph.row.experiment_id], sources=(*TOPOLOGY_FILES, *OBSERVATION, *FROZEN_PANEL, *ABC),
                        n=36, filters='covered non-C0 with balanced support ≥.80; 20 frozen patterns; patient medians',
                        patient_level=True)
        self.catalog.figure('B2', f'{B}/B2_displacement', 'Artificial-masking displacement in the stored lens',
                            'Reference patients and C0 node centroids are shown behind 36 receivers. Arrows end at '
                            'coordinate-wise medians across 20 masks, a different statistic from median distance changes.',
                            lambda: make_plot(1, 1, (7, 6), lambda ax: plots.displacement(ax[0, 0], graph, self.projection)), **metadata)
        self.catalog.figure('B3', f'{B}/B3_patient_changes', 'Patient-level changes in radial and C0 distances', CHANGES_CAPTION,
                            lambda: make_plot(1, 2, (9.5, 5), lambda ax: plots.changes_panel(ax[0], self.projection)), **metadata)
        self.catalog.figure('B4', f'{B}/B4_dose_direction', 'Change in support and direction of displacement',
                            'Points show 36 patient medians over 20 patterns. A negative distance change represents movement '
                            'toward the corresponding frozen target.',
                            lambda: make_plot(2, 3, (12.5, 7.7), lambda ax: plots.dose_panel(ax, self.projection)), **metadata)

    def c_aggregate(self):
        retained, recovery = [], []
        expected = {'ALL': (159, 71, 88), 'SUPPORT70': (107, 40, 67), 'SUPPORT80': (88, 34, 54)}
        for label, counts in expected.items():
            row = self.results.one('C', 'retained cohort', cohort=label)
            audit.require(tuple(row[k] for k in ('n_retained', 'n_c0', 'n_non_c0')) == counts,
                          'FROZEN_COHORT_RETENTION_MISMATCH')
            retained.append(row)
            for community in (0, 2):
                matched = self.results.one('C', 'community match', cohort=label, community=community)
                audit.require(matched.status == 'RECOVERED', 'FROZEN_COHORT_RECOVERY_STATUS_MISMATCH')
                recovery.append(matched)
        return pd.DataFrame(retained).set_index('cohort'), pd.DataFrame(recovery)

    def recover_subset(self, label):
        threshold, n, covered, communities, pcs, variance, epsilon = SUBSETS[label]
        original = self.screen.reference
        score = self.support['balanced_support', 'CLINICAL']
        eligible = set(score.index[score.ge(threshold)])
        ref = self.screen.ref
        artifacts, recovered = {}, audit.Results()
        audit.require(len(eligible) == n, 'SUBSET_COHORT_COUNT_MISMATCH')
        audit.subset_counts(recovered, score, eligible, ref, label, threshold)
        audit.subset_mapper(recovered, self.frozen, ref, eligible, label, artifacts=artifacts)
        fitted, = recovered.select('C', 'fitted Mapper')
        audit.require((fitted['n_covered'], fitted['n_communities'], fitted['n_components']) == (covered, communities, pcs),
                      'SUBSET_FITTED_COUNTS_MISMATCH')
        assert_values(fitted, dict(explained_variance=variance, dbscan_epsilon=epsilon),
                      ('explained_variance', 'dbscan_epsilon'), 'SUBSET_FIT_ROUNDED_GEOMETRY_MISMATCH', atol=.0005)
        stored_fit = self.results.one('C', 'fitted Mapper', cohort=label)
        assert_values(fitted, stored_fit, ('n_encoded_features', 'n_components', 'n_covered', 'n_communities',
                                           'n_supported_communities', 'explained_variance', 'dbscan_epsilon'),
                      'SUBSET_FIT_ORIGINAL_CSV_MISMATCH', atol=1e-7)
        matched = recovered.select('C', 'community match')
        expected = {'SUPPORT70': [(40, 0, 52, 38), (21, 1, 27, 19)],
                    'SUPPORT80': [(34, 0, 39, 30), (21, 1, 33, 20)]}
        exact = ('n_reference_retained', 'candidate', 'n_candidate', 'n_intersection')
        for row, counts in zip(matched, expected[label]):
            prior = self.results.one('C', 'community match', cohort=label, community=row['community'])
            audit.require(row['status'] == prior.status == 'RECOVERED' and tuple(row[k] for k in exact) == counts,
                          'SUBSET_ORIGINAL_MATCH_MISMATCH')
            assert_values(row, prior, (*exact, 'jaccard'), 'SUBSET_ORIGINAL_CSV_MATCH_MISMATCH')
        graph = subset_topology(original, label, artifacts)
        self.notes.append(f'C {label}: {n} eligible, {covered} covered, {communities} communities, {pcs} PCs. '
                          f'C0 J={matched[0]["jaccard"]:.6f}, C2 J={matched[1]["jaccard"]:.6f}. Original CSV verified.')
        return graph

    def c_figures(self):
        if self.results is not None:
            stored = self.check('Original C aggregate', self.c_aggregate)
            if stored:
                self.retained, self.recovery = stored
                recovery = self.recovery.loc[self.recovery.cohort.ne('ALL')]
                c_meta = dict(n='159|107|88', sources=ABC, experiments=[audit.EXPERIMENT_IDS['I0', 0]],
                              filters='C retained cohort and community match; original C0/C2; ALL/SUPPORT70/SUPPORT80')
                self.catalog.figure('C3', f'{C}/C3_retention_recovery', 'Cohort retention and C0/C2 recovery', RECOVERY_CAPTION,
                                    lambda: make_plot(1, 2, (9, 4.1), lambda ax: plots.recovery_panel(ax[0], self.retained, self.recovery)),
                                    **c_meta)
                self.catalog.figure('C4', f'{C}/C4_overlap', 'Composition of the C0 and C2 matched community unions',
                                    RECOVERY_CAPTION + ' Excluded original members are shown separately. Community unions can overlap.',
                                    lambda: make_plot(1, 1, (8.1, 4.5), lambda ax: plots.overlap_panel(ax[0, 0], recovery)),
                                    **c_meta)
        if self.screen is None or self.frozen is None or self.retained is None:
            return
        original = self.screen.reference
        labels = {label: label for label in original.communities}
        graphs = [self.check(f'Focal C {label} recovery', lambda: self.recover_subset(label)) for label in SUBSETS]
        complete = all(graph is not None for graph in graphs)
        self.c_entries = [self.entry(original, original, labels)]
        self.c_entries.extend(self.entry(graph, original, labels) if complete else f'{label}\nSubset validation incomplete'
                              for label, graph in zip(SUBSETS, graphs))
        meta = dict(sources=(*TOPOLOGY_FILES, *OBSERVATION, *FROZEN_PANEL, *ABC), patient_level=True, n='159|107|88',
                    experiments=[item[0].row.experiment_id for item in self.c_entries if not isinstance(item, str)],
                    filters='R0/I0/NATIVE; ALL/SUPPORT70/SUPPORT80; new fits in restricted cohorts')
        partial = 'SUBSET_REPLAY_INCOMPLETE' if any(graph is None for graph in graphs) else ''
        for key, stem, view in [('C1', 'C1_topology', 'nerve'), ('C2', 'C2_lens', 'lens')]:
            self.catalog.figure(key, f'{C}/{stem}', f'Persistence under high-information restrictions · {view}',
                                RECOVERY_CAPTION + ' ' + plots.graph_caption(view),
                                lambda: plots.panel_graphs(self.c_entries, view, 3, pcs={'ALL': 5, **{k: v[4] for k, v in SUBSETS.items()}}),
                                partial=partial, **meta)
        if complete:
            self.matrix('C5', f'{C}/C5_membership_correspondence', self.c_entries[1:], sources=(*OBSERVATION, *FROZEN_PANEL, *ABC))
            picked = pd.concat([item[2] for item in self.c_entries[1:]], ignore_index=True)
            picked = picked.loc[picked.assigned].rename(columns={'reference': 'community', 'n_reference': 'n_reference_retained'})
            self.catalog.figure('C4 all assignments', f'{C}/C4_overlap_all', 'Composition of all assigned community unions',
                                RECOVERY_CAPTION + ' Excluded original members are shown separately. '
                                'The matching table identifies assignments below the recovery threshold.',
                                lambda: make_plot(1, 1, (11, 4.8), lambda ax: plots.overlap_panel(ax[0, 0], picked)),
                                **{**meta, 'patient_level': False, 'filters': 'SUPPORT70 and SUPPORT80; all Hungarian assignments'})

    def robustness(self):
        if not self.release:
            return
        tables, parquet = audit.TABLES, audit.PARQUETS
        ref = audit.EXPERIMENT_IDS['I0', 0]
        definitions = [
            ('Rb1', 'held_out_error', 'Held-out reconstruction accuracy', ('benchmark',), (),
             'feature rows; FINAL; numeric draw; positive evaluable count; MCAR/MAR/MNAR/BLOCK',
             'Distributions average available draws within a feature/fold/mask. Labels show cells with an estimable score / eligible cells, summed across units after averaging draws.',
             lambda: robust.held_out(self.release)),
            ('Rb2', 'paired_error', 'Reconstruction relative to I0', ('benchmark',), (),
             'feature rows; FINAL; numeric draw; shared cells with I0; MCAR/MAR/MNAR/BLOCK',
             'Each stored contrast uses the same held-out cells for the method and I0. Available draws are averaged within feature/fold/mask units. Labels show shared cells summed after averaging draws.',
             lambda: robust.held_out(self.release, paired=True)),
            ('Rb3', 'dependence', 'Preservation of pairwise dependence', ('dependence',), (),
             'stored dependence benchmark; MCAR draw=0 repeat=0; absolute difference by metric',
             'n counts pair/fold records. Rows are the median pairwise-complete patient denominator within each group.',
             lambda: robust.dependence(self.release)),
            ('Rb4', 'imputation_provenance', 'Baseline imputation provenance by clinical domain', ('attempts', 'diagnostics', 'features'), ('imputed',),
             'values/PASS; R0/NATIVE; baseline reconstruction IDs; all draws',
             'Provenance categories use eligible missing cells. Domain proportions are summarized within draw and then averaged. Labels show mean eligible missing counts per draw.',
             lambda: robust.provenance(self.release)),
            ('Rb5', 'coverage_topology', 'Coverage and Mapper topology by method', ('representations',), ('nodes',),
             'values/PASS; NATIVE; R0–R4; all draws',
             'Points show individual draws in a cohort of 159. Horizontal marks show method means. Hard assignments are supported and node counts are validated against the topology table.',
             lambda: robust.coverage(self.release)),
            ('Rb7', 'community_stability', 'Repeated refits and between-draw recovery', ('stability',), (),
             'R0/I0/NATIVE experiment; final repeated subsampling; separate R0 imputation draws',
             'Labels show matched/evaluable/requested refits. The stored intervals are descriptive because resamples overlap. Between-draw recovery uses each method’s own baseline draw.',
             lambda: robust.stability(self.release, ref)),
            ('Rb9', 'negative_controls', 'Screen negative controls', ('controls',), (),
             'PASS; R0/NATIVE; separate stored control kind',
             'ARI uses the comparison reference for each contrast. Permutations of observed values and observation-only controls can produce communities.',
             lambda: robust.negative_controls(self.release)),
            ('Rb10', 'mask_fusion', 'R0 B1 observation-mask fusion', ('masks',), (),
             'R0/NATIVE/B1; I0 and I1; PASS; fusion and linked endpoint; ARI weights > 0',
             'Thin lines show draws and bold lines summarize available draws. Coverage uses the eligible cohort and ARI uses common supported hard assignments against zero weight.',
             lambda: robust.fusion(self.release)),
            ('Rb11', 'geometry_ablation', 'Geometry and domain ablation', ('geometry', 'ablations', 'attempts'), (),
             'COMMON values/PASS comparisons; R0/I0/NATIVE ablation',
             'Geometry metrics retain their respective scales and denominators. Missing ablation values remain unestimated.',
             lambda: robust.geometry(self.release)),
        ]
        for key, name, title, csv, pq, filters, caption, build in definitions:
            folder = robust.CONTROLS if key in ('Rb9', 'Rb10') else robust.ROBUSTNESS
            self.catalog.figure(key, f'{folder}/{name}', title, caption, build, filters=filters,
                                sources=tuple(tables[k] for k in csv) + tuple(parquet[k] for k in pq),
                                n=159, experiments=[ref] if key == 'Rb7' else [])
        for panel in ('NATIVE', 'COMMON'):
            self.catalog.figure(f'Rb6 {panel}', f'{robust.ROBUSTNESS}/ari_nmi_{panel.lower()}',
                                f'Hard assignment concordance across representations · {panel}',
                                'Stored I0 draw-0 comparisons. Cells show ARI or NMI, common supported hard assignments, '
                                'and coverage in both maps among 159 eligible patients. Blank diagonals have no stored comparison.',
                                lambda: robust.concordance_heatmaps(self.release, panel),
                                sources=(tables['representations'],), n=159,
                                filters=f'kind=cross_representation; I0/draw=0/{panel}; stored comparisons')
        self.catalog.figure('Rb8', f'{robust.ROBUSTNESS}/consensus_common', 'Consensus and effective pair weights',
                            'Inter-representation COMMON results for 159 patients. Pair estimates and support are joined '
                            'by level and patient-pair keys. Pairs without effective support are blank.',
                            lambda: robust.consensus(self.release, 'INTER_REPRESENTATION/COMMON'),
                            sources=(parquet['consensus'], parquet['support']), n=159, patient_level=True,
                            filters='level=INTER_REPRESENTATION/COMMON; hard and soft; positive effective weight')
        mask_rows = self.check('R0 temporal mask statuses', lambda: self.release.read(tables['masks']))
        if mask_rows is not None:
            temporal = mask_rows.loc[mask_rows.representation.eq('R0') & mask_rows['mask'].isin(['B4', 'B5', 'B6']) &
                                     mask_rows.kind.isin(['mask_only', 'mask_only_link'])]
            for row in temporal.itertuples():
                self.notes.append(f'Screen {row.mask} mask-only · {row.status} · {row.reason}.')

    def manuscripts(self):
        ref_id = audit.EXPERIMENT_IDS['I0', 0]
        graph = self.screen.reference if self.screen else None

        def first(ax):
            reference = require_data(graph, 'REFERENCE_GRAPH_UNAVAILABLE')
            audit.require(bool(self.labels), 'GRAPH03_EXACT_LABEL_AUDIT_UNAVAILABLE')
            labels = {k: k for k in reference.communities}
            plots.draw_graph(ax[0, 0], reference, labels, 'nerve', legend=True)
            plots.draw_graph(ax[0, 1], reference, labels, 'lens', legend=True)
            plots.union_sizes(ax[1, 0], reference)
            plots.union_overlap(ax[1, 1], reference)

        def second(ax):
            entries = getattr(self, 'imputation', [])
            audit.require(len(entries) == 6 and all(not isinstance(item, str) for item in entries) and len(self.i3) == 3,
                          'IMPUTATION_DRAW0_OR_MISSFOREST_VALIDATION_INCOMPLETE')
            for i, (panel, (path, labels, match)) in enumerate(zip(ax.flat, entries)):
                plots.draw_graph(panel, path, labels, 'nerve', matches=match, legend=i == 0)
            matches = pd.concat([self.entries[e][2] for e in self.i3], ignore_index=True)
            plots.i3_recovery(ax[2, 0], matches, self.i3)
            rows = robust.stability_rows(self.release, ref_id)
            robust.stability_panel(ax[2, 1], rows)
            ax[2, 1].set_title('Repeated subsampling')
            ax[2, 2].set_axis_off()

        def third(ax):
            weighted = require_data(self.weighted, 'WEIGHTED_SUPPORT_UNAVAILABLE')
            projection = require_data(self.projection, 'B_PATIENT_LEVEL_RECOVERY_UNAVAILABLE')
            magnitude = require_data(self.magnitude, 'B_STORED_MAGNITUDES_UNAVAILABLE')
            core = require_data(self.core, 'C0_CORE_UNAVAILABLE')
            groups = self.groups['C0 vs all non-C0']
            plots.support_panel(ax[0, 0], self.support, weighted, groups)
            plots.audit_missingness((ax[0, 1], ax[0, 2]), self.missingness())
            plots.core_panel((ax[1, 0], ax[1, 1]), self.support['balanced_support', 'CLINICAL'],
                             weighted, (core, groups[0] - core, groups[1]))
            plots.magnitude_panel(ax[1, 2], magnitude)
            plots.changes_panel((ax[2, 0], ax[2, 1]), projection)
            ax[2, 2].set_axis_off()

        def fourth(ax):
            entries = getattr(self, 'c_entries', [])
            audit.require(len(entries) == 3 and all(not isinstance(item, str) for item in entries), 'C_SUBSET_TOPOLOGY_UNAVAILABLE')
            for i, (panel, (topology, labels, match)) in enumerate(zip(ax[0], entries)):
                plots.draw_graph(panel, topology, labels, 'nerve', matches=match, legend=i == 0)
            plots.recovery_panel(ax[1, :2], self.retained, self.recovery)
            plots.overlap_panel(ax[1, 2], self.recovery.loc[self.recovery.cohort.ne('ALL')])

        imputation_ids = [item[0].row.experiment_id for item in getattr(self, 'imputation', []) if not isinstance(item, str)]
        c_ids = [item[0].row.experiment_id for item in getattr(self, 'c_entries', []) if not isinstance(item, str)]
        specs = [
            (1, 'Multidimensional Sjögren disease landscape', 'R0/I0/NATIVE draw 0, 159 patients. C0 is the central '
             'region. Community sizes and intersections count unique patients. The 131 covered patients include 109 '
             'with valid hard assignment. ' + plots.graph_caption('lens'), 2, 2, (10.2, 8.4), first, [ref_id], TOPOLOGY_FILES,
             'reference values/PASS; R0/I0/NATIVE/draw=0; node unions and intersections', 159),
            (2, 'Robustness to missing-data reconstruction', 'R0/NATIVE draw 0 for six estimable methods and all '
             'three MissForest draws for C0/C2; 159 patients per draw. Recovery uses Hungarian Jaccard thresholds. '
             'R0/I0 intervals are the reported descriptive intervals over overlapping refits. ' + plots.graph_caption('nerve'),
             3, 3, (14.7, 13), second, list(dict.fromkeys([*imputation_ids, *getattr(self, 'i3', {})])),
             (*TOPOLOGY_FILES, audit.TABLES['stability']), 'values/PASS; R0/NATIVE; I0/I1/I2/I3/I4/I6 draw=0; I3 draws; final R0/I0 resampling', 159),
            (3, 'Information availability and geometric bias', FIG3_CAPTION, 3, 3, (16.7, 12.4), third, [ref_id],
             (*TOPOLOGY_FILES, *OBSERVATION, *FROZEN_PANEL, *ABC), 'A C0/non-C0 and core; B patient medians in frozen 2D/5D', '159|36'),
            (4, 'Persistence under high-information restrictions', RECOVERY_CAPTION + ' The reference is independently '
             'restricted before matching, and subsets are refitted. ' + plots.graph_caption('nerve'),
             2, 3, (14, 8.7), fourth, c_ids, (*TOPOLOGY_FILES, *OBSERVATION, *FROZEN_PANEL, *ABC),
             'R0/I0/NATIVE ALL, SUPPORT70, SUPPORT80; C0/C2 recovery', '159|107|88'),
        ]
        for number, title, caption, rows, cols, size, draw, ids, sources, filters, n in specs:
            self.catalog.figure(f'Figure {number}', f'{PAPER}/figure_{number}', title, caption,
                                lambda: make_plot(rows, cols, size, draw), experiments=ids, sources=sources,
                                filters=filters, n=n, patient_level=True)

    def run(self):
        if self.screen is not None:
            self.screen_figures()
            self.availability()
        if self.results is not None or self.support is not None:
            self.missingness_figure()
        self.b_figures()
        self.c_figures()
        self.robustness()
        self.manuscripts()
        for graph, labels, matches in self.entries.values():
            self.check('Internal graph ' + graph.row.experiment_id,
                       lambda: self.catalog.graph(graph, labels, matches, self.support, self.weighted))
        if self.match_tables:
            self.catalog.table('community_matching.csv', pd.concat(self.match_tables, ignore_index=True))
        if self.labels:
            self.catalog.table('graph03_label_mapping.csv', pd.DataFrame(self.labels))
        for identifier in (f'{prefix}{i}' for prefix, last in [('A', 6), ('B', 4), ('C', 5)] for i in range(1, last + 1)):
            if not any(row['figure_id'] == identifier for row in self.catalog.rows):
                is_aggregate = identifier in ('A2', 'B1', 'C3', 'C4')
                self.catalog.add(identifier, status='NOT_ESTIMABLE', reason='REQUIRED_SOURCE_OR_FOCAL_REPLAY_UNAVAILABLE',
                                 sources=ABC if is_aggregate else (*TOPOLOGY_FILES, *OBSERVATION, *FROZEN_PANEL),
                                 experiments=[audit.EXPERIMENT_IDS['I0', 0]], patient_level=not is_aggregate)
        self.catalog.original_figures(self.release, self.results)
        self.catalog.notes.extend(self.notes)
        return self.catalog.finish(self.release, self.results, self.labels, self.diagnostics)


def run(release_path=audit.RELEASE, audit_path=audit.OUTPUT, output=OUTPUT):
    release_path, audit_path = Path(release_path).resolve(), Path(audit_path).resolve()
    originals = tuple(stage_destinations(release_path).values())
    output = protected_output(Path(output), (*originals, release_path.parent, audit_path))
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with output_lock(output), threadpool_limits(limits=1):
        return Visualization(release_path, audit_path, output).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, default=audit.RELEASE)
    parser.add_argument('--information-support', type=Path, default=audit.OUTPUT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        complete = run(args.release, args.information_support, args.output)
    except ERRORS as exc:
        print(f'Graph02 visualization blocked: {safe_reason(exc)}', file=sys.stderr)
        return 2
    print(f'Graph02 visualization {"complete" if complete else "partial or blocked"}. Summary: {args.output / SUMMARY}')
    return 0 if complete else 1


if __name__ == '__main__':
    sys.exit(main())
