"""Descriptive views of stored Screen benchmarks and controls."""

import numpy as np
import pandas as pd

from .s02_visualization_data import METHODS, REPRESENTATIONS, audit
from .s02_visualization_plots import PALETTE, box_points, canvas

TABLES, PARQUETS = audit.TABLES, audit.PARQUETS
SCENARIOS = ('MCAR', 'MAR', 'MNAR', 'BLOCK')
ROBUSTNESS = '04_stability_and_consensus'
CONTROLS = '05_negative_controls'


def benchmark_rows(release):
    data = release.read(TABLES['benchmark'])
    return data.loc[data.feature.notna() & data.strategy.eq('FINAL') &
                    pd.to_numeric(data.draw, errors='coerce').notna() & data.scenario.isin(SCENARIOS)].copy()


def held_out(release, *, paired=False):
    data = benchmark_rows(release)
    data = data.loc[data.n_evaluable.gt(0)]
    keys = ['feature', 'fold', 'scenario', 'fraction', 'repeat', 'mask_seed', 'method', 'type']
    numerator = 'n_common_with_I0' if paired else 'n_imputed'
    metrics = [('continuous', 'paired_mae_difference_vs_I0', 'Paired MAE difference'),
               ('binary', 'paired_accuracy_difference_vs_I0', 'Paired accuracy difference'),
               ('ordinal', 'paired_accuracy_difference_vs_I0', 'Paired accuracy difference'),
               ('nominal', 'paired_accuracy_difference_vs_I0', 'Paired accuracy difference')] if paired else [
                   ('continuous', 'normalized_mae', 'Normalized MAE'),
                   ('binary', 'balanced_accuracy', 'Balanced accuracy'),
                   ('ordinal', 'ordinal_mae', 'Ordinal MAE'),
                   ('ordinal', 'weighted_kappa', 'Ordinal weighted κ'),
                   ('nominal', 'macro_f1', 'Macro F1')]
    fields = [field for field in dict.fromkeys([numerator, 'n_evaluable', *(m[1] for m in metrics)]) if field in data]
    data = data.groupby(keys, as_index=False)[fields].mean(numeric_only=True)
    active = [method for method in METHODS if method in set(data.method) and (not paired or method != 'I0')]
    audit.require(len(active) and numerator in data, 'NO_EVALUABLE_BENCHMARK_UNITS')
    metrics = [metric for metric in metrics if metric[0] in set(data.type)]
    audit.require(len(metrics), 'NO_EVALUABLE_BENCHMARK_TYPES')
    fig, axes = canvas(len(metrics), 4, size=(15, 2.9 * len(metrics)))
    for i, (kind, metric, label) in enumerate(metrics):
        for ax, scenario in zip(axes[i], SCENARIOS):
            block = data.loc[data.scenario.eq(scenario) & data.type.eq(kind)]
            values, labels = [], []
            for m in active:
                method = block.loc[block.method.eq(m)]
                subset = method.loc[method[metric].notna() & method[numerator].gt(0)] if metric in block else method.iloc[:0]
                values.append(subset[metric] if metric in subset else [])
                total = method.n_evaluable.sum()
                denominator = subset[numerator].sum()
                label_denom = f'{denominator:.0f} shared' if paired else f'{denominator:.0f}/{total:.0f}'
                labels.append(f'{m}\n{label_denom}' if len(subset) else f'{m}\nNA')
            box_points(ax, values, labels, PALETTE[:len(active)])
            if paired:
                ax.axhline(0, color='.6', lw=.75)
            ax.set(title=f'{scenario} · {kind}', ylabel=label)
            ax.tick_params(axis='x', labelsize=6.5)
    return fig


def dependence(release):
    data = release.read(TABLES['dependence'])
    data = data.loc[data.difference.notna()]
    audit.require(len(data) > 0, 'NO_EVALUABLE_DEPENDENCE_PAIRS')
    fig, axes = canvas(2, 2, size=(10, 7))
    for ax, metric in zip(axes.flat, ('pearson', 'spearman', 'correlation_ratio', 'cramers_v')):
        groups = [(m, g) for m, g in data.loc[data.metric.eq(metric)].groupby('method', sort=True)]
        box_points(ax, [g.difference.abs() for _, g in groups],
                   [f'{m}\nn={len(g)}\nrows≈{g.n_pairs.median():.0f}' for m, g in groups], PALETTE)
        ax.set(title=metric.replace('_', ' ').title(), ylabel='Absolute change in association')
        if not groups:
            ax.text(.5, .5, 'NA', ha='center', transform=ax.transAxes)
    return fig


def provenance(release):
    values = release.read(TABLES['attempts'])
    values = values.loc[values.kind.eq('values') & values.panel.eq('NATIVE') & values.representation.eq('R0') &
                        values.status.eq('PASS'), ['reconstruction_id', 'method', 'draw']].drop_duplicates()
    audit.columns(values, [], ('reconstruction_id',))
    diagnostics = release.read(TABLES['diagnostics'])
    audit.require(set(values.reconstruction_id) <= set(diagnostics.reconstruction_id.dropna()),
                  'BASELINE_RECONSTRUCTION_DIAGNOSTICS_MISSING')
    features = release.read(TABLES['features'])[['feature', 'domain']].drop_duplicates()
    audit.columns(features, [], ('feature',))
    trace = release.read(PARQUETS['imputed']).merge(values, on='reconstruction_id', validate='many_to_one')
    audit.columns(trace, [], ('reconstruction_id', 'patient_id', 'feature'))
    trace = trace.merge(features, on='feature', how='left', validate='many_to_one')
    audit.require(len(trace) and trace.domain.notna().all() and trace.provenance.notna().all(),
                  'BASELINE_IMPUTATION_PROVENANCE_UNAVAILABLE')
    trace['route'] = np.select([trace.provenance.eq('MARGINAL_ABB'), ~audit._flag(trace.imputed, 'imputed')],
                               ['Marginal ABB', 'Unresolved'], default='Primary completion')
    per_draw = trace.groupby(['method', 'draw', 'domain', 'route']).size().unstack(fill_value=0)
    proportions = (per_draw.div(per_draw.sum(axis=1), axis=0)
                   .groupby(['method', 'domain']).mean())
    fig, axes = canvas(2, 3, size=(13, 7.2))
    for ax, (method, block) in zip(axes.flat, proportions.groupby(level='method')):
        counts = trace.loc[trace.method.eq(method)].groupby(['domain', 'draw']).size().groupby(level='domain').mean()
        block = block.droplevel('method').reindex(columns=['Primary completion', 'Marginal ABB', 'Unresolved'], fill_value=0)
        block.plot.barh(stacked=True, color=list(PALETTE[:3]), legend=False, ax=ax)
        ax.set(title=f'{method} · {trace.loc[trace.method.eq(method), "draw"].nunique()} draw(s)',
               xlim=(0, 1), xlabel='Mean share of eligible missing cells', ylabel=None,
               yticklabels=[f'{key.replace("_", " ").title()} ({counts[key]:.0f}/draw)' for key in block.index])
        ax.tick_params(axis='y', labelsize=7)
    for ax in list(axes.flat)[proportions.index.get_level_values('method').nunique():]:
        ax.set_axis_off()
    axes[0, 0].legend(frameon=False, fontsize=7)
    return fig


def coverage(release):
    data = release.read(TABLES['representations'])
    data = data.loc[data.kind.eq('values') & data.panel.eq('NATIVE') & data.status.eq('PASS')]
    nodes = release.read(PARQUETS['nodes'])
    counts = nodes.groupby('experiment_id').node_id.nunique()
    audit.require(len(data) and data.n_nodes.eq(data.experiment_id.map(counts).fillna(0)).all(),
                  'COVERAGE_BENCHMARK_NODE_COUNT_MISMATCH')
    metrics = [('coverage_eligible', 'Covered / eligible'), ('n_assigned', 'Valid hard'),
               ('n_communities', 'Communities'), ('n_nodes', 'Nodes'), ('n_components', 'Components')]
    fig, axes = canvas(len(metrics), 5, size=(15, 11))
    colors = dict(zip(METHODS, (*PALETTE, '#596573')))
    for i, (field, label) in enumerate(metrics):
        for ax, rep in zip(axes[i], REPRESENTATIONS):
            for x, method in enumerate(METHODS):
                values = data.loc[data.representation.eq(rep) & data.method.eq(method), field].dropna()
                ax.scatter(np.full(len(values), x), values, color=colors[method], alpha=.6, s=12)
                if len(values):
                    ax.scatter(x, values.mean(), marker='_', color='black', s=85)
            ax.set(title=rep if i == 0 else '', xticks=range(len(METHODS)), xticklabels=list(METHODS),
                   ylabel=label if rep == 'R0' else '')
            ax.tick_params(axis='x', labelsize=7)
    return fig


def concordance_heatmaps(release, panel):
    data = release.read(TABLES['representations'])
    data = data.loc[data.kind.eq('cross_representation') & data.panel.eq(panel) & data.method.eq('I0')]
    audit.columns(data, [], ('representation', 'target_representation'))
    audit.require(len(data), 'NO_STORED_REPRESENTATION_COMPARISONS')
    ids = list(REPRESENTATIONS)
    fig, axes = canvas(1, 2, size=(11, 5.5))
    for ax, metric in zip(axes[0], ('ari', 'nmi')):
        mat = np.full((len(ids), len(ids)), np.nan)
        for row in data.itertuples():
            i, j = ids.index(row.representation), ids.index(row.target_representation)
            score = getattr(row, metric)
            if row.comparison_status == 'PASS':
                mat[i, j] = mat[j, i] = score
            label = f'{score:.2f}' if np.isfinite(mat[i, j]) else 'NA'
            text = f'{label}\nn={row.n_common:.0f}\n{row.joint_coverage:.0%}'
            for y, x in ((i, j), (j, i)):
                ax.text(x, y, text, ha='center', va='center', fontsize=7,
                        color='white' if np.isfinite(mat[y, x]) and mat[y, x] > .62 else 'black')
        image = ax.imshow(mat, cmap='Blues', vmin=-1 if metric == 'ari' else 0, vmax=1)
        ax.set(title=metric.upper(), xticks=range(len(ids)), yticks=range(len(ids)), xticklabels=ids, yticklabels=ids)
        fig.colorbar(image, ax=ax, shrink=.82)
    return fig


def stability_panel(ax, data):
    for row in data.itertuples():
        if np.isfinite(row.stability):
            low, high = row.ci_low, row.ci_high
            ax.vlines(row.community_id, low, high, lw=1.1, color=PALETTE[0])
            ax.scatter(row.community_id, row.stability, color=PALETTE[0], s=22)
        else:
            ax.text(row.community_id, .14, 'NA', ha='center', fontsize=7)
    ax.set(xticks=data.community_id, xticklabels=[f'C{r.community_id}\n{r.matched_successes}/{r.n_evaluable}/{r.n_requested}'
                                                   for r in data.itertuples()], ylim=(0, 1.05),
           ylabel='Recovery among evaluable refits')
    ax.tick_params(axis='x', labelsize=7)


def stability_rows(release, ref_id, *, source=None):
    data = release.read(TABLES['stability']) if source is None else source
    block = data.loc[data.experiment_id.eq(ref_id) & data.method.eq('repeated_subsampling') & data.phase.eq('final')].copy()
    audit.columns(block, ['stability', 'ci_low', 'ci_high', 'n_evaluable', 'n_requested'], ('community_id',))
    audit.require(len(block), 'NO_REFERENCE_RESAMPLING_RESULTS')
    return block.sort_values('community_id').astype({'community_id': int, 'matched_successes': int,
                                                    'n_evaluable': int, 'n_requested': int, 'n_success': int})


def stability(release, ref_id):
    all_rows = release.read(TABLES['stability'])
    repeated = stability_rows(release, ref_id, source=all_rows)
    draws = all_rows.loc[all_rows.method.eq('IMPUTATION_DRAWS')]
    if len(draws):
        # Interdraw groups are labeled in their own draw-0 anchors.
        draws = audit.columns(draws, ['representation_id', 'imputation_method', 'stability'])
        draws = draws.loc[draws.representation_id.eq('R0')]
    fig, axes = canvas(1, 2, size=(11, 4.3))
    stability_panel(axes[0, 0], repeated)
    first = repeated.iloc[0]
    axes[0, 0].set_title(f'R0/I0/NATIVE repeated subsampling · {first.n_success}/{first.n_requested} successful refits')
    ax = axes[0, 1]
    labels = []
    if len(draws):
        for i, (method, group) in enumerate(draws.groupby('imputation_method')):
            ax.scatter(np.full(len(group), i), group.stability, color=PALETTE[i])
            labels.append(method)
    else:
        ax.text(.5, .5, 'No stored R0 between-draw comparison', transform=ax.transAxes, ha='center')
    ax.set(xticks=range(len(labels)), xticklabels=labels, title='R0 between-draw comparisons',
           ylabel='Recovery vs method-specific draw 0', ylim=(0, 1.05))
    return fig


def consensus(release, level):
    keys = ['level', 'patient_a', 'patient_b']
    matrices = []
    for name in ('consensus', 'support'):
        data = release.read(PARQUETS[name])
        block = data.loc[data.level.eq(level)].copy()
        matrices.append(audit.columns(block, [], keys))
    data = matrices[0].merge(matrices[1], on=keys, validate='one_to_one', how='outer', indicator=True)
    audit.require(len(data) and data._merge.eq('both').all(), 'CONSENSUS_PAIR_KEY_MISMATCH')
    patients = sorted(set(data.patient_a) | set(data.patient_b))
    ids = pd.Index(patients)
    i, j = ids.get_indexer(data.patient_a), ids.get_indexer(data.patient_b)
    audit.require(len(data) == len(ids)*(len(ids)+1)//2 and len(set(zip(np.minimum(i, j), np.maximum(i, j)))) == len(data),
                  'CONSENSUS_INCOMPLETE_OR_DUPLICATE_UNORDERED_PAIRS')
    fig, axes = canvas(2, 2, size=(9, 8))
    for row, kind in enumerate(('hard', 'soft')):
        weight = data[f'{kind}_weight'].to_numpy()
        for col, (values, title) in enumerate(((data[f'co_membership_{kind}'].where(weight > 0), 'Co-membership'),
                                             (pd.Series(weight).where(weight > 0), 'Effective pair weight'))):
            matrix = np.full((len(ids), len(ids)), np.nan)
            matrix[i, j] = matrix[j, i] = values
            ax = axes[row, col]
            image = ax.imshow(matrix, cmap='viridis', vmin=0, vmax=1, interpolation='none')
            ax.set(title=f'{kind.title()} · {title}', xticks=[], yticks=[])
            fig.colorbar(image, ax=ax, shrink=.85)
    return fig


def negative_controls(release):
    data = release.read(TABLES['controls'])
    data = data.loc[data.status.eq('PASS') & data.representation.eq('R0') & data.panel.eq('NATIVE')]
    groups = list(data.groupby('kind'))
    audit.require(groups, 'NO_EVALUABLE_SCREEN_CONTROLS')
    fig, axes = canvas(1, 3, size=(13.5, 4.5))
    for ax, field, ylabel in zip(axes[0], ('ari', 'coverage_eligible', 'n_communities'),
                                ('ARI vs comparison reference', 'Eligible coverage', 'Communities')):
        labels = {'permutation': 'Permuted observed values', 'mask_only': 'Observation mask only',
                  'mask_only_jaccard': 'Observation mask Jaccard', 'observed_distance': 'Observed-distance control'}
        box_points(ax, [g[field] for _, g in groups],
                   [f'{labels.get(k, k.replace("_", " "))}\nn={g[field].notna().sum()}' for k, g in groups], PALETTE)
        ax.tick_params(axis='x', labelrotation=28, labelsize=7)
        ax.set_ylabel(ylabel)
    return fig


def fusion(release):
    data = release.read(TABLES['masks'])
    base = data.loc[data.kind.isin(['fusion', 'fusion_link']) & data.representation.eq('R0') & data.panel.eq('NATIVE')]
    curve = base.loc[base['mask'].eq('B1') & base.method.isin(['I0', 'I1']) & base.status.eq('PASS')]
    audit.require(len(curve), 'NO_EVALUABLE_R0_B1_FUSION')
    fig, axes = canvas(1, 2, size=(10, 4.5))
    for ax, field, label in zip(axes[0], ('coverage_eligible', 'ari'), ('Eligible coverage', 'ARI vs zero weight (w > 0)')):
        for (method, block), color in zip(curve.groupby('method'), PALETTE):
            values = block.loc[block.weight.gt(0)] if field == 'ari' else block
            for _, draw in values.groupby('draw'):
                draw = draw.sort_values('weight')
                ax.plot(draw.weight, draw[field], 'o-', c=color, alpha=.27, ms=3)
            mean = values.groupby('weight')[field].mean()
            ax.plot(mean.index, mean, 'o-', c=color, label=f'{method} draw mean')
        ax.set(ylabel=label, xlabel='B1 observation-mask weight')
        ax.legend(frameon=False, fontsize=8)
    return fig


def geometry(release):
    data = release.read(TABLES['geometry'])
    experiments = release.read(TABLES['attempts'])
    values = experiments.loc[experiments.kind.eq('values') & experiments.status.eq('PASS') & experiments.panel.eq('COMMON')]
    self_stress = data.reference.eq('SELF_DISTANCE') & data.metric.eq('relative_lens_stress')
    data = data.loc[data.experiment_id.isin(values.experiment_id) & (data.reference.isin(values.experiment_id) | self_stress)]
    ablations = release.read(TABLES['ablations'])
    ablations = ablations.loc[ablations.kind.eq('ablation') & ablations.representation.eq('R0') &
                              ablations.panel.eq('NATIVE') & ablations.method.eq('I0')]
    audit.require(len(data) or len(ablations), 'NO_GEOMETRY_OR_ABLATION_EVIDENCE')
    fig, axes = canvas(1, 3, size=(14, 4.7))
    relevant = data.loc[data.metric.isin(['distance_spearman', 'knn_overlap', 'relative_lens_stress', 'lens_procrustes_disparity'])]
    groups = [(label, relevant.loc[relevant.metric.eq(key) & (relevant.k.eq(10) if key == 'knn_overlap' else True)])
              for key, label in [('distance_spearman', 'Distance ρ'), ('knn_overlap', '10-NN overlap'),
                                 ('relative_lens_stress', 'Lens stress'), ('lens_procrustes_disparity', 'Lens Procrustes')]]
    box_points(axes[0, 0], [g.value for _, g in groups],
               [f'{k}\nn={g.value.notna().sum()}' for k, g in groups], PALETTE)
    axes[0, 0].set(title='Between-representation geometry', ylabel='Value (metric-specific units)')
    axes[0, 0].tick_params(axis='x', labelrotation=20, labelsize=7)
    for ax, field, label in zip(axes[0, 1:], ('ari', 'coverage_eligible'), ('ARI vs reference', 'Eligible coverage')):
        for i, row in enumerate(ablations.itertuples()):
            value = getattr(row, field, np.nan)
            if np.isfinite(value) and row.status == 'PASS':
                ax.scatter(i, value, color=PALETTE[0])
            else:
                ax.text(i, .5, str(row.reason).replace('_', ' '), ha='center', wrap=True, fontsize=7)
        ax.set(title='R0/I0/NATIVE source ablation', ylabel=label, xticks=range(len(ablations)),
               xticklabels=ablations.ablation if len(ablations) else [])
    return fig
