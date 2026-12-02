"""Graph02 renderers. The drawing functions also serve as manuscript panels."""

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .s02_visualization_data import audit

PALETTE = ('#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00', '#6F4E9C')
NEUTRALS = ('#77808C', '#424B55', '#A9A49C')
CLASS_COLORS = (PALETTE[0], '#747B86')
GEOMETRIES = ('lens_2d', 'embedding_retained')
GEOMETRY_LABELS = ('PC1–PC2', 'Retained PCA (5D)')
DISTANCES = {'center': 'Global center', 'C0_nearest_node': 'Nearest C0 node', 'C0_union_center': 'C0 union centroid'}
SUPPORT_LABELS = ('Observed cells', 'Clinical domains', 'R0-weighted')
DOMAIN_LABELS = dict(ALL='All', SYSTEMIC_LABS='Systemic labs', IMMUNOLOGY='Immunology', SYMPTOMS_QOL='Symptoms / QoL',
                     GLANDULAR='Glandular', IMAGING='Imaging', HISTOPATHOLOGY='Histopathology', DEMOGRAPHY='Demography')
NODE_AREA = 6
EDGE_WIDTH = .24


def canvas(rows=1, cols=1, *, size=(8, 4)):
    return plt.subplots(rows, cols, figsize=size, squeeze=False, layout='constrained')


def document(fig, title, caption):
    fig.suptitle(title, fontsize=14, fontweight='bold')
    # Reserve a grid row for the caption so it stays clear of legends and axis labels.
    from textwrap import fill
    text = fill(caption, width=int(fig.get_figwidth() * 14))
    fig.get_layout_engine().set(h_pad=.10)
    # A figure-level legend participates in constrained layout.
    fig.legend(handles=[Line2D([], [], linestyle='none')], labels=[text], loc='outside lower center',
               handlelength=0, handletextpad=0, frameon=False, fontsize=8)
    return fig


def graph_positions(graph, view):
    if view == 'lens':
        return {node: graph.lens.loc[sorted(members)].mean().to_numpy() for node, (_, members) in graph.nodes.items()}
    # Use a common deterministic topology-only layout for all panels.
    return nx.spring_layout(graph.nerve, seed=42, weight='n_intersection')


def node_color(local, labels):
    ref = labels.get(local)
    return PALETTE[ref % len(PALETTE)] if ref is not None else NEUTRALS[local % len(NEUTRALS)]


def legend_graph(ax, labels, view, *, with_colors=True):
    handles = [Line2D([], [], linestyle='none', marker='o', markersize=np.sqrt(NODE_AREA * n),
                      markerfacecolor='white', markeredgecolor='.35', label=f'{n}') for n in (5, 20)]
    handles += [Line2D([], [], color='.45', lw=EDGE_WIDTH * n, label=str(n)) for n in (1, 5)]
    if view == 'lens':
        handles += [Line2D([], [], marker=marker, ls='none', color=color, label=label)
                    for marker, color, label in [('x', '.55', 'Uncovered'),
                                                  ('o', '#C1C7CF', 'Covered, no valid hard')]]
    handles += [Line2D([], [], marker='s', ls='none', color=node_color(c, labels), label=f'C{c}')
                for c in sorted(labels)] if with_colors else []
    ax.legend(handles=handles, title='Node size / edge overlap (patients)' + (' / reference color' if with_colors else ''),
              fontsize=7, title_fontsize=7, frameon=False, ncol=min(6, len(handles)), loc='best')


def draw_graph(ax, graph, labels, view, *, matches=None, support=None, pcs=None, legend=False):
    pos = graph_positions(graph, view)
    if view == 'lens':
        no_hard = graph.covered - set(graph.hard.index)
        uncovered = set(graph.lens.index) - graph.covered
        for patients, marker, color in [(no_hard, 'o', '#C1C7CF'), (uncovered, 'x', '.55')]:
            ax.scatter(*graph.lens.loc[sorted(patients)].to_numpy().T, c=color, marker=marker, s=11, zorder=1)
        for local, hard in graph.hard.groupby(graph.hard):
            ax.scatter(*graph.lens.loc[hard.index].to_numpy().T, c=node_color(int(local), labels),
                       alpha=.3, s=9, zorder=1)
        axes = ('PC1', 'PC2') if graph.row.representation in ('R0', 'R1') else ('Lens 1', 'Lens 2')
        ax.set(xlabel=axes[0], ylabel=axes[1])
    else:
        ax.set_axis_off()
    ax.set_aspect('equal', adjustable='box')
    if view == 'nerve':
        ax.set(xlim=(-1.13, 1.13), ylim=(-1.13, 1.13))
    for a, b, data in graph.nerve.edges(data=True):
        ax.plot(*np.stack((pos[a], pos[b])).T, color='#657281', alpha=.75,
                lw=EDGE_WIDTH * data['n_intersection'], zorder=2)
    for node, (local, members) in graph.nodes.items():
        color = node_color(local, labels)
        if support is not None:
            value = support.reindex(sorted(members)).median()
            color = mpl.colormaps['viridis'](value) if pd.notna(value) else '#C1C7CF'
        ax.scatter(*pos[node], s=NODE_AREA * len(members), c=[color], ec='white', lw=.35, alpha=.9, zorder=3)
        if matches is not None and local not in labels:
            ax.annotate(f'c{local}', pos[node], ha='center', va='center', fontsize=5.5,
                        color='white' if color != NEUTRALS[-1] else 'black', zorder=4)

    stats = (f'Covered {len(graph.covered)}/{len(graph.lens)} · valid hard {len(graph.hard)}\n'
             f'{len(graph.nodes)} nodes · {graph.nerve.number_of_edges()} edges · '
             f'{len(graph.communities)} groups ({graph.supported} supported)')
    if pcs:
        stats += f' · {pcs} PCs'
    ax.set_title(f'{graph.title}\n{stats}', fontsize=8.5)
    if matches is not None:
        annotations = []
        for c, members in sorted(graph.communities.items()):
            chosen = matches.loc[matches.candidate.eq(c) & matches.assigned]
            label = f'c{c} (n={len(members)})'
            if len(chosen):
                row = chosen.iloc[0]
                label += f' → C{int(row.reference)} J={row.jaccard:.2f}'
                if row.status != 'RECOVERED':
                    label += '*'
            annotations.append(label)
        lines = [' · '.join(annotations[i:i + 2]) for i in range(0, len(annotations), 2)]
        if view == 'nerve':
            ax.text(.02, .02, '\n'.join(lines), transform=ax.transAxes, va='bottom', fontsize=6.5,
                    bbox=dict(fc='white', ec='none', alpha=.82), zorder=4)
        elif lines:
            ax.set_xlabel(ax.get_xlabel() + '\n' + '\n'.join(lines), fontsize=7.5)
    if legend:
        legend_graph(ax, dict(enumerate(range(6))), view, with_colors=support is None)


def panel_graphs(entries, view, cols, *, pcs=None):
    rows = int(np.ceil(len(entries) / cols))
    fig, axes = canvas(rows, cols, size=(4.4 * cols, 4.45 * rows))
    for i, (ax, item) in enumerate(zip(axes.flat, entries)):
        if isinstance(item, str):
            ax.set_axis_off()
            ax.text(.5, .5, item, ha='center', va='center', wrap=True, transform=ax.transAxes)
        else:
            graph, labels, matches = item
            draw_graph(ax, graph, labels, view, matches=matches, pcs=(pcs or {}).get(graph.cohort), legend=i == 0)
    for ax in list(axes.flat)[len(entries):]:
        ax.set_axis_off()
    return fig


def graph_caption(view):
    explanation = ('The spring layout shows topology.' if view == 'nerve'
                   else 'Coordinates are the stored or replayed lens. Node positions are patient centroids. Axes use equal physical scale within each fit.')
    return (f'{explanation} Node areas count unique members and edge widths count shared patients. '
            'Coverage uses the node union. Asterisks indicate assigned matches below Jaccard .50. '
            'Only recovered candidates inherit reference colors. Gray nodes are labeled with their local community. '
            'Community membership can overlap.')


def box_points(ax, values, labels, colors, *, means=False):
    rng = np.random.default_rng(42)
    for i, (value, color) in enumerate(zip(values, colors), 1):
        value = pd.Series(value).dropna().to_numpy()
        if not len(value):
            continue
        box = ax.boxplot(value, positions=[i], widths=.48, showmeans=means, showfliers=False, patch_artist=True)
        box['boxes'][0].set(fc=color, ec=color, alpha=.22)
        box['medians'][0].set(color=color)
        ax.scatter(i + rng.uniform(-.17, .17, len(value)), value, color=color, s=8, alpha=.40, zorder=3)
    ax.set_xticks(range(1, len(labels) + 1), labels)


def support_panel(ax, support, weighted, groups):
    series = [support['observation', 'ALL'], support['balanced_support', 'CLINICAL'], weighted]
    values = [100 * item.reindex(sorted(group)) if item is not None else [] for item in series for group in groups]
    box_points(ax, values, [''] * len(values), CLASS_COLORS * 3, means=True)
    ax.set_xticks((1.5, 3.5, 5.5), SUPPORT_LABELS)
    handles = [Line2D([], [], marker='o', ls='none', color=color, label=f'{label} (n={len(group)})')
               for label, group, color in zip(('C0', 'Non-C0'), groups, CLASS_COLORS)]
    ax.legend(handles=handles, loc='lower left', frameon=False, ncol=2, fontsize=7)
    ax.tick_params(axis='x', labelsize=7)
    ax.set(ylabel='Information support (%)', ylim=(0, 105))
    if weighted is None:
        ax.text(5.5, 50, 'R0 replay unavailable', ha='center', fontsize=8)


def audit_missingness(axes, aggregate):
    ax, smd = axes
    domains = list(DOMAIN_LABELS)
    yy = np.arange(len(domains))
    ax.barh(yy - .18, 100 * aggregate.left_mean, height=.34, label='C0 (n=71)', color=CLASS_COLORS[0])
    ax.barh(yy + .18, 100 * aggregate.right_mean, height=.34, label='Non-C0 (n=88)', color=CLASS_COLORS[1])
    ax.set(yticks=yy, yticklabels=list(DOMAIN_LABELS.values()), xlabel='Mean missingness (% of source cells)')
    ax.invert_yaxis()
    ax.legend(frameon=True, fontsize=8)
    smd.axvline(0, color='.55')
    for x in (-.20, .20):
        smd.axvline(x, color='.65', ls='--', lw=.8)
    finite = np.isfinite(aggregate.smd)
    smd.scatter(aggregate.smd[finite], yy[finite], color=PALETTE[0])
    for i in yy[~finite]:
        smd.text(0, i, 'NA' if pd.isna(aggregate.smd.iloc[i]) else 'Constant separation', ha='center', fontsize=8)
    smd.set(yticks=yy, yticklabels=list(DOMAIN_LABELS.values()), xlabel='Signed SMD (C0 minus non-C0)')
    smd.invert_yaxis()


def observation_heatmap(ax, obs, support, c0):
    domains = [(key, obs.domains[key]) for key in DOMAIN_LABELS if key != 'ALL']
    names = [name for _, block in domains for name in block]
    order = sorted(obs.observed.index, key=lambda patient: (patient not in c0,
                   -support['balanced_support', 'CLINICAL'].at[patient], patient))
    observed = obs.observed.loc[order, names].to_numpy()
    applicability = obs.applicability.loc[order, names]
    matrix = np.select([observed, applicability.eq('UNKNOWN'), applicability.eq('NOT_APPLICABLE')], [3, 2, 1])
    image = ax.imshow(matrix, cmap=ListedColormap(['#E7EBF0', '#4F5967', '#E69F00', '#0072B2']),
                      vmin=-.5, vmax=3.5, aspect='auto', interpolation='none')
    boundaries = np.r_[0, np.cumsum([len(block) for _, block in domains])]
    for boundary in boundaries[1:-1]:
        ax.axvline(boundary - .5, color='white', lw=.7)
    ax.axhline(len(c0) - .5, color='black', lw=.7)
    ax.set(xticks=(boundaries[1:] + boundaries[:-1] - 1) / 2,
           xticklabels=[DOMAIN_LABELS[key] for key, _ in domains], yticks=[len(c0)/2, (len(c0)+len(order))/2],
           yticklabels=[f'C0 ({len(c0)})', f'Non-C0 ({len(order)-len(c0)})'], xlabel='Source variables by domain')
    ax.tick_params(axis='x', labelrotation=55, labelsize=7)
    cbar = ax.figure.colorbar(image, ax=ax, ticks=range(4))
    cbar.ax.set_yticklabels(['Missing', 'Structural', 'Unknown applicability', 'Observed'])


def support_distance(ax, support, distances, groups, name):
    def rho(frame):
        return spearmanr(frame.support, frame.distance).statistic if len(frame) >= 3 and frame.nunique().min() > 1 else np.nan

    paired = pd.DataFrame({'support': support, 'distance': distances}).dropna()
    for label, group, color in zip(('C0', 'Non-C0'), groups, CLASS_COLORS):
        block = paired.loc[paired.index.isin(group)]
        ax.scatter(100 * block.support, block.distance, s=13, alpha=.60, color=color,
                   label=f'{label} (n={len(block)}, ρ={rho(block):.2f})'.replace('nan', 'NA'))
    ax.set(xlabel='Balanced clinical support (%)', ylabel='Radial distance',
           title=f'{name} · all n={len(paired)}, ρ={rho(paired):.2f}'.replace('nan', 'NA'))
    ax.legend(frameon=False, fontsize=8)


def core_panel(axes, balanced, weighted, groups):
    labels = [f'{name}\nn={len(group)}' for name, group in zip(('C0 core', 'C0 periphery', 'Non-C0'), groups)]
    for ax, values, title in zip(axes, (balanced, weighted), ('Clinical domains', 'R0-weighted')):
        if values is None:
            ax.text(.5, .5, 'R0 replay unavailable', ha='center', transform=ax.transAxes)
            ax.set_axis_off()
            continue
        box_points(ax, [100 * values.reindex(sorted(group)) for group in groups], labels,
                   (PALETTE[0], PALETTE[2], CLASS_COLORS[1]), means=True)
        ax.set(ylabel='Information support (%)', title=title, ylim=(0, 105))


def magnitude_panel(ax, values):
    observed, masked = map(np.asarray, zip(*values))
    x = np.arange(2)
    a = ax.bar(x - .19, observed, width=.36, label='Observed difference of group means', color=PALETTE[0])
    b = ax.bar(x + .19, masked, width=.36, label='Magnitude of median patient change', color=PALETTE[1])
    for bars in (a, b):
        ax.bar_label(bars, fmt='%.3f', padding=2, fontsize=8)
    ax.set(xticks=x, xticklabels=GEOMETRY_LABELS, ylabel='Radial distance (within geometry)', ylim=(0, max(observed)*1.27))
    ax.legend(frameon=False, fontsize=7)


def displacement(ax, graph, projection):
    ax.scatter(*graph.lens.to_numpy().T, c='#A9B5C3', s=8, alpha=.55, label='Reference patients')
    points = [(point, len(graph.nodes[node][1])) for node, point in graph_positions(graph, 'lens').items()
              if graph.nodes[node][0] == 0]
    xy, counts = zip(*points)
    ax.scatter(*np.array(xy).T, c=PALETTE[0], s=NODE_AREA * np.array(counts), alpha=.35, ec='white', label='C0 node centroids')
    before = projection[['before_PC1', 'before_PC2']].to_numpy()
    delta = projection[['after_PC1', 'after_PC2']].to_numpy() - before
    ax.quiver(*before.T, *delta.T, color=PALETTE[4], angles='xy', scale_units='xy', scale=1,
              width=.0023, minlength=0, label='Patient displacement')
    ax.scatter(*before.T, c=PALETTE[4], s=7)
    ax.set(xlabel='PC1', ylabel='PC2', title=f'{len(projection)} receivers; vectors at actual scale', aspect='equal')
    ax.legend(frameon=False, fontsize=8)


def changes_panel(axes, projection):
    for ax, geometry, title in zip(axes, GEOMETRIES, GEOMETRY_LABELS):
        values = [projection[f'delta_{geometry}_{key}'] for key in DISTANCES]
        box_points(ax, values, ['Global\ncenter', 'Nearest\nC0 node', 'C0 union\ncentroid'], PALETTE[:3])
        stats = [f'{v.median():+.3f} [{v.quantile(.25):+.3f}, {v.quantile(.75):+.3f}]' for v in values]
        ax.set(ylabel='Distance after − before', title=f'{title} · n={len(projection)}')
        ax.set_xticks((1, 2, 3), [f'{label}\n{stat}' for label, stat in
                                  zip(('Global center', 'Nearest C0 node', 'C0 union centroid'), stats)], fontsize=7)
        ax.set_xlabel('Patient-level median [Q1, Q3]')
        ax.axhline(0, color='.55', lw=.8)


def dose_panel(axes, projection):
    for row, (geometry, title) in enumerate(zip(GEOMETRIES, GEOMETRY_LABELS)):
        for col, (metric, label) in enumerate(DISTANCES.items()):
            ax = axes[row][col]
            ax.scatter(100 * projection.delta_support_CLINICAL, projection[f'delta_{geometry}_{metric}'],
                       color=PALETTE[col], s=16, alpha=.65)
            ax.axhline(0, color='.55', lw=.8)
            ax.set(title=f'{title} · {label}', xlabel='Support after − before (pp)', ylabel='Distance after − before')


def recovery_panel(axes, retained, matched):
    labels = retained.index.tolist()
    x = np.arange(len(labels))
    ax, score = axes
    ax.bar(x, retained.n_c0, color=PALETTE[0], label='Original C0')
    ax.bar(x, retained.n_non_c0, bottom=retained.n_c0, color=CLASS_COLORS[1], label='Original non-C0')
    ax.set(xticks=x, xticklabels=labels, ylabel='Patients retained')
    ax.legend(frameon=False, fontsize=8)
    score.axhline(audit.MATCH_THRESHOLD, color='.52', ls='--', lw=.85)
    for offset, group in [(-.08, 0), (.08, 2)]:
        data = matched.loc[matched.community.eq(group)].set_index('cohort').reindex(labels)
        score.scatter(x + offset, data.jaccard, color=PALETTE[group], label=f'C{group}')
        for i, value in enumerate(data.jaccard):
            if pd.notna(value):
                score.annotate(f'{value:.2f}', (x[i]+offset, value), xytext=(0, 6), textcoords='offset points',
                               fontsize=7, ha='center')
    score.set(xticks=x, xticklabels=labels, ylim=(0, 1.16), ylabel='Jaccard vs eligible reference')
    score.legend(frameon=False, fontsize=8)


def overlap_panel(ax, rows):
    x = np.arange(len(rows))
    common = rows.n_intersection.to_numpy(dtype=float)
    other = rows.n_reference_retained.to_numpy(dtype=float) - common
    new = rows.n_candidate.fillna(0).to_numpy(dtype=float) - common
    excluded = rows.n_original.to_numpy(dtype=float) - rows.n_reference_retained.to_numpy(dtype=float)
    bottom = np.zeros(len(rows))
    for values, color, label in zip((common, other, new, excluded), (PALETTE[0], '#A9C4D6', PALETTE[1], '#D7DCE2'),
                                    ('Intersection', 'Eligible original only', 'Candidate only', 'Excluded original')):
        bar = ax.bar(x, values, bottom=bottom, color=color, label=label)
        ax.bar_label(bar, labels=[str(int(n)) if n > 0 else '' for n in values], label_type='center', fontsize=7)
        bottom += values
    ax.set(xticks=x, xticklabels=[f'{r.cohort}\nC{int(r.community)}' for r in rows.itertuples()], ylabel='Patients')
    ax.tick_params(axis='x', labelsize=7)
    ax.legend(fontsize=7, frameon=False, ncol=2)


def i3_recovery(ax, matches, draws):
    for group in (0, 2):
        selected = matches.loc[matches.reference.eq(group) & matches.assigned]
        xx, yy = [], []
        for exp, draw in draws.items():
            row = selected.loc[selected.experiment_id.eq(exp)]
            if row.empty:
                continue
            r = row.iloc[0]
            xx.append(draw)
            yy.append(r.jaccard)
            ax.annotate(f'{r.jaccard:.3f}\n{r.n_intersection}/{r.n_reference}/{r.n_candidate}',
                        (draw, r.jaccard), xytext=(0, 8 if group == 0 else -22), textcoords='offset points',
                        fontsize=7, ha='center')
        ax.plot(xx, yy, 'o-', color=PALETTE[group], label=f'C{group} ({sum(v >= .5 for v in yy)}/{len(draws)} recovered)')
    ax.axhline(.50, color='.55', ls='--', lw=.8)
    ax.set(xlim=(-.25, 2.25), ylim=(.25, .76), xticks=(0, 1, 2), xlabel='MissForest draw', ylabel='Jaccard')
    ax.legend(loc='upper left', frameon=False, fontsize=8)


def matching_matrix(ax, rows, title):
    scores = rows.pivot(index='reference', columns='candidate', values='jaccard')
    image = ax.imshow(scores, vmin=0, vmax=1, cmap='Blues', aspect='auto')
    for r in rows.itertuples(index=False):
        i, j = scores.index.get_loc(r.reference), scores.columns.get_loc(r.candidate)
        mark = '✓' if r.status == 'RECOVERED' else '*' if r.assigned else ''
        text = 'NA' if pd.isna(r.jaccard) else f'{r.jaccard:.2f}{mark}\n{r.n_intersection}/{r.n_union}'
        ax.text(j, i, text, color='white' if r.jaccard > .56 else 'black', ha='center', va='center', fontsize=6.5)
    ax.set(title=title, xlabel='Candidate local community (size)', ylabel='Eligible reference (size)',
           xticks=range(len(scores.columns)), yticks=range(len(scores.index)),
           xticklabels=[f'c{k} ({rows.loc[rows.candidate.eq(k), "n_candidate"].iloc[0]})' for k in scores.columns],
           yticklabels=[f'C{k} ({rows.loc[rows.reference.eq(k), "n_reference"].iloc[0]})' for k in scores.index])
    return image


def union_sizes(ax, graph):
    labels = sorted(graph.communities)
    sizes = [len(graph.communities[c]) for c in labels]
    bars = ax.bar(labels, sizes, color=[node_color(c, {c: c}) for c in labels])
    ax.bar_label(bars, fontsize=8)
    ax.set(xlabel='Reference community', ylabel='Unique node-union members',
           xticks=labels, xticklabels=[f'C{c}' for c in labels], ylim=(0, max(sizes)*1.20))


def union_overlap(ax, graph):
    labels = sorted(graph.communities)
    matrix = np.array([[len(graph.communities[a] & graph.communities[b]) for b in labels] for a in labels])
    image = ax.imshow(matrix, cmap='Blues')
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            n = matrix[i, j]
            ax.text(j, i, str(n), ha='center', va='center', color='white' if n > matrix.max()*.54 else 'black', fontsize=8)
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=[f'C{c}' for c in labels],
           yticklabels=[f'C{c}' for c in labels], title='Shared patients across node unions')
    ax.figure.colorbar(image, ax=ax, label='Patients')
