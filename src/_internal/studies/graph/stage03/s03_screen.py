"""Prespecified Graph03 analysis of the frozen clinical Screen reference."""
from os.path import relpath
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

import common

from src.studies.graph._pipeline import digest, output_lock, save_table, stage_destinations, stage_outputs, staged_artifact_paths, write_json
from ..stage02.s02_contracts import MANIFEST as COMPANION
from ..stage02.s02_reconstruction_run import MANIFEST
from ..stage02.s02_reporting import save_figure
from .s03_screen_analysis import feature_spec, overlap_map, profile_tables, support_correlations
from .s03_screen_longitudinal import longitudinal
from .s03_screen_release import ENDPOINTS, EXPERIMENT_ID, RELEASE, RELEASE_ID, read_effective, read_screen

PREFIX = '03_graph_screen_'
SUMMARY = PREFIX + 'results.json'
DEFAULT_OUTPUT = common.STUDIES_TABLES_DIR / 'graph' / '03_graph_community_characterization' / 'screen'


def plot_directions(rows, folder, minimum):
    from matplotlib import pyplot as plt

    chosen = rows.loc[rows.kind.ne('nominal')].copy()
    chosen['priority'] = chosen.priority_family.ne('').astype(int) + chosen.feature.isin(ENDPOINTS)
    selected = (chosen[['feature', 'domain', 'priority']].drop_duplicates()
                .sort_values(['domain', 'priority', 'feature'], ascending=[True, False, True])
                .groupby('domain', sort=False).head(2))
    names = selected.feature.tolist()
    labels = ['C1', 'C2', 'C3', 'C4']
    chosen['visible'] = chosen[['n_left', 'n_right']].min(axis=1).ge(minimum)
    binary = chosen.kind.eq('binary')
    if binary.any():
        for side in ('left', 'right'):
            events = chosen[f'{side}_count']
            rest = chosen[f'n_{side}'] - events
            chosen['visible'] &= ~binary | ((events.ge(minimum) | events.eq(0)) & (rest.ge(minimum) | rest.eq(0)))
    effects = chosen.get('signed_effect', pd.Series(np.nan, index=chosen.index))
    values = chosen.assign(plot=effects.where(chosen.visible)).pivot(index='feature', columns='contrast', values='plot')
    grid = values.reindex(index=names, columns=labels)
    fig, ax = plt.subplots(figsize=(10, max(4, len(names)*.35+1.8)), layout='constrained')
    colors = plt.get_cmap('RdBu_r').with_extremes(bad='#e2e6e9')
    im = ax.imshow(grid, cmap=colors, vmin=-1, vmax=1, aspect='auto')
    counts = rows.drop_duplicates('contrast').set_index('contrast')
    community_labels = [f"{label} (n={counts.at[label, 'n_left_total']})\n{counts.at[label, 'n_shared_total']} en común con C0"
                        for label in labels]
    ax.grid(False)
    ax.set(xticks=range(len(labels)), xticklabels=community_labels, yticks=range(len(names)),
           yticklabels=[f'{row.domain}  ·  {row.feature}' for row in selected.itertuples()],
           title='Direcciones clínicas respecto a C0')
    for i, name in enumerate(names):
        for j, label in enumerate(labels):
            value = grid.at[name, label]
            if np.isfinite(value):
                ax.text(j, i, f'{value:+.2f}' if abs(value) >= .005 else '0.00', ha='center', va='center', color='white' if abs(value) > .55 else '#222222')
    bar = fig.colorbar(im, ax=ax, shrink=.76)
    bar.set_label("Delta de Cliff o diferencia de prevalencia")
    ax.set_xlabel('Gris indica que no se muestra un efecto por disponibilidad o tamaño de celda')
    save_figure(fig, folder, PREFIX + 'directions')


def run(validation, *, graph02_release=None, effective_input=None, root=None, preflight_only=False):
    release = Path(graph02_release or RELEASE).resolve()
    if release.name in (MANIFEST, COMPANION):
        release = release.parent
    output = Path(root or DEFAULT_OUTPUT).resolve()
    if root is None and preflight_only:
        output = common.STUDIES_QC_DIR / DEFAULT_OUTPUT.relative_to(common.STUDIES_TABLES_DIR)
    destinations = stage_destinations(output, include_figures=not preflight_only)
    figure_prefix = Path(relpath(destinations.get('figures', output), output))
    if any(path.is_relative_to(release) or release.is_relative_to(path)
           for path in destinations.values()):
        raise ValueError('GRAPH03_SCREEN_OUTPUT_OVERLAPS_GRAPH02')
    if not release.is_dir():
        raise FileNotFoundError(f'Frozen Graph02 Screen release is unavailable: {release}')
    with output_lock(release, shared=True), stage_outputs(destinations, lambda _, name: name.startswith(PREFIX),
                                   failure=('stage', PREFIX + 'failure.json'), completion=output / SUMMARY,
                                   diagnostic=preflight_only) as staging:
        folder = staging['stage']
        manifest_sha = digest(release / MANIFEST)
        companion_sha = digest(release / COMPANION)
        inputs = read_screen(release)
        qc = dict(status='PASS', frozen_release_id=RELEASE_ID, experiment_id=EXPERIMENT_ID,
                  graph02_release_sha256=manifest_sha, graph02_companion_sha256=companion_sha,
                  n_cohort=len(inputs.baseline), n_mapper_covered=len(inputs.contrasts['covered'][0] | inputs.contrasts['covered'][1]),
                  n_uncovered=len(inputs.contrasts['principal'][1] - inputs.contrasts['covered'][1]),
                  community_mapping=inputs.mapping,
                  contrasts=[dict(contrast=key, n_focal=len(left), n_comparator=len(right),
                                  membership='frozen_hard_assignment' if key == 'hard' else 'frozen_node_union')
                             for key, (left, right) in inputs.contrasts.items()])
        write_json(folder / (PREFIX + ('preflight.json' if preflight_only else 'input_qc.json')), qc)
        status = 'PREFLIGHT_ONLY'
        if not preflight_only:
            # Produce the instrument map before reading either outcome.
            save_table(folder / (PREFIX + 'instrument_overlap.csv'), overlap_map(inputs.features))
            baseline, master, source_status = read_effective(inputs, effective_input)
            spec = feature_spec(inputs.features)
            profiles, directions = profile_tables(
                baseline, spec, inputs.contrasts, inputs.communities, seed=inputs.release.manifest['seed'],
                replicates=validation['effect_ci_replicates'], minimum=validation['minimum_group_patients'])
            followup, models, n_missing_date = longitudinal(master, baseline, inputs.contrasts, source_status, validation)
            tables = dict(baseline=profiles, direction_profile=directions, support_centrality=support_correlations(inputs),
                          longitudinal_followup=followup, longitudinal_models=models)
            for name, table in tables.items():
                save_table(folder / (PREFIX + name + '.csv'), table)
            matplotlib.use('Agg')
            figure_dir = staging.get('figures', folder)
            plot_directions(directions, figure_dir, validation['minimum_group_patients'])
            status = 'COMPLETE' if models.status.eq('EXPLORATORY').all() else 'COMPLETE_WITH_LIMITATIONS'
            write_json(folder / SUMMARY, dict(execution_status=status, **qc, effective_status=source_status,
                n_frozen_constructs=len(inputs.features), n_r0_input_constructs=int(inputs.features.in_r0_input_panel.sum()),
                n_models_estimated=int(models.status.eq('EXPLORATORY').sum()), n_models_planned=len(models),
                n_clinical_episodes_without_usable_date=n_missing_date,
                longitudinal_date_basis='linked clinical episode date, instrument collection time unavailable in Effective',
                interpretation=[
                    'C0 denotes an exploratory central region of the phenotype space.',
                    'The main complement includes 28 patients outside Mapper coverage.',
                    'Baseline ESSDAI/ESSPRI share clinical content with discovery constructs.',
                    'Observed future changes were outside discovery and remain subject to clinical overlap and follow-up selection.',
                    'Intervals condition on frozen membership and are pointwise and exploratory.',
                ], artifacts=staged_artifact_paths(folder, figure_dir, figure_prefix)))
        if digest(release / MANIFEST) != manifest_sha or digest(release / COMPANION) != companion_sha:
            raise ValueError('FROZEN_SCREEN_MANIFEST_CHANGED_DURING_GRAPH03')
    print(f'Graph03 Screen {status}; results: {output}')
    return {'run_dir': output, 'execution_status': status, 'manifest': None if preflight_only else output / SUMMARY}
