"""Held-out clinical profiles and the corrected frozen Graph03 direction plot."""
import re

import numpy as np
import pandas as pd

from ..stage02.s02_reconstruction_data import child_seed
from .s03_screen_analysis import feature_spec, prepare_values, profile, profile_tables
from .s03_screen_longitudinal import longitudinal
from .s03_screen_release import ENDPOINTS

FIGURE = 'demography_ablation_directions_en'
SUPPORT = 'balanced_clinical_information_support'
SUPPORT_DEFINITION = ('Unweighted mean across evaluable clinical domains of observed constructs divided by '
                      'constructs not marked NOT_APPLICABLE, using only retained constructs. '
                      'Unknown applicability remains in the denominator.')


def clinical_profiles(inputs, baseline, support, candidate, follow_up, minimum, replicates, seed):
    features = feature_spec(inputs.features)
    features.loc[SUPPORT] = dict(kind='continuous', domain='CLINICAL', units='fraction',
                                 in_r0_input_panel=False, priority_family='')
    baseline = baseline.assign(**{SUPPORT: support})
    spec = follow_up['restricted_features']
    jobs = [('reference', name, 'C0', 'complement', inputs.contrasts[name], spec)
            for name in follow_up['restricted_contrasts']]
    c0, covered_other = inputs.contrasts['covered']
    _, rest = inputs.contrasts['principal']
    uncovered = rest - covered_other
    partition = [('C0', c0), ('covered non-C0', covered_other), ('uncovered', uncovered)]
    for i, (left_label, left) in enumerate(partition):
        for right_label, right in partition[i+1:]:
            jobs.append(('reference', 'three_way_coverage_partition', left_label, right_label, (left, right),
                         ['lab__igg__value', 'lab__igg_total__value']))
    if candidate is not None:
        # SGUS has modality-specific source constructs in the Effective baseline.
        sgus = [name for name in inputs.features.index if name.startswith('ext__sgus_')]
        names = list(dict.fromkeys([*spec, *follow_up['additional_recovered_features'], *sgus, SUPPORT]))
        jobs += [('reference', 'principal_full_profile', 'C0', 'complement', (c0, rest), names),
                 ('ablation', 'principal_full_profile', 'matched candidate', 'complement',
                  (candidate, set(baseline.index) - candidate), names)]
    selected = [name for name in features.index if any(name in job[-1] for job in jobs)]
    values = prepare_values(baseline, features.loc[selected])
    rows = []
    sensitive_nominal = set()
    for fit, contrast, left_label, right_label, (left, right), names in jobs:
        for name in names:
            common = dict(fit=fit, contrast=contrast, left_group=left_label, right_group=right_label, feature=name)
            if name not in values:
                rows.append(dict(**common, status='NOT_ESTIMABLE', reason='FROZEN_FEATURE_UNAVAILABLE'))
                continue
            meta = features.loc[name].copy()
            if fit == 'ablation' and meta.domain == 'DEMOGRAPHY':
                meta['in_r0_input_panel'] = False
            observed = values[name]
            levels = ([1.] if meta.kind == 'binary' else
                      (sorted(observed.dropna().unique()) or [None]) if meta.kind == 'nominal' else [None])
            for level in levels:
                label = 'principal' if contrast == 'principal_full_profile' else contrast
                profile_seed = child_seed(seed, 'Graph03', label, name, level)
                effect = profile(observed, meta, left, right, profile_seed, replicates, minimum, level)
                n_left, n_right = effect['n_left'], effect['n_right']
                n_missing = [len(left) - n_left, len(right) - n_right]
                small = min(n_left, n_right) < minimum or any(0 < n < minimum for n in n_missing)
                if meta.kind in ('binary', 'nominal') and min(n_left, n_right) > 0:
                    event_counts = [effect['left_count'], effect['right_count']]
                    if min(event_counts + [n_left-event_counts[0], n_right-event_counts[1]]) < minimum:
                        sensitive_nominal.add(name)
                row = dict(**common, kind=meta.kind, domain=meta.domain, units=meta.units,
                           n_left_total=len(left), n_right_total=len(right),
                           definition=SUPPORT_DEFINITION if name == SUPPORT else '')
                if small:
                    row.update(status='NOT_ESTIMABLE' if min(n_left, n_right) < minimum else 'WITHHELD',
                               reason='INSUFFICIENT_OBSERVED_SUPPORT' if min(n_left, n_right) < minimum
                               else 'PROTECTED_MISSINGNESS_CELL')
                else:
                    row.update(effect, n_left_missing=n_missing[0], n_right_missing=n_missing[1])
                rows.append(row)
    for i, row in enumerate(rows):
        if row['feature'] in sensitive_nominal:
            rows[i] = {k: row[k] for k in ('fit', 'contrast', 'left_group', 'right_group', 'feature', 'kind', 'domain', 'units')} | {
                'status': 'WITHHELD', 'reason': 'PROTECTED_CATEGORY_OR_LINKED_COMPLEMENT'}
    return rows


def primary_longitudinal(master, baseline, inputs, candidate, decision, source_status, validation):
    if candidate is None:
        reason = 'MATCHED_REGION_NOT_ESTIMABLE' if decision == 'NOT_ESTIMABLE' else 'NO_RECOVERED_MATCH'
        return [dict(endpoint=endpoint, fit=fit, status='NOT_ESTIMABLE', reason=reason)
                for fit in ('reference', 'ablation') for endpoint in ENDPOINTS]
    rows = []
    for fit, groups in [('reference', inputs.contrasts['principal']),
                        ('ablation', (candidate, set(baseline.index) - candidate))]:
        _, models, _ = longitudinal(master, baseline, {'principal': groups}, source_status, validation, primary_only=True)
        models['fit'] = fit
        models['focal_group'] = 'C0' if fit == 'reference' else 'matched candidate'
        rows.extend(models.to_dict('records'))
    return rows


DOMAIN_LABELS = {
    'ACTIVITY_SYMPTOMS': 'Activity and symptoms', 'DEMOGRAPHY': 'Demography', 'GLANDULAR': 'Glandular',
    'HISTOPATHOLOGY': 'Histopathology', 'IMAGING': 'Imaging', 'IMMUNOLOGY': 'Immunology',
    'SYMPTOMS_QOL': 'Symptoms and quality of life', 'SYSTEMIC_LABS': 'Systemic labs',
}
ACRONYMS = {'essdai': 'ESSDAI', 'esspri': 'ESSPRI', 'sgus': 'SGUS', 'bun': 'BUN', 'rdw': 'RDW',
            'igg': 'IgG', 'egfr': 'eGFR', 'wbc': 'WBC', 'profad': 'PROFAD', 'mdafs': 'MDAFS', 'sf36': 'SF-36'}


def feature_label(source):
    tokens = re.sub(r'^(?:lab|demo|ext|pro)__|__(?:value|binary|text)$', '', source).replace('_', ' ').split()
    return ' '.join(ACRONYMS.get(word, word.capitalize() if i == 0 else word)
                    for i, word in enumerate(tokens))


def direction_inventory(rows, labels, minimum):
    chosen = rows.loc[rows.kind.ne('nominal') & rows.contrast.isin(labels)].copy()
    chosen['priority'] = chosen.priority_family.ne('').astype(int) + chosen.feature.isin(ENDPOINTS)
    selected = (chosen[['feature', 'domain', 'priority']].drop_duplicates()
                .sort_values(['domain', 'priority', 'feature'], ascending=[True, False, True])
                .groupby('domain', sort=False).head(2).feature.tolist())
    display = []
    for row in rows.loc[rows.contrast.isin(labels)].itertuples(index=False):
        effect = getattr(row, 'signed_effect', np.nan)
        finite = pd.notna(effect) and np.isfinite(effect)
        insufficient = min(row.n_left, row.n_right) < minimum
        missing = [row.n_left_total - row.n_left, row.n_right_total - row.n_right]
        withheld = any(0 < count < minimum for count in missing)
        if row.kind == 'binary' and not insufficient:
            withheld |= min(row.left_count, row.n_left - row.left_count,
                            row.right_count, row.n_right - row.right_count) < minimum
        if row.kind == 'nominal':
            status = 'WITHHELD_DISCLOSURE'
        elif insufficient and min(row.n_left, row.n_right) > 0:
            status = 'INSUFFICIENT_OBSERVED_SUPPORT'
        elif not finite:
            status = 'UNAVAILABLE_OR_NONFINITE'
        elif withheld:
            status = 'WITHHELD_DISCLOSURE'
        else:
            status = 'VISIBLE'
        display.append(dict(feature=row.feature, feature_display=feature_label(row.feature),
                            domain=row.domain, contrast=row.contrast, display_status=status,
                            selected_by_original_rule=row.feature in selected, signed_effect=effect if status == 'VISIBLE' else np.nan))
    inventory = pd.DataFrame(display)
    nonnominal = inventory.loc[inventory.feature.isin(chosen.feature)]
    unsupported = set(nonnominal.groupby('feature').display_status.apply(
        lambda status: status.eq('UNAVAILABLE_OR_NONFINITE').all()).loc[lambda flag: flag].index)
    names = [name for name in selected if name not in unsupported]
    inventory['rendered'] = inventory.feature.isin(names) & inventory.contrast.isin(labels)
    inventory['selection_reason'] = np.select(
        [inventory.rendered, inventory.selected_by_original_rule & inventory.feature.isin(unsupported)],
        ['SELECTED', 'ALL_CELLS_UNAVAILABLE'], default='OUTSIDE_ORIGINAL_FEATURE_SELECTION')
    inventory['signed_effect'] = inventory.signed_effect.where(inventory.rendered)
    # Nominal levels are not figure cells and can be sensitive.
    return inventory.drop_duplicates().reset_index(drop=True), names


def plot_directions(rows, folder, policy, minimum):
    """Render the original descriptive contrasts without changing Graph03 outputs."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    labels = policy['contrasts']
    inventory, names = direction_inventory(rows, labels, minimum)
    shown = inventory.loc[inventory.rendered]
    names_display = shown.drop_duplicates('feature').set_index('feature')
    ticks = [f"{DOMAIN_LABELS.get(names_display.at[name, 'domain'], names_display.at[name, 'domain'].replace('_', ' ').title())}"
             f"  ·  {names_display.at[name, 'feature_display']}" for name in names]
    width = max(10, 7.5 + .073 * max(map(len, ticks), default=0), 1.7 * len(labels) + 3)
    fig, (overlap, ax, legend) = plt.subplots(
        3, 1, figsize=(width, max(4.6, len(names) * .36 + 2.55)), layout='constrained',
        gridspec_kw={'height_ratios': [.60, max(2.0, len(names) * .36), .70]})
    fig.suptitle('Clinical directions relative to C0', fontsize=16)
    counts = rows.drop_duplicates('contrast').set_index('contrast')
    overlap.axis('off')
    overlap.text(.5, .76, 'Shared members with C0', ha='center', va='center', fontsize=10)
    for i, label in enumerate(labels):
        overlap.text((i + .5) / len(labels), .25, f"{label}: {counts.at[label, 'n_shared_total']}",
                     ha='center', va='center', fontsize=9)
    legend.axis('off')
    legend.text(.5, .14, 'Descriptive effects, community minus C0. Community memberships overlap.',
                ha='center', fontsize=10)
    if names:
        grid = shown.pivot(index='feature', columns='contrast', values='signed_effect').reindex(index=names, columns=labels)
        im = ax.imshow(grid, cmap=plt.get_cmap('RdBu_r').with_extremes(bad='#e2e6e9'),
                       vmin=policy['scale'][0], vmax=policy['scale'][1], aspect='auto')
        ax.grid(False)
        ax.set(xticks=range(len(labels)), xticklabels=[f"{label} (n={counts.at[label, 'n_left_total']})" for label in labels],
               yticks=range(len(names)), yticklabels=ticks, xlabel='Mapper community')
        codes = {'UNAVAILABLE_OR_NONFINITE': '—', 'INSUFFICIENT_OBSERVED_SUPPORT': '·', 'WITHHELD_DISCLOSURE': '×'}
        for row in shown.itertuples(index=False):
            value = row.signed_effect
            label = (f'{value:+.2f}' if abs(value) >= .005 else '0.00') if np.isfinite(value) else codes[row.display_status]
            ax.text(labels.index(row.contrast), names.index(row.feature), label, ha='center', va='center',
                    color='white' if np.isfinite(value) and abs(value) > .55 else '#222222')
        fig.colorbar(im, ax=ax, shrink=.78, label="Cliff’s delta or prevalence difference")
        legend.legend(handles=[Patch(facecolor='#e2e6e9', label=f'{code}  {meaning}') for code, meaning in
                                [('—', 'Effect unavailable'), ('·', 'Insufficient observed support'),
                                 ('×', 'Withheld for disclosure')]],
                      loc='upper center', frameon=False, ncol=3, fontsize=9)
    else:
        ax.axis('off')
        ax.text(.5, .5, 'No effects available for the prespecified rows', ha='center', va='center')
    fig.savefig(folder / f'{FIGURE}.png', bbox_inches='tight', dpi=180)
    fig.savefig(folder / f'{FIGURE}.pdf', bbox_inches='tight',
                metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    return inventory


def frozen_directions(inputs, baseline, validation):
    _, rows = profile_tables(baseline, feature_spec(inputs.features), {}, inputs.communities,
                             seed=inputs.release.manifest['seed'], replicates=validation['effect_ci_replicates'],
                             minimum=validation['minimum_group_patients'])
    return rows
