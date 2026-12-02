#!/usr/bin/env python3
"""Replay historical R0 scaling and audit observed versus completed aggregates."""
from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.studies.graph._baseline_preparation import _flag
from src.studies.graph._pipeline import stage_outputs, write_json
from src.studies.graph.stage02.s02_reconstruction_data import encode_completed, fingerprint

frozen_support = import_module('src.studies.graph.02_graph_information_support')

OUTPUT = ROOT / 'outputs' / 'graph02_observed_scaling' / 'phase_a'
CSV = 'scaling_diagnosis.csv'
SUMMARY = 'scaling_diagnosis_summary.json'
FAILURE = 'scaling_diagnosis_failure.json'
STATISTICS = ('min', 'q1', 'median', 'q3', 'max', 'iqr', 'sd', 'mad', 'skew')


def statistics(series, prefix, *, nominal=False):
    values = series.dropna()
    result = {name: None for name in STATISTICS}
    if len(values) and not nominal:
        low, q1, median, q3, high = values.quantile([0, .25, .5, .75, 1])
        result.update(min=low, q1=q1, median=median, q3=q3, max=high, iqr=q3-q1,
                      sd=values.std(ddof=1) if len(values) >= 2 else None,
                      mad=(values-median).abs().median(),
                      skew=values.skew() if len(values) >= 3 and low != high else None)
    return {f'{prefix}_{name}': value for name, value in result.items()}


def scale_status(n_levels, observed_iqr, completed_iqr, historical_scale):
    if not n_levels:
        return 'OTHER'
    if n_levels == 1:
        return 'OBSERVED_CONSTANT'
    if observed_iqr == 0:
        return 'OBSERVED_IQR_ZERO_NONCONSTANT'
    if observed_iqr > 0 and completed_iqr == 0 and historical_scale == 1:
        return 'COLLAPSED_AFTER_IMPUTATION'
    if completed_iqr == historical_scale == 1:
        return 'LEGITIMATE_UNIT_SCALE'
    return 'OTHER'


def audit_panel(bundle, completion, encoded_names, blocks, *, allow_unknown):
    """Audit the actual RobustScaler fits and historical I0 provenance."""
    raw = bundle.values
    observed_encoded = encode_completed(bundle, raw, encoded_names)
    completed_encoded = encode_completed(bundle, completion.values, encoded_names)
    eligible = bundle.eligible(allow_unknown)
    observed = bundle.observed
    fitted = {}
    for block in blocks:
        weighted = block.transform(completed_encoded)
        variance = weighted.var(ddof=1)
        total_variance = variance.sum()
        fitted.update({
            name: dict(historical_center=center, historical_scale=scale, construct_weight=weight,
                       block_sigma1=block.sigma, block_weight=1 / block.sigma,
                       historical_weighted_variance=variance[name],
                       historical_within_block_variance_share=variance[name] / total_variance
                       if total_variance > 0 else None)
            for name, center, scale, weight in zip(
                weighted, block.scaler.center_, block.scaler.scale_, block.weights, strict=True)
        })
    frozen_support.require(set(fitted) == set(encoded_names) and
                           sum(len(block.medians) for block in blocks) == len(encoded_names),
                           'HISTORICAL_SCALERS_DO_NOT_COVER_ENCODED_PANEL')

    rows = []
    for source, meta in bundle.metadata.iterrows():
        applicability = bundle.applicability[source]
        counts = dict(
            n_total=len(raw), n_observed=int(observed[source].sum()),
            n_imputed=int(completion.imputed_mask[source].sum()),
            n_structural=int(applicability.eq('NOT_APPLICABLE').sum()),
            n_unknown_applicability=int(applicability.eq('UNKNOWN').sum()),
            n_applicable=int(applicability.eq('APPLICABLE').sum()),
            n_missing_imputable=int((eligible[source] & ~observed[source]).sum()),
            n_missing_unknown_imputable=int(
                (eligible[source] & ~observed[source] & applicability.eq('UNKNOWN')).sum()),
            n_missing_other=int((~eligible[source] & ~observed[source] &
                                 applicability.ne('NOT_APPLICABLE')).sum()),
        )
        applicability_states = '|'.join(sorted(applicability.unique()))
        info = dict(applicability_states=applicability_states, source=source, construct=meta.construct, kind=meta.kind, domain=meta.domain,
                    family=meta.family, units=meta.units, n_sources=1, n_encoded=len(meta.encoded),
                    count_unit='patient', observed_fraction=counts['n_observed'] / counts['n_total'], **counts)
        source_summary = dict(n_levels_observed=raw[source].nunique(),
                              n_levels_completed=completion.values[source].nunique(),
                              **statistics(raw[source], 'observed', nominal=meta.kind == 'nominal'),
                              **statistics(completion.values[source], 'completed', nominal=meta.kind == 'nominal'))
        encoded_rows = []
        for name in meta.encoded:
            before, after = observed_encoded[name], completed_encoded[name]
            row = dict(info, row_type='encoded', encoded=name,
                       n_levels_observed=before.nunique(), n_levels_completed=after.nunique(),
                       **statistics(before, 'observed'), **statistics(after, 'completed'), **fitted[name])
            iqr = row['observed_iqr']
            row.update(
                iqr_completed_over_observed=row['completed_iqr'] / iqr if iqr and iqr > 0 else None,
                scale_historical_over_observed_iqr=row['historical_scale'] / iqr if iqr and iqr > 0 else None,
                scale_status=scale_status(row['n_levels_observed'], iqr, row['completed_iqr'], row['historical_scale']),
            )
            encoded_rows.append(row)
        rows.extend(encoded_rows)
        if len(encoded_rows) == 1 and meta.kind != 'nominal':
            rows.append(dict(encoded_rows[0], row_type='source', encoded=None))
        else:
            rows.append(dict(info, row_type='source', **source_summary))

    sources = pd.DataFrame(row for row in rows if row['row_type'] == 'source')
    frozen_support.require(sources.construct.notna().all(), 'MISSING_FROZEN_CONSTRUCT')
    count_columns = list(counts) + ['n_sources', 'n_encoded']
    for construct, group in sources.groupby('construct', sort=False):
        if len(group) == 1:
            rows.append(dict(group.iloc[0].to_dict(), row_type='construct', source=None))
            continue
        totals = group[count_columns].sum().to_dict()
        metadata = {key: '|'.join(sorted(set(group[key].dropna().astype(str))))
                    for key in ('kind', 'domain', 'family', 'units', 'applicability_states')}
        rows.append(dict(row_type='construct', construct=construct, count_unit='patient_source',
                         observed_fraction=totals['n_observed'] / totals['n_total'], **metadata, **totals))
    return pd.DataFrame(rows)


def verify_imputed_mask(release, ref, bundle, completion, *, allow_unknown):
    mask = frozen_support.columns(release.read(frozen_support.PARQUETS['imputed']),
                                  ['reconstruction_id', 'imputed', 'provenance'])
    reconstruction_id = fingerprint(release.manifest['run_id'], ref.row.feature_set_id, 'I0', 0, '')[:24]
    frozen_support.require(ref.row.get('reconstruction_id') == reconstruction_id,
                           'FROZEN_I0_RECONSTRUCTION_ID_MISMATCH')
    mask = mask.loc[mask.reconstruction_id.eq(reconstruction_id)].copy()
    frozen_support.columns(mask, [], ('patient_id', 'feature'))
    # The historical artifact is sparse and records only eligible missing cells.
    rows, columns = np.where(bundle.eligible(allow_unknown) & ~bundle.observed)
    eligible = pd.MultiIndex.from_arrays([bundle.values.index[rows], bundle.values.columns[columns]],
                                        names=['patient_id', 'feature'])
    mask = mask.set_index(['patient_id', 'feature'])
    frozen_support.require(len(mask) == len(eligible) and eligible.isin(mask.index).all(),
                           'FROZEN_I0_IMPUTED_MASK_AXES_MISMATCH')
    mask = mask.reindex(eligible)
    frozen_support.require(
        np.array_equal(_flag(mask.imputed, 'imputed').to_numpy(), completion.imputed_mask.to_numpy()[rows, columns])
        and np.array_equal(mask.provenance.to_numpy(), completion.provenance.to_numpy()[rows, columns]),
        'FROZEN_I0_COMPLETION_EVIDENCE_MISMATCH')


def diagnose(release_path):
    release = frozen_support.Release(release_path)
    # The folder identifier and the manifest's internal study identifier use
    # different fingerprints. The latter must reproduce the frozen experiment.
    frozen_support.require(re.fullmatch(r'[0-9a-f]{64}', release.manifest['run_id'])
                           and release.manifest['seed'] == 20261130, 'FROZEN_SCALING_RELEASE_ID_MISMATCH')
    frozen_support.require(release.manifest.get('dependencies') == frozen_support.dependency_versions(),
                           'FROZEN_SCALING_DEPENDENCY_MISMATCH')
    ref = frozen_support.reference_topology(release)
    key = dict(representation='R0', method='I0', panel='NATIVE', draw=0)
    expected = fingerprint(release.manifest['run_id'], release.manifest['cohort_id'], 'values',
                           key, ref.row.feature_set_id)[:24]
    frozen_support.require(ref.row.experiment_id == expected, 'FROZEN_SCALING_EXPERIMENT_ID_MISMATCH')
    obs = frozen_support.observation(release)
    patients = obs.observed.index
    frozen_support.require(ref.covered <= set(patients), 'FROZEN_TOPOLOGY_OUTSIDE_OBSERVED_COHORT')
    _, selection = frozen_support.baseline_reassignment(release, patients)
    lens = frozen_support.reference_lens(release, ref, patients)
    log = frozen_support.Results()
    panel = frozen_support.frozen_panel(
        release, obs, ref, *frozen_support.panel_features(obs, ref), selection, log)
    # The compatibility manifest is the root of the checksums. Its own hash
    # cannot appear in that same manifest.
    frozen_support.require(frozen_support.MANIFEST in release.verified and
                           not release.unhashed - {frozen_support.GRAPH03_MANIFEST},
                           'UNVERIFIED_FROZEN_SCALING_INPUTS')
    imputer, space, _, _ = frozen_support.replay(panel, ref, lens, log)
    completion = imputer.transform(panel.bundle)
    allow_unknown = panel.protocol.settings['allow_unknown']
    verify_imputed_mask(release, ref, panel.bundle, completion, allow_unknown=allow_unknown)
    frozen_support.require(frozen_support.PARQUETS['imputed'] in release.verified,
                           'UNVERIFIED_FROZEN_I0_IMPUTED_MASK')
    table = audit_panel(panel.bundle, completion, panel.encoded, space.legacy_rep.fitted_blocks,
                        allow_unknown=allow_unknown)
    encoded = table.loc[table.row_type.eq('encoded')]
    unit_scale = encoded.loc[encoded.historical_scale.eq(1), ['encoded', 'scale_status']]
    counts = {row_type: int(table.row_type.eq(row_type).sum())
              for row_type in ('encoded', 'source', 'construct')}
    return table, dict(
        phase='A', status='PASS_AWAITING_INVESTIGATOR_REVIEW',
        release_id=frozen_support.RELEASE_ID, experiment_id=ref.row.experiment_id,
        n_patients=len(patients), row_counts=counts, n_mapper_refits=0,
        verified_inputs=sorted(release.verified), reference_lens_replay=log.select('B', 'reference replay')[0],
        encoded_scale_status_counts=encoded.scale_status.value_counts().to_dict(),
        encoded_scale_status_by_domain=(encoded.groupby(['domain', 'scale_status']).size()
                                        .rename('n_columns').reset_index().to_dict(orient='records')),
        historical_unit_scale_columns=unit_scale.to_dict(orient='records'),
        skewness='Adjusted Fisher–Pearson sample skewness, n >= 3 and nonconstant.',
        visibility='INTERNAL_RESTRICTED_INSTITUTIONAL_REVIEW_BEFORE_SHARING',
    )


def run(release_path, output):
    release_path, output = release_path.resolve(), output.resolve()
    frozen_support.require(not output.is_relative_to(release_path) and not release_path.is_relative_to(output),
                           'SCALING_DIAGNOSIS_OUTPUT_OVERLAPS_FROZEN_RELEASE')
    with stage_outputs({'audit': output}, lambda _, name: name in {CSV, SUMMARY},
                       failure=('audit', FAILURE), completion=output / SUMMARY) as staging:
        summary = dict(phase='A', release_id=frozen_support.RELEASE_ID, n_mapper_refits=0,
                       status='BLOCKED', visibility='INTERNAL_RESTRICTED_INSTITUTIONAL_REVIEW_BEFORE_SHARING')
        log = frozen_support.Results()
        result = log.check('A', 'scaling diagnosis', lambda: diagnose(release_path))
        target = staging['audit']
        if result is None:
            summary['reason'] = log.rows[0]['reason']
        else:
            table, summary = result
            table.to_csv(target / CSV, index=False)
        write_json(target / SUMMARY, summary)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--release-dir', type=Path, default=frozen_support.RELEASE)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        summary = run(args.release_dir, args.output_dir)
    print(summary['status'], summary.get('reason', ''))
    return int(summary['status'] == 'BLOCKED')


if __name__ == '__main__':
    sys.exit(main())
