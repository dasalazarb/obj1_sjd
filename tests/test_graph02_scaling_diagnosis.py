"""Exercise the Phase A audit against a checksummed synthetic frozen release."""
from importlib import import_module
import json

import numpy as np
import pandas as pd
import pytest

from src.studies.graph._pipeline import digest, load_pipeline
from src.studies.graph.stage02.s02_reconstruction_data import child_seed, fingerprint, make_bundle

audit = import_module('src.studies.graph.02_graph_scaling_diagnosis')
support = audit.frozen_support


@pytest.fixture
def release(tmp_path, monkeypatch):
    folder = tmp_path / 'frozen'
    folder.mkdir()
    patients = pd.Index([f'p{i:02d}' for i in range(20)], name='patient_id', dtype='string')
    features = ['category', 'collapse', 'constant', 'natural', 'zero_iqr']
    values = pd.DataFrame({
        'category': pd.array(['a', 'b'] * 10, dtype='string'),
        'collapse': [3., 8., 13.] + [np.nan] * 17,
        'constant': [7.] * 20,
        'natural': [0., 1.] * 10,
        'zero_iqr': [0.] * 19 + [4.],
    }, index=patients)
    metadata = pd.DataFrame([
        dict(kind='nominal', levels=('a', 'b'), encoded=('category_a', 'category_b'), encoding=('a', 'b')),
        *(dict(kind='continuous', levels=(), encoded=(name,), encoding=()) for name in features[1:]),
    ], index=features).assign(family='LAB', domain='IMMUNOLOGY', role='feature', units='test_unit')
    metadata['construct'] = ['category', 'collapse', 'constant', 'natural', 'natural']
    metadata['subdomain'] = 'test'
    bundle = make_bundle(values, metadata)
    encoded = [name for row in metadata.encoded for name in row]
    registry = pd.DataFrame([
        dict(feature=name, source_column=source, category=meta.encoding[i] if meta.encoding else '',
             family=meta.family, technical_family=meta.family, clinical_domain=meta.domain,
             subdomain=meta.subdomain, derivation_group=meta.construct, role=meta.role,
             units=meta.units, encoding='one_hot' if meta.encoding else 'raw', threshold='test')
        for source, meta in metadata.iterrows() for i, name in enumerate(meta.encoded)
    ])
    cfg = load_pipeline()
    protocol = support.load_protocol(profile='screen', seed=20261130)
    config = dict(cfg['sensitivity'], random_seed=protocol.seed)
    panel = support.FrozenPanel(bundle, encoded, registry, dict.fromkeys(encoded, 'LAB'), config, protocol)
    feature_set = support.ReconstructionStudy.feature_id(bundle)
    cohort = fingerprint(patients.tolist())
    run = fingerprint('synthetic scaling diagnosis')
    key = dict(representation='R0', method='I0', panel='NATIVE', draw=0)
    experiment = fingerprint(run, cohort, 'values', key, feature_set)[:24]
    seed = child_seed(protocol.seed, 'values', feature_set, 'I0', 0, '')
    imputer, space = support.fit_r0(panel, bundle, seed, retain_transform=True)
    completion = imputer.transform(bundle)
    reconstruction = fingerprint(run, feature_set, 'I0', 0, '')[:24]

    monkeypatch.setattr(support, 'N_PATIENTS', len(patients))
    monkeypatch.setattr(support, 'N_ENCODED', len(encoded))
    monkeypatch.setattr(support, 'DOMAIN_SIZES', {'IMMUNOLOGY': len(features)})
    monkeypatch.setattr(support, 'COMMUNITY_SIZES', [len(patients)])
    monkeypatch.setattr(support, 'N_COVERED', len(patients))
    monkeypatch.setattr(support, 'EXPERIMENT_IDS', {('I0', 0): experiment})
    monkeypatch.setattr(support, 'analyze', lambda *args, **kwargs: pytest.fail('Unexpected Mapper fit'))

    def write(name, frame):
        path = folder / name
        if path.suffix == '.csv':
            frame.to_csv(path, index=False)
        else:
            frame.to_parquet(path, index=False)
        return digest(path)

    tables, parquets = support.TABLES, support.PARQUETS
    episodes = [f'e{i:02d}' for i in range(len(patients))]
    baseline = {
        '02_graph_baseline_raw.csv': write('02_graph_baseline_raw.csv',
            values.assign(clinical_episode_id=episodes).reset_index()),
        '02_baseline_selection.csv': write('02_baseline_selection.csv', pd.DataFrame(dict(
            patient_id=patients, original_baseline_episode_id=episodes, selected_baseline_episode_id=episodes,
            eligible=True, baseline_reassigned=False))),
    }
    registry_name = '02_graph_clinical_domain_registry.csv'
    artifact_hashes = {
        tables['attempts']: write(tables['attempts'], pd.DataFrame([dict(
            **key, kind='values', status='PASS', feature_set_id=feature_set, cohort_id=cohort,
            n_eligible=len(patients), n_processed=len(patients), n_features=len(encoded),
            seed=seed, experiment_id=experiment, reconstruction_id=reconstruction)])),
        tables['features']: write(tables['features'], pd.DataFrame([
            dict(panel='R0', feature=source, eligible=True, feature_set_id=feature_set,
                 kind=row.kind, domain=row.domain, family=row.family, role=row.role, units=row.units,
                 levels='|'.join(row.levels), encoded='|'.join(row.encoded))
            for source, row in metadata.iterrows()])),
        parquets['observed']: write(parquets['observed'], pd.DataFrame([
            dict(patient_id=patient, feature=feature, observed=bundle.observed.at[patient, feature],
                 applicability=bundle.applicability.at[patient, feature], collection_opportunity=None,
                 missing_reason=bundle.reasons.at[patient, feature])
            for patient in patients for feature in features])),
        parquets['imputed']: write(parquets['imputed'], pd.DataFrame([
            dict(patient_id=patient, feature='collapse', reconstruction_id=reconstruction,
                 imputed=True, provenance=completion.provenance.at[patient, 'collapse'])
            for patient in patients[3:]])),
        parquets['lens']: write(parquets['lens'], pd.DataFrame(dict(
            patient_id=patients, experiment_id=experiment, lens_1=space.lens[:, 0], lens_2=space.lens[:, 1]))),
        parquets['nodes']: write(parquets['nodes'], pd.DataFrame(dict(
            patient_id=patients, experiment_id=experiment, node_id='node', community_id=0,
            node_support=len(patients)))),
    }
    manifest = folder / support.MANIFEST
    manifest.write_text(json.dumps(dict(schema_version='graph02.reconstruction.v2',
        git_commit=support.SOURCE_COMMIT, profile='screen', stage='release', run_id=run, cohort_id=cohort,
        reference_config_id='R0/I0/NATIVE', n_patients=len(patients), n_features=len(features),
        seed=protocol.seed, config_sha256=protocol.sha256, dependencies=support.dependency_versions(),
        sha256_by_artifact=artifact_hashes)))

    (folder / support.GRAPH03_MANIFEST).write_text(json.dumps(dict(config_sha256=cfg['_config_sha256'],
        baseline_artifacts=baseline, reconstruction_v2=dict(manifest=support.MANIFEST, sha256=digest(manifest),
        sha256_by_current_artifact={registry_name: write(registry_name, registry)}))))
    return folder


def test_frozen_scaling_audit(release, tmp_path):
    output = tmp_path / 'audit'
    summary = audit.run(release, output)
    assert summary['status'] == 'PASS_AWAITING_INVESTIGATOR_REVIEW', summary
    assert summary['n_mapper_refits'] == 0
    assert summary['row_counts'] == {'encoded': 6, 'source': 5, 'construct': 4}
    table = pd.read_csv(output / audit.CSV)
    assert 'patient_id' not in table.columns
    assert (output / audit.CSV).stat().st_mode & 0o777 == 0o600
    columns = table.loc[table.row_type.eq('encoded')].set_index('encoded')
    assert columns.at['collapse', 'scale_status'] == 'COLLAPSED_AFTER_IMPUTATION'
    assert columns.at['collapse', 'observed_iqr'] == 5
    assert columns.at['collapse', 'completed_iqr'] == 0
    assert columns.at['collapse', 'historical_scale'] == 1
    assert columns.at['collapse', 'n_imputed'] == 17
    assert columns.at['collapse', 'n_missing_unknown_imputable'] == 17
    assert columns.at['natural', 'scale_status'] == 'LEGITIMATE_UNIT_SCALE'
    assert columns.at['zero_iqr', 'scale_status'] == 'OBSERVED_IQR_ZERO_NONCONSTANT'
    assert columns.at['constant', 'scale_status'] == 'OBSERVED_CONSTANT'
    assert columns.historical_within_block_variance_share.sum() == pytest.approx(1)
    joint = table.loc[table.row_type.eq('construct') & table.construct.eq('natural')].iloc[0]
    assert joint.count_unit == 'patient_source' and joint.n_observed == 40
    assert pd.isna(joint.observed_iqr)
    assert set(summary['historical_unit_scale_columns'][0]) == {'encoded', 'scale_status'}


def test_checksum_mismatch_blocks_diagnosis(release, tmp_path):
    path = release / support.PARQUETS['observed']
    with path.open('ab') as stream:
        stream.write(b'corrupted')
    output = tmp_path / 'audit'
    summary = audit.run(release, output)
    assert summary['status'] == 'BLOCKED'
    assert summary['reason'] == f'INPUT_CHECKSUM_MISMATCH_{path.name}'
    assert not (output / audit.CSV).exists()


def test_output_cannot_overlap_release(release):
    with pytest.raises(ValueError, match='OUTPUT_OVERLAPS_FROZEN_RELEASE'):
        audit.run(release, release / 'audit')


@pytest.mark.parametrize(('artifact', 'column', 'value', 'reason'), [
    ('lens', 'lens_1', 100., 'REFERENCE_LENS_REPLAY_MISMATCH'),
    ('imputed', 'imputed', False, 'FROZEN_I0_COMPLETION_EVIDENCE_MISMATCH'),
])
def test_replay_disagrees_with_checksummed_artifact(release, tmp_path, artifact, column, value, reason):
    name = support.PARQUETS[artifact]
    path = release / name
    frame = pd.read_parquet(path)
    frame.loc[0, column] = value
    frame.to_parquet(path, index=False)

    manifest_path = release / support.MANIFEST
    manifest = json.loads(manifest_path.read_text())
    manifest['sha256_by_artifact'][name] = digest(path)
    manifest_path.write_text(json.dumps(manifest))
    companion_path = release / support.GRAPH03_MANIFEST
    companion = json.loads(companion_path.read_text())
    companion['reconstruction_v2']['sha256'] = digest(manifest_path)
    companion_path.write_text(json.dumps(companion))

    output = tmp_path / 'audit'
    summary = audit.run(release, output)
    assert summary['status'] == 'BLOCKED' and summary['reason'] == reason
    assert not (output / audit.CSV).exists()
