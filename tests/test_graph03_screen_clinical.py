"""Exercise the Screen pipeline with both frozen membership contracts."""
import json

import numpy as np
import pandas as pd
import pytest

from src.studies.graph._pipeline import digest, load_pipeline, write_json
from src._internal.studies.graph.stage03 import s03_screen as screen
from src._internal.studies.graph.stage03.s03_screen_release import EXPERIMENT_ID, _frozen


@pytest.fixture
def frozen_screen(tmp_path):
    folder = tmp_path / 'release'
    folder.mkdir()
    ids = [f'fixture_{i:03}' for i in range(159)]
    c0 = range(71)
    community_sets = [c0, range(60, 111), range(100, 129), [*range(5, 32), 129], [*range(10, 20), 130], range(10, 13)]
    reconstruction, companion = {}, {}

    def save(name, data, hashes=reconstruction):
        file = folder / name
        if file.suffix == '.csv':
            data.to_csv(file, index=False)
        else:
            data.to_parquet(file, index=False)
        hashes[name] = digest(file)

    save(_frozen.PARQUETS['nodes'], pd.DataFrame([
        dict(experiment_id=EXPERIMENT_ID, node_id=100+node, community_id=node, patient_id=ids[i], node_support=len(members))
        for node, members in enumerate(community_sets) for i in members]))
    memberships = [(i, 0) for i in range(46)]
    memberships += [(i, next(j for j, group in enumerate(community_sets) if j and i in group)) for i in range(68, 131)]
    save(_frozen.PARQUETS['membership'], pd.DataFrame([
        dict(experiment_id=EXPERIMENT_ID, patient_id=ids[i], community_id=group, hard=True) for i, group in memberships]))
    save('02_graph_patient_membership.csv', pd.DataFrame([
        dict(representation_id='R0', patient_id=ids[i], community_id=f'csv-{5-group}', community_membership=True)
        for group, members in enumerate(community_sets) for i in members] + [
        dict(representation_id='R0', patient_id=ids[i], community_id='csv-5', community_membership=False) for i in range(131, 159)
    ]), companion)
    save(_frozen.TABLES['attempts'], pd.DataFrame([dict(experiment_id=EXPERIMENT_ID, kind='values', status='PASS',
        representation='R0', method='I0', panel='NATIVE', draw=0, n_eligible=159, n_processed=159, n_features=113,
        feature_set_id='fixture')]))
    save(_frozen.PARQUETS['lens'], pd.DataFrame(dict(experiment_id=EXPERIMENT_ID, patient_id=ids, lens_1=np.arange(159), lens_2=0.)))
    features = [dict(feature=f'{domain.lower()}_{i:02}', kind='continuous', domain=domain, units='fixture',
                     panel='R0', feature_set_id='fixture', eligible=True, family=domain, levels='', encoded=f'{domain.lower()}_{i:02}')
                for domain, count in _frozen.DOMAIN_SIZES.items() for i in range(count)]
    features[0].update(feature='lab__hemoglobin__value', encoded='lab__hemoglobin__value')
    features[1].update(feature='nominal_fixture', kind='nominal', levels='001|010')
    features[2].update(feature='binary_fixture', kind='binary')
    save(_frozen.TABLES['features'], pd.DataFrame(features))
    high, medium = {*range(34), *range(71, 125)}, {*range(34, 40), *range(125, 138)}
    keys = pd.DataFrame(dict(patient_id=ids, clinical_episode_id=[f'index_{i}' for i in range(159)], clinical_anchor_date='2021-01-01'))
    values, masks = {}, []
    for feature in features:
        name, domain = feature['feature'], feature['domain']
        raw = []
        for i, patient in enumerate(ids):
            available = (domain != 'HISTOPATHOLOGY' and (domain != 'GLANDULAR' or i in high or
                         (i in medium and name.endswith(('00', '01', '02')))))
            value = ('001' if i % 2 else '010') if feature['kind'] == 'nominal' else i % 2 if feature['kind'] == 'binary' else float(i % 11)
            raw.append(value if available else None)
            masks.append(dict(patient_id=patient, feature=name, observed=available, applicability='APPLICABLE',
                              collection_opportunity=True, missing_reason='OBSERVED' if available else 'INDETERMINATE'))
        values[name] = raw
    save(_frozen.PARQUETS['observed'], pd.DataFrame(masks))
    save('02_graph_baseline_raw.csv', pd.concat([keys, pd.DataFrame(values)], axis=1), companion)
    save('02_baseline_selection.csv', keys.rename(columns={'clinical_episode_id': 'selected_baseline_episode_id',
                                                           'clinical_anchor_date': 'selected_baseline_date'}).assign(eligible=True), companion)
    rng = np.random.default_rng(18)
    source = tmp_path / 'effective.parquet'
    series = []
    for year in range(4):
        visits = keys.copy()
        visits['clinical_episode_id'] += f'_{year}' if year else ''
        visits['clinical_anchor_date'] = pd.Timestamp(2021+year, 1, 1) + pd.to_timedelta(np.arange(159) % 30 if year else 0, unit='D')
        visits['clinical_visit'] = True
        visits['is_clinical_baseline'] = False  # selected episode can differ from the official baseline
        visits['essdai__total'] = 4 + rng.uniform(0, 1, len(ids)) + year * np.where(np.arange(159) < 71, 2, .4)
        visits['esspri__total'] = 3 + rng.uniform(0, 1, len(ids))
        series.append(visits)
    pd.concat(series, ignore_index=True).to_parquet(source, index=False)
    identity = digest(source)
    manifest = folder / _frozen.MANIFEST
    write_json(manifest, dict(schema_version='graph02.reconstruction.v2', git_commit=_frozen.SOURCE_COMMIT,
                             profile='screen', stage='release', run_id=_frozen.RELEASE_ID, seed=11,
                             reference_config_id='R0/I0/NATIVE', reference_status='PASS', n_patients=159, n_features=107,
                             source_input_hash=identity, sha256_by_artifact=reconstruction))
    write_json(folder / screen.COMPANION, dict(reconstruction_v2=dict(manifest=_frozen.MANIFEST, sha256=digest(manifest),
        sha256_by_current_artifact=companion), source_inputs={'integrated': {'path': str(source), 'sha256': identity}}))
    return folder, source


def test_screen_pipeline(frozen_screen, tmp_path):
    source, _ = frozen_screen
    validation = load_pipeline()['validation']
    output = tmp_path / 'graph03'
    before = {path.name: digest(path) for path in source.iterdir()}
    assert screen.run(validation, graph02_release=source, root=output, preflight_only=True)['execution_status'] == 'PREFLIGHT_ONLY'
    assert not (output / screen.SUMMARY).exists()
    screen.run(validation, graph02_release=source, root=output)
    assert before == {path.name: digest(path) for path in source.iterdir()}
    tables = {path.stem.removeprefix(screen.PREFIX): pd.read_csv(path, dtype={'level': 'string'}) for path in output.glob('*.csv')}
    effects = tables['baseline']
    assert set(effects.loc[effects.feature.eq('nominal_fixture') & effects.contrast.eq('principal'), 'level']) == {'001', '010'}
    assert set(effects.loc[effects.feature.eq('lab__hemoglobin__value'), 'contrast']) == {'principal', 'covered', 'hard', 'support70', 'support80', 'C2_secondary'}
    assert effects.loc[effects.contrast.eq('hard'), ['n_left_total', 'n_right_total']].drop_duplicates().values.tolist() == [[46, 63]]
    direction = tables['direction_profile']
    assert direction.loc[direction.contrast.eq('C1'), 'n_shared_total'].eq(11).all()
    assert set(direction.contrast) == {'C1', 'C2', 'C3', 'C4'}
    assert tables['instrument_overlap'].feature.nunique() == 107
    assert set(tables['support_centrality'].group) == {'all', 'C0', 'non-C0'}
    models = tables['longitudinal_models']
    fit = models.loc[models.contrast.eq('principal') & models.endpoint.eq('essdai__total') & models.scenario.eq('post_baseline')].iloc[0]
    assert fit.status == 'EXPLORATORY'
    assert fit.difference_in_slopes == pytest.approx(1.6, abs=.08)
    assert (output / (screen.PREFIX + 'directions.png')).stat().st_size > 1_000


def test_screen_rejects_same_size_different_members(frozen_screen, tmp_path):
    source, _ = frozen_screen
    membership = source / '02_graph_patient_membership.csv'
    values = pd.read_csv(membership)
    values.loc[values.community_id.eq('csv-5') & values.patient_id.eq('fixture_000'), 'patient_id'] = 'fixture_080'
    # Keep the R0 cohort unchanged with an inactive membership row for the moved patient.
    values.loc[len(values)] = ['R0', 'fixture_000', 'csv-5', False]
    values.to_csv(membership, index=False)
    companion = source / screen.COMPANION
    metadata = json.loads(companion.read_text())
    metadata['reconstruction_v2']['sha256_by_current_artifact'][membership.name] = digest(membership)
    write_json(companion, metadata)
    output = tmp_path / 'rejected'
    with pytest.raises(ValueError, match='FROZEN_SCREEN_MEMBERSHIP_SET_MISMATCH: C0'):
        screen.run(load_pipeline()['validation'], graph02_release=source, root=output)
    assert set(output.glob('*.csv')) == set()
