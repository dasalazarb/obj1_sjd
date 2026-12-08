"""Synthetic checks for the registered Graph02 sensitivity and disclosure paths."""
from importlib import import_module
import json

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits


from src.studies.graph._pipeline import digest, load_pipeline
from src._internal.studies.graph.stage02 import s02_demography_ablation as ablation
from src._internal.studies.graph.stage02.s02_reconstruction_data import NotEstimable, make_bundle
from src._internal.studies.graph.stage02.s02_reconstruction_run import load_protocol
from src._internal.studies.graph.stage03.s03_demography_recruitment import distribution_rows, eras, link_enrollment, load_enrollment
from src._internal.studies.graph.stage03.s03_demography_reporting import clinical_profiles, direction_inventory, primary_longitudinal
from src._internal.studies.graph.stage03.s03_screen_release import read_effective, read_screen
from tests.test_graph03_screen_clinical import frozen_screen  # noqa: F401

entry = import_module('src.studies.graph.02_graph_demography_ablation')
_, PLAN = entry.read_plan()


def test_full_universe_threshold_and_no_eligible_community():
    reference = {0: set(range(16)), 2: set(range(16, 30))}
    candidate = {7: set(range(8)), 8: set(range(8, 16)), 9: set(range(30, 37))}
    decisions, rows = ablation.match_communities(reference, candidate, set(range(40)), PLAN['matching'])
    assert decisions[0]['decision'] == 'RECOVERED'
    assert decisions[0]['maximum_jaccard'] == .5
    assert decisions[0]['local_candidate'] == 7
    assert decisions[0]['recall'] == .5
    assert decisions[0]['precision'] == 1.
    assert all(row['n_universe'] == 40 for row in rows)
    assert decisions[0]['n_union'] == 16
    for no_eligible in ({9: candidate[9]}, {}):
        decisions, _ = ablation.match_communities(reference, no_eligible, set(range(40)), PLAN['matching'])
        assert decisions[0]['decision'] == 'NOT_RECOVERED'
        assert decisions[0]['reason'] == 'NO_ELIGIBLE_CANDIDATE'
        assert decisions[0]['maximum_jaccard'] is None


def test_intersection_ties_and_global_assignment_are_distinct():
    reference = {0: set(range(12)), 2: set(range(16))}
    candidates = {0: set(range(16)), 1: set(range(9))}
    decisions, _ = ablation.match_communities(reference, candidates, set(range(20)), PLAN['matching'])
    assert decisions[0]['maximum_jaccard'] == .75
    assert decisions[0]['local_candidate'] == 0  # Equal ratios, 12 shared versus nine.
    assert decisions[0]['global_candidate'] == 1
    assert decisions[0]['local_global_disagree']
    assert decisions[2]['global_candidate'] == 0


def synthetic_panel():
    policy = PLAN['ablation']
    rng = np.random.default_rng(33)
    patient_ids = pd.Index([f'fixture-{i:03}' for i in rng.permutation(159)], name='patient_id')
    rows, features, data, families = [], [], {}, {}
    protocol = load_protocol(profile='screen', seed=PLAN['reference']['release_seed'])
    config = dict(load_pipeline()['sensitivity'], random_seed=protocol.seed)
    names = [*policy['exclude_sources'], 'lab__one', 'lab__two', 'lab__three', 'ext__clinical_test']
    for index, name in enumerate(names):
        nominal = 0 < index < 4 or index == 7
        domain = 'DEMOGRAPHY' if index < 4 else 'SYSTEMIC_LABS' if index < 7 else 'GLANDULAR'
        technical = 'clinical' if index < 4 else 'lab' if index < 7 else 'ext'
        levels = ('two', 'one') if nominal else ()
        encodings = (f'{name}__cat_two', f'{name}__cat_one') if nominal else (name,)
        values = rng.choice(levels, size=159) if nominal else rng.normal(size=159)
        data[name] = values
        features.append(dict(feature=name, domain=domain, family=technical, encoded=encodings, levels=levels,
                             kind='nominal' if nominal else 'continuous', encoding=levels, role='baseline'))
        for encoded in encodings:
            families[encoded] = ablation.audit.legacy.family_name(technical)
            rows.append(dict(feature=encoded, source_column=name, clinical_domain=domain, family=technical,
                             technical_family=technical, subdomain=domain, derivation_group=name,
                             role='baseline', encoding='one_hot' if nominal else 'identity', threshold=.5))
    values = pd.DataFrame(data, index=patient_ids)
    values.iloc[0, 4] = np.nan
    bundle = make_bundle(values, pd.DataFrame(features).set_index('feature'))
    return ablation.audit.FrozenPanel(bundle, list(families), pd.DataFrame(rows), families, config, protocol)


def test_refit_preserves_full_cohort_encodings_rules_and_determinism():
    frozen = synthetic_panel()
    policy = PLAN['ablation'] | {'retained_source_constructs': 4}
    reduced = ablation.exclude_demography(frozen, policy)
    assert reduced.bundle.values.index.equals(frozen.bundle.values.index)
    assert reduced.bundle.metadata.at['ext__clinical_test', 'encoding'] == ('two', 'one')
    assert reduced.bundle.reasons.equals(frozen.bundle.reasons[reduced.bundle.values.columns])
    assert reduced.bundle.opportunity.equals(frozen.bundle.opportunity[reduced.bundle.values.columns])
    assert not any(name.startswith('demo__') for name in reduced.bundle.values)
    assert not any(name.startswith('demo__') for name in reduced.registry.feature)
    assert reduced.config is frozen.config and reduced.protocol is frozen.protocol
    assert set(reduced.families) == set(reduced.encoded)
    with threadpool_limits(limits=1):
        first, topology = ablation.fit_ablation(reduced, PLAN['reference']['experiment_seed'])
        second, repeated = ablation.fit_ablation(reduced, PLAN['reference']['experiment_seed'])
    np.testing.assert_array_equal(first.lens, second.lens)
    assert topology.communities == repeated.communities
    assert topology.hard == repeated.hard
    assert topology.counts['n_processed'] == 159
    assert ablation.weighting_audit(reduced, first, 'ablation')[0].weighted_variance.ge(0).all()
    frozen.registry.loc[frozen.registry.source_column.eq('lab__one'), 'derivation_group'] = 'demo__sex'
    with pytest.raises(NotEstimable, match='DIRECT_DEMOGRAPHIC_PROXY'):
        ablation.exclude_demography(frozen, policy)


def test_enrollment_keeps_dual_unknown_conflicting_and_missing_separate():
    baseline = pd.DataFrame({'patient_id': list('abcde'), 'clinical_episode_id': list('ABCDE')}).set_index('patient_id', drop=False)
    records = pd.DataFrame([
        ('a', 'A', '11-D-0172', '2012-02-12'),
        ('a', 'A', '11-D-0172', '2012-02-12'),
        ('a', 'A', '15-D-0051', '2017-02-12'),
        ('b', 'B', '15-D-0051', None),
        ('c', 'C', '11-D-0172', '2014'),  # Incomplete date.
        ('d', 'X', '11-D-0172', '2014-02-12'),  # Wrong baseline episode.
        ('e', 'E', '11-D-0172', '2015-02-12'),
        ('e', 'E', '11-D-0172', '2016-02-12'),
    ], columns=['patient_id', 'clinical_episode_id', 'protocol', 'enrollment_date'])
    linked, qc = link_enrollment(records, baseline, PLAN['recruitment']['protocols'])
    assert linked.enrollment_protocol.tolist() == ['both', '15-D-0051 only', '11-D-0172 only', 'unknown', '11-D-0172 only']
    assert linked.at['a', 'enrollment_year'] == 2012
    assert linked.enrollment_year.drop(index='a').isna().all()
    assert qc['n_protocol_date_conflicts'] == qc['n_exact_duplicate_evidence_rows_removed'] == 1
    assert qc['n_cohort_rows_not_linked_to_selected_episode'] == qc['n_invalid_date_rows'] == 1
    assert eras(pd.Series([2015, 2016, 2026, 2027, None]), PLAN['recruitment']['era_bands']).tolist() == [
        '2011–2015', '2016–2020', '2021–2026', 'out of range', 'unknown']


def test_enrollment_contract_binds_reviewed_source_bytes(frozen_screen, tmp_path):
    release, effective = frozen_screen
    inputs = read_screen(release)
    source = tmp_path / 'enrollment.parquet'
    inputs.baseline[['patient_id', 'clinical_episode_id']].iloc[:10].assign(
        study='11-D-0172', enrolled='2014-02-01').to_parquet(source, index=False)
    descriptor = tmp_path / 'enrollment.json'
    reference = PLAN['reference']['release_id']
    effective_sha = digest(effective)
    descriptor.write_text(json.dumps(dict(
        schema_version='graph02.reviewed_enrollment.v1', release_id=reference, effective_sha256=effective_sha,
        artifact=source.name, sha256=digest(source), source_id='fixture', schema_or_codebook='fixture schema',
        linkage_review='fixture review', date_semantics='actual_protocol_enrollment_date',
        protocol_semantics='authoritative_enrollment_in_both_target_protocols',
        fields=dict(patient_id='patient_id', clinical_episode_id='clinical_episode_id',
                    protocol='study', enrollment_date='enrolled'))))
    (linked, qc), provenance = load_enrollment(descriptor, inputs, PLAN['recruitment']['protocols'], reference, effective_sha)
    assert linked.enrollment_year.notna().sum() == qc['n_patients_linked'] == 10
    assert provenance['source_sha256'] == digest(source)
    with pytest.raises(ValueError, match='UNVERIFIED_ENROLLMENT_CONTRACT'):
        load_enrollment(descriptor, inputs, PLAN['recruitment']['protocols'], reference, 'wrong hash')


def test_recovered_characterization_runs_only_primary_models(frozen_screen):
    release, effective = frozen_screen
    inputs = read_screen(release)
    baseline, master, source_status = read_effective(inputs, effective)
    candidate = set(baseline.index[:65])
    validation = load_pipeline()['validation']
    rows = clinical_profiles(inputs, baseline, pd.Series(.8, index=baseline.index), candidate,
                             PLAN['follow_through'], minimum=8, replicates=25, seed=11)
    rows = pd.DataFrame(rows)
    ends = rows.loc[rows.feature.isin(['essdai__total', 'esspri__total'])]
    assert set(ends.fit) == {'reference', 'ablation'}
    assert ends.loc[ends.fit.eq('ablation'), 'n_left'].eq(65).all()
    models = primary_longitudinal(master, baseline, inputs, candidate, 'RECOVERED', source_status, validation)
    assert len(models) == 4
    assert {row['scenario'] for row in models} == {'post_baseline'}
    assert {row['status'] for row in models} == {'EXPLORATORY'}


def test_linked_disclosure_withholds_zero_counts_margins_and_inference():
    counts = pd.DataFrame({'C0': [25, 0], 'covered non-C0': [15, 10], 'uncovered': [10, 9]}, index=['p1', 'p2'])
    totals = {**counts.sum().to_dict(), 'complement': 44}
    rows, withheld = distribution_rows('protocol', counts, totals, 8)
    assert withheld
    assert all(row['status'] == 'WITHHELD' and 'count' not in row for row in rows)
    counts.loc['p2', 'C0'] = 12
    rows, withheld = distribution_rows('protocol', counts, totals | {'C0': 37}, 8)
    assert not withheld
    assert any('fisher_p_descriptive' in row for row in rows)


def test_direction_inventory_distinguishes_gray_cells_without_exporting_effects():
    rows = pd.DataFrame([
        dict(contrast='C1', signed_effect=.7, n_left=30, n_right=40, left_count=10, right_count=20),
        dict(contrast='C2', signed_effect=.2, n_left=7, n_right=40, left_count=2, right_count=15),
        dict(contrast='C3', signed_effect=np.nan, n_left=0, n_right=40, left_count=0, right_count=10),
        dict(contrast='C4', signed_effect=-.5, n_left=30, n_right=40, left_count=0, right_count=20),
    ]).assign(kind='binary', feature='lab__tested_binary', domain='SYSTEMIC_LABS',
              priority_family='', n_left_total=30, n_right_total=40)
    inventory, names = direction_inventory(rows, PLAN['figure']['contrasts'], 8)
    assert names == ['lab__tested_binary']
    assert inventory.display_status.tolist() == [
        'VISIBLE', 'INSUFFICIENT_OBSERVED_SUPPORT', 'UNAVAILABLE_OR_NONFINITE', 'WITHHELD_DISCLOSURE']
    assert inventory.signed_effect.dropna().tolist() == [.7]
    assert not set(inventory) & {'left_count', 'right_count', 'n_left', 'n_right'}


def test_staged_audit_separate_from_failed_replay_and_preserves_release(frozen_screen, tmp_path, monkeypatch):
    release_dir, effective = frozen_screen
    inputs = read_screen(release_dir)
    inputs.baseline['demo__age_at_baseline'] = np.arange(len(inputs.baseline)) % 30 + 45
    inputs.baseline['demo__ethnicity'] = 'fixture'
    monkeypatch.setattr(entry, 'pinned_screen', lambda *_: inputs)

    def blocked(*args, **kwargs):
        raise NotEstimable('REFERENCE_LENS_REPLAY_MISMATCH')

    monkeypatch.setattr(entry, 'run_refit', blocked)
    before = entry.snapshot(release_dir)
    output = tmp_path / 'ablation'
    common = dict(graph02_release=release_dir, effective_input=effective, output=output)
    assert entry.run(**common, preflight_only=True) == 'PREFLIGHT_BLOCKED'
    assert not (output / entry.RESULTS).exists()
    assert entry.run(**common) == 'COMPLETE_WITH_LIMITATIONS'
    previous = (output / entry.RESULTS).read_bytes()
    manifests = json.loads(previous)
    assert manifests['primary']['decision'] == 'NOT_ESTIMABLE'
    assert manifests['recruitment']['enrollment']['status'] == 'NOT_ESTIMABLE'
    assert manifests['recruitment']['baseline_calendar_year']['status'] == 'AVAILABLE'
    assert (output / 'demography_ablation_directions_en.pdf').stat().st_size > 1000
    assert (output / 'demography_ablation_directions_en.png').stat().st_size > 1000
    assert entry.run(**common) == 'COMPLETE_WITH_LIMITATIONS'
    assert (output / entry.RESULTS).read_bytes() == previous
    assert entry.snapshot(release_dir) == before

    def unexpected(*args, **kwargs):
        raise RuntimeError('UNEXPECTED_FIXTURE_FAILURE')

    monkeypatch.setattr(entry, 'run_refit', unexpected)
    with pytest.raises(RuntimeError, match='UNEXPECTED_FIXTURE_FAILURE'):
        entry.run(**common)
    assert (output / entry.RESULTS).read_bytes() == previous
    failure = json.loads((output / entry.FAILURE).read_text())
    assert failure['execution_status'] == 'FAILED'
    assert failure['primary_decision'] == 'NOT_ESTIMABLE'
    assert entry.snapshot(release_dir) == before
    assert all(digest(output / name) == sha for name, sha in manifests['artifacts'].items())
