"""Graph03g contracts with synthetic frozen inputs and original lab records."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from src.studies.graph._pipeline import digest
from src._internal.studies.graph.stage03 import s03_n3_model_readiness_audit as G
from src._internal.studies.graph.stage03 import s03_n3_exploratory as E
from src._internal.studies.graph.stage03 import s03_n3_exploratory_models as M
from src._internal.studies.graph.stage03 import s03_n3_exploratory_source as S
from tests.test_graph03_n3_auto import automatic, run_command, sign
from tests.test_graph03_n3_controlled import attestations
from tests.test_graph03_n3_calendar_day import calendar_originals, write_btris
from tests.test_graph03_n3_measurement_source import originals
from tests.test_graph03_n3_exploratory import (
    ANA, CELL, HEP2, POLICY, RF, RF_TEXT, URINE, bind_lineage, current, paths_before, update_graph03,
)

pytestmark = pytest.mark.skip(reason='Archived Graph03 N3 workflow. Run this test at tag graph03-n3-prearchive-2026-11-24.')


def stop_estimation(*args, **kwargs):
    raise AssertionError('03g must never run an estimator or the exploratory orchestrator')


def read_output(directory, name):
    return pd.read_csv(directory / f'03g_{name}.csv', keep_default_na=False)


@pytest.fixture
def published(current, monkeypatch):
    repo, paths, _, phasee = current
    # Frozen registry for RF and ANA plus representation-specific RF lineage.
    # Strip the test review records before 03e to emulate the pending state.
    bind_lineage(repo, paths)
    config = repo / E.CONFIGS / E.VALIDATION
    validation = yaml.safe_load(config.read_text())
    validation['characterization']['independence_reviews'] = []
    validation['n3_validation']['prespecified_outcomes'] = []
    validation['anchors'].extend(dict(source_column=source, type='binary') for source in (HEP2, URINE))
    config.write_text(yaml.safe_dump(validation))
    update_graph03(repo, paths)
    graph03 = paths['graph03_run']
    metadata = graph03 / G.GRAPH03['summary']
    summary = json.loads(metadata.read_text())
    summary['sha256_by_artifact'] = {name: digest(graph03 / name)
                                     for role, name in G.GRAPH03.items() if role != 'summary'}
    metadata.write_text(json.dumps(summary))

    eda = pd.read_parquet(paths['eda_long']).assign(unit='IU/mL', lab_date='2020-01-01')
    hep2 = eda.assign(canonical_analyte=S.LAB_SOURCES[HEP2], lab_date='2020-07-02',
                     order_identifier=eda.order_identifier + '_HEP2', order_name_original='SYNTHETIC_HEP2',
                     result_text='positive')
    eda = pd.concat([eda, hep2], ignore_index=True)
    write_btris(paths, eda, repo.parent)
    eda.to_parquet(paths['eda_long'], index=False)
    result = E.run_exploratory_auto(repo)
    assert result['n_model_pairs_estimable'] == 0
    assert result['graph03_input'] == paths['graph03_run'].name, result['data_issues']
    monkeypatch.setattr(E, '_estimate', stop_estimation)
    monkeypatch.setattr(E, '_analyze', stop_estimation)
    monkeypatch.setattr(M, '_estimate', stop_estimation)
    return repo, paths, phasee, phasee.parent / G.DESTINATION


def test_summaries_use_aggregates_and_preserve_published_zero_and_suppression(published, monkeypatch):
    repo, paths, phasee, target = published
    baseline = paths['baseline']
    manifest = G.validate_release(paths['graph02_release'])[0]
    membership = baseline.parent / G.artifact_paths(manifest)['membership']
    read = pd.read_csv

    def no_clinical_reads(path, *args, **kwargs):
        assert Path(path) not in {baseline, membership}
        return read(path, *args, **kwargs)

    monkeypatch.setattr(pd, 'read_csv', no_clinical_reads)
    monkeypatch.setattr(pd, 'read_parquet', stop_estimation)
    monkeypatch.setattr(E, 'current_source_inputs', stop_estimation)
    # A published suppressed coverage cell may encode several distinct conditions.
    coverage_path = phasee / '03e_coverage.csv'
    coverage = read(coverage_path)
    mask = (coverage.representation_id.eq('R0') & coverage.outcome.eq(ANA) & coverage.stratum.eq(S.PRIMARY)
            & coverage.provenance.eq(S.ORIGINAL) & coverage.definition_role.eq('PRIMARY'))
    coverage.loc[mask, ['status', 'n_measured', 'n_total', 'n_missing', 'measurement_fraction']] = (
        G.SUPPRESSED, np.nan, np.nan, np.nan, np.nan)
    coverage.to_csv(coverage_path, index=False)

    assert G.run_audit(repo, mode='summaries', representation='R0', strict=True)['estimators_run'] == 0
    matrix = read_output(target, 'readiness_matrix').set_index('outcome')
    assert set(matrix.index) == {RF, RF_TEXT, ANA, HEP2, URINE}
    assert matrix.approval_gate_status.eq('INDEPENDENCE_REVIEW_PENDING').all()
    assert matrix.loc[RF, 'graph03e_reason'] == 'INDEPENDENCE_REVIEW_PENDING'
    assert matrix.loc[RF, 'structural_independence_classification'] == 'STRUCTURALLY_INDEPENDENT_REVIEW_PENDING'
    assert 'independence_review_record' in matrix.loc[RF, 'missing_review_requirements']
    assert 'prespecified_outcome_for_representation_and_policy' in matrix.loc[RF, 'missing_review_requirements']
    assert matrix.loc[ANA, 'primary_measurement_status'] == G.SUPPRESSED
    assert matrix.loc[ANA, 'model_A_support_status'] == G.SUPPRESSED
    assert matrix.loc[HEP2, 'primary_measurement_status'] == 'ZERO_ELIGIBLE_MEASUREMENTS'
    assert matrix.loc[HEP2, 'source_funnel_status'] in {
        G.UNKNOWN, 'NO_LINKED_CANDIDATES_IN_PRIMARY_WINDOW'}
    assert matrix.loc[URINE, 'structural_independence_classification'] == 'LINEAGE_UNRESOLVED'


def test_secure_recompute_is_private_reproducible_and_preserves_inputs(published):
    repo, paths, phasee, target = published
    source_before = digest(paths['step10']), digest(paths['eda_long'])
    before = paths_before(paths), {path: digest(path) for path in phasee.iterdir() if path.is_file()}
    assert G.run_audit(repo, mode='secure-recompute', representation='all', strict=True)['estimators_run'] == 0
    matrix = read_output(target, 'readiness_matrix').set_index(G.PAIRS)
    assert matrix.loc['R0', HEP2].source_funnel_status == 'NO_LINKED_CANDIDATES_IN_PRIMARY_WINDOW'
    assert matrix.loc['R2', RF_TEXT].structural_independence_classification == M.DIRECT
    assert matrix.loc['R2', RF].structural_independence_classification == M.PROXY
    assert matrix.loc['R2', RF].topology_status == 'R2_EXPLORATORY_UNSTABLE'
    assert matrix.loc['R0', RF_TEXT].hypothesis_family == matrix.loc['R0', RF].hypothesis_family
    assert matrix.loc['R0', RF_TEXT].rf_primary_priority == 'QUALITATIVE_IF_NUMERIC_NOT_ESTIMABLE'
    assert matrix.loc['R0', RF].model_A_support_status == matrix.loc['R0', RF].model_B_support_status == G.SUPPRESSED
    assert matrix.loc['R0', RF].readiness_status == 'N3_REVIEW_PENDING'

    outputs = {path.name: path.read_text() for path in target.iterdir()}
    assert set(outputs) == G.OUTPUT_FILES - {'03g_failure.json'}
    assert target.stat().st_mode & 0o777 == 0o700
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in target.iterdir())
    assert all(not any(secret in contents for secret in ('SYNTHETIC_', '2020-01-01', '2020-07-02', str(repo),
                                                          'p_incremental', 'n_measured', '/data/salazarda/'))
               for contents in outputs.values())
    summary = json.loads(outputs['03g_summary.json'])
    assert summary['frozen_inputs_unchanged'] is True
    support = read_output(target, 'statistical_support')
    assert len(support) == 50
    assert set(support.status) == {G.SUPPRESSED, 'BLOCKED', 'REPRESENTATION_UNAVAILABLE'}
    assert not support.loc[support.status.eq(G.SUPPRESSED), 'reason'].any()
    assert 'support_feasible' not in support
    assert read_output(target, 'pipeline_checks').set_index('check').loc[
        'MEASUREMENT_RECONCILIATION', 'status'] == 'AGGREGATE_RECONCILED'
    queue = read_output(target, 'review_queue').set_index(G.PAIRS)
    assert not queue.index.has_duplicates
    for column in ('reviewer', 'decision', 'source_reference', 'signature'):
        assert not queue[column].any()
    assert 'AUTHORIZED_STATISTICAL_REVIEW_REQUIRED' in queue.loc[('R0', RF), 'actions']
    assert 'ESSDAI renal' in queue.loc[('R0', URINE), 'clinical_question']
    assert 'Títulos'.casefold() in queue.loc[('R0', HEP2), 'clinical_question']
    assert all(not secret in contents for secret in ('03g_config', 'n_complete_case', 'support_feasible')
               for contents in outputs.values())
    G.run_audit(repo, mode='secure-recompute', representation='all', strict=True)
    assert outputs == {path.name: path.read_text() for path in target.iterdir()}
    assert before == (paths_before(paths), {path: digest(path) for path in phasee.iterdir() if path.is_file()})
    assert source_before == (digest(paths['step10']), digest(paths['eda_long']))


def run_cli(repo, *args, config=None):
    env = os.environ.copy()
    env.pop('GRAPH03G_CONFIG', None)
    if config is not None:
        env['GRAPH03G_CONFIG'] = str(config)
    script = repo / 'src/studies/graph/03g_graph_n3_model_readiness_audit.py'
    return subprocess.run([sys.executable, str(script), *args], cwd=repo, capture_output=True, text=True, env=env)


def test_cli_runs_full_audit_without_flags_and_ignores_legacy_environment(published):
    repo, _, _, target = published
    run = run_cli(repo)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result == dict(status='AUDIT_COMPLETE_WITH_LIMITATIONS', mode='secure-recompute',
                          representations_requested=['R0', 'R1', 'R2', 'R3', 'R4'], estimators_run=0,
                          human_review_required=True, privacy_class='INTERNAL_RESTRICTED')
    assert not run.stderr
    summary = json.loads((target / '03g_summary.json').read_text())
    assert summary['representations'] == ['R0', 'R1', 'R2', 'R3', 'R4']
    assert summary['strict'] is True
    matrix = read_output(target, 'readiness_matrix')
    assert len(matrix) == 25
    assert set(matrix.outcome) == {RF, RF_TEXT, ANA, HEP2, URINE}

    legacy = run_cli(repo, config=repo / 'nonexistent-legacy-config.yaml')
    assert legacy.returncode == 0
    assert legacy.stdout == run.stdout
    rejected = run_cli(repo, '--mode', 'summaries')
    assert rejected.returncode == 2
    assert 'sin argumentos' in rejected.stderr


@pytest.mark.parametrize(('change', 'reason'), [
    ('window', 'AUDIT_WINDOW_POLICY_MISMATCH'),
    ('release', 'AUDIT_GRAPH03E_ANCESTRY_MISMATCH'),
    ('duplicate', 'AUDIT_DUPLICATE_PUBLISHED_PAIR'),
    ('missing_columns', 'AUDIT_INPUT_SCHEMA_OR_INTEGRITY_ERROR'),
    ('missing', 'AUDIT_GRAPH03E_ARTIFACT_UNAVAILABLE'),
])
def test_cli_stops_on_tampered_contract_without_echoing_paths(published, change, reason):
    repo, _, phasee, target = published
    path = phasee / '03e_summary.json'
    if change in {'window', 'release'}:
        metadata = json.loads(path.read_text())
        key = 'window_policy_version' if change == 'window' else 'graph02_release_sha256'
        metadata[key] = 'SYNTHETIC_CORRUPT'
        path.write_text(json.dumps(metadata))
    if change in {'duplicate', 'missing_columns'}:
        path = phasee / '03e_independence_audit.csv'
        df = pd.read_csv(path)
        df = pd.concat([df, df.iloc[[0]]]) if change == 'duplicate' else df.drop(columns='classification')
        df.to_csv(path, index=False)
    if change == 'missing':
        (phasee / '03e_independence_audit.csv').unlink()
    run = run_cli(repo)
    assert run.returncode == 1 and json.loads(run.stdout)['reason'] == reason
    assert all(secret not in run.stderr + run.stdout for secret in ('SYNTHETIC_', str(repo)))
    assert json.loads((target / '03g_summary.json').read_text())['status'] == 'AUDIT_FAILED'
    assert reason in read_output(target, 'pipeline_checks').reason.values
    matrix = read_output(target, 'readiness_matrix').set_index(G.PAIRS)
    assert matrix.loc['R2', RF_TEXT].structural_class == M.DIRECT


def test_api_rejects_output_overlap(published):
    repo, _, phasee, _ = published
    with pytest.raises(G.AuditError, match='AUDIT_OUTPUT_OVERLAPS_INPUT'):
        G.run_audit(repo, output_dir=phasee)


def test_published_coverage_drift_stops_affected_step_and_preserves_lineage(published):
    repo, _, phasee, target = published
    path = phasee / '03e_coverage.csv'
    coverage = pd.read_csv(path)
    target_pair = (coverage.representation_id.eq('R0') & coverage.outcome.eq(HEP2)
                   & coverage.provenance.eq(S.ORIGINAL) & coverage.stratum.eq(S.PRIMARY))
    coverage.loc[target_pair, 'n_measured'] = CELL
    coverage.to_csv(path, index=False)
    result = G.run_audit(repo)
    assert result['status'] == 'AUDIT_FAILED'
    assert result['reason'] == 'PUBLISHED_SELECTION_OR_COVERAGE_DRIFT'
    matrix = read_output(target, 'readiness_matrix').set_index(G.PAIRS)
    assert matrix.loc['R2', RF_TEXT].structural_class == M.DIRECT
    assert set(matrix.model_A_support_status) == {'INTEGRITY_BLOCKED', 'REPRESENTATION_UNAVAILABLE'}
    assert not matrix.primary_measurement_status.isin({'ZERO_ELIGIBLE_MEASUREMENTS', 'MEASUREMENTS_OBSERVED'}).any()
    assert pd.read_csv(path).loc[target_pair, 'n_measured'].iloc[0] == CELL


@pytest.mark.parametrize(('total', 'group_two', 'events', 'reason'), [
    (29, 14, None, 'INSUFFICIENT_COMPLETE_CASE_COMMUNITY_SUPPORT'),
    (30, 7, None, 'INSUFFICIENT_COMPLETE_CASE_COMMUNITY_SUPPORT'),
    (30, 8, None, ''),
    (30, 15, 4, 'INSUFFICIENT_BINARY_COMMUNITY_SUPPORT'),
    (30, 15, 5, ''),
    (30, 15, 11, 'INSUFFICIENT_BINARY_COMMUNITY_SUPPORT'),
    (30, 15, 10, ''),
])
def test_support_matches_03e_boundaries(total, group_two, events, reason):
    frame = support_frame(total, group_two)
    if events is not None:
        for _, group in frame.groupby('community_id'):
            frame.loc[group.index, 'value'] = (np.arange(len(group)) < events).astype(float)
        frame['demo__age_at_baseline'] = 40.0
    numeric = events is None
    engine, prepared = M._model_support(frame, numeric, POLICY['models'], CELL)
    diagnostics, ready = G._support(frame, numeric, POLICY['models'], CELL, False)
    assert engine.get('reason', '') == reason
    if events in (4, 11):
        assert diagnostics['A']['status'] == diagnostics['B']['status'] == G.SUPPRESSED
        assert diagnostics['A']['reason'] == diagnostics['B']['reason'] == ''
    else:
        assert ready == (prepared is not None)
        assert all(reason in diagnostics[model]['reason'] for model in ('A', 'B'))


def support_frame(total, group_two):
    return pd.DataFrame({'value': np.arange(total, dtype=float),
                         'community_id': ['1'] * (total - group_two) + ['2'] * group_two,
                         'demo__age_at_baseline': np.random.default_rng(79).normal(49, 3, total),
                         'demo__sex': 'female', 'clinical_baseline_date': '2020-01-01'})


def test_separate_design_support_and_residual_df():
    frame = support_frame(30, 15)
    frame['clinical_baseline_date'] = [f'{1890 + 5 * (i % 19)}-01-01' for i in range(30)]
    diagnostics, ready = G._support(frame, True, POLICY['models'], CELL, False)
    engine, _ = M._model_support(frame, True, POLICY['models'], CELL)
    assert not ready and 'INSUFFICIENT_RESIDUAL_DF' in engine['reason']
    assert diagnostics['A']['status'] == G.PASS
    assert diagnostics['B']['reason'] == 'INSUFFICIENT_RESIDUAL_DF'


def test_recompute_unavailable_source_keeps_published_evidence(published, monkeypatch):
    repo, _, _, target = published
    load = E.current_source_inputs

    def without_eda(*args, **kwargs):
        tables, records, issues = load(*args, **kwargs)
        tables.pop('eda_long')
        return tables, records, issues

    monkeypatch.setattr(E, 'current_source_inputs', without_eda)
    G.run_audit(repo, mode='secure-recompute', strict=True)
    rows = read_output(target, 'readiness_matrix').set_index(G.PAIRS)
    assert rows.loc['R0', HEP2].primary_measurement_status == 'ZERO_ELIGIBLE_MEASUREMENTS'
    assert rows.loc['R0', RF].model_A_support_status == G.UNAVAILABLE
    assert rows.loc['R0', RF].data_availability_status == G.UNAVAILABLE
    assert read_output(target, 'pipeline_checks').set_index('check').loc['eda_long', 'status'] == G.UNAVAILABLE


@pytest.mark.parametrize(('source', 'changes', 'stage', 'original'), [
    (RF_TEXT, {'result_text': 'borderline'}, 'INVALID_OR_CENSORED_RESULT', 'UNKNOWN_RESULT_TOKEN'),
    (RF, {'unit': 'incorrect_unit'}, 'ASSAY_DEFINITION_UNAVAILABLE_OR_INCOMPARABLE', 'NUMERIC_UNIT_UNAVAILABLE'),
    (RF, {'order_name_original': None}, 'ASSAY_DEFINITION_UNAVAILABLE_OR_INCOMPARABLE',
     'ORIGINAL_TEST_DEFINITION_UNAVAILABLE'),
    (RF, {'lab_date': '2020-07-02T01:00:00+05:00'}, 'OUTSIDE_0_TO_6M', 'AFTER_6M'),
    (RF, {'specimen_date_origin': None}, 'COLLECTION_DATE_UNVERIFIED', S.EDA_ONLY),
    (RF, {'lab_date': None}, 'COLLECTION_DATE_UNVERIFIED', 'DATE_MISSING'),
    (HEP2, {}, 'NO_RECOGNIZED_OUTCOME_MAPPING', ''),
])
def test_funnel_distinguishes_first_losses(calendar_originals, source, changes, stage, original):
    paths, _, _, _ = calendar_originals
    eda = pd.read_parquet(paths['eda_long']).iloc[:20].assign(
        unit='IU/mL', lab_date='2020-07-01T23:45:00-05:00',
        specimen_date_origin='Collected Date Time')
    eda = eda.assign(**changes).assign(specimen_datetime=lambda rows: rows.lab_date)
    tables = {role: pd.read_parquet(paths[role]) for role in ('step10', 'context')}
    tables['eda_long'] = eda
    baseline = pd.read_csv(paths['baseline'], dtype={'patient_id': 'string'})
    candidates = S._candidates(tables, baseline, S._btris_records({}, []), POLICY)
    result = S._outcome(candidates, source, POLICY)
    rows, first = G._funnel(result, pd.DataFrame({'_patient_match': S.NORMALIZE(eda.patient_id)}), source, CELL)
    assert first == stage
    assert not len(S.primary_measurements(result))
    if original:
        assert original in {row.get('original_reason') for row in rows}
    if stage in {'INVALID_OR_CENSORED_RESULT', 'ASSAY_DEFINITION_UNAVAILABLE_OR_INCOMPARABLE'}:
        assert result.inventory.window_bin.eq('DAY91_TO_6M').all()


def test_funnel_distinguishes_empty_source_and_suppresses_small_complements(calendar_originals):
    paths, _, _, _ = calendar_originals
    eda = pd.read_parquet(paths['eda_long']).iloc[:20].assign(
        unit='IU/mL', lab_date='2020-07-01', specimen_date_origin='Collected Date Time')
    tables = {role: pd.read_parquet(paths[role]) for role in ('step10', 'context')}
    baseline = pd.read_csv(paths['baseline'], dtype={'patient_id': 'string'})

    def audit(frame):
        candidates = S._candidates(dict(tables, eda_long=frame), baseline, S._btris_records({}, []), POLICY)
        return G._funnel(S._outcome(candidates, RF, POLICY),
                         pd.DataFrame({'_patient_match': S.NORMALIZE(frame.patient_id)}), RF, CELL)

    _, empty = audit(eda.iloc[0:0])
    assert empty == 'NO_SOURCE_ROWS'
    eda.loc[eda.index[0], 'lab_date'] = '2020-07-02'
    eda['specimen_datetime'] = eda.lab_date
    rows, suppressed = audit(eda)
    assert suppressed == G.SUPPRESSED
    assert all(row['status'] == G.SUPPRESSED and not row.get('reason') and not row.get('original_reason')
               for row in rows)


def test_contract_review_is_recorded_without_disclosing_fit_readiness(published):
    repo, _, _, target = published
    config = repo / E.CONFIGS / E.VALIDATION
    validation = yaml.safe_load(config.read_text())
    for rep, outcome in [('R0', RF), ('R2', RF_TEXT)]:
        scope = dict(representation_id=rep, source_column=outcome,
                     window_policy_version=G.baseline_policy().policy_version)
        validation['characterization']['independence_reviews'].append(dict(
            scope, **G.REVIEWS, reviewer='SYNTHETIC_PERSON',
            source_reference='/SYNTHETIC_PRIVATE_PATH', baseline_window='six months'))
        validation['n3_validation']['prespecified_outcomes'].append(scope)
    config.write_text(yaml.safe_dump(validation))
    G.run_audit(repo, mode='secure-recompute', representation='all', strict=True)
    rows = read_output(target, 'readiness_matrix').set_index(G.PAIRS)
    assert rows.loc['R0', RF].readiness_status == 'N3_REVIEW_RECORDED_READINESS_UNVERIFIED'
    assert rows.loc['R0', RF].review_status == 'CONTRACT_RECORD_PRESENT'
    assert rows.loc['R0', RF].graph03e_reason == 'INDEPENDENCE_REVIEW_PENDING'
    assert rows.loc['R2', RF_TEXT].approval_gate_status == G.PASS
    assert rows.loc['R2', RF_TEXT].readiness_status == 'N1_DESCRIPTIVE'
    assert 'SYNTHETIC_PRIVATE_PATH' not in (target / '03g_independence_lineage.csv').read_text()



def test_one_community_and_model_b_rank_deficiency_are_distinct():
    single = support_frame(30, 0)
    private = {}
    G._support(single, True, POLICY['models'], CELL, True, private=private)
    assert all('INSUFFICIENT_COMMUNITIES' in item['reasons'] for item in private.values())
    frame = support_frame(30, 15)
    frame['demo__sex'] = frame.community_id.map({'1': 'female', '2': 'male'})
    diagnostics, ready = G._support(frame, True, POLICY['models'], CELL, False)
    assert not ready
    assert diagnostics['A']['status'] == G.PASS
    assert diagnostics['B']['reason'] == 'RANK_DEFICIENT_DESIGN'


def test_binary_event_parameter_rules_are_diagnosed_under_suppression():
    frame = support_frame(30, 15)
    frame['demo__sex'] = ['male', 'female'] * 15
    frame['value'] = ([0, 1] * 15)
    private = {}
    public, ready = G._support(frame, False, POLICY['models'], CELL, True, private=private)
    assert not ready
    assert all(public[model]['status'] == G.SUPPRESSED and not public[model]['reason'] for model in ('A', 'B'))
    assert all(private[model]['support_computed'] for model in ('A', 'B'))
    assert private['A']['n_parameters'] == 3
    assert private['B']['n_parameters'] == 4
    assert 'INSUFFICIENT_EVENTS_PER_PARAMETER' not in private['A']['reasons']
    assert 'INSUFFICIENT_EVENTS_PER_PARAMETER' in private['B']['reasons']


def test_publication_independent_of_new_protected_support_results(published, monkeypatch):
    repo, _, _, target = published
    call = G._support
    G.run_audit(repo)
    before = {path.name: path.read_bytes() for path in target.iterdir()}

    def with_different_support(frame, numeric, policy, cell, protected, **kwargs):
        changed = frame.assign(demo__age_at_baseline='SYNTHETIC_PRIVATE_COVARIATE')
        return call(changed, numeric, policy, cell, protected, **kwargs)

    monkeypatch.setattr(G, '_support', with_different_support)
    G.run_audit(repo)
    assert before == {path.name: path.read_bytes() for path in target.iterdir()}


def test_raw_source_error_is_never_exposed(published, monkeypatch):
    repo, _, _, target = published

    def raw_error(*args, **kwargs):
        raise ValueError(f'{repo}/SYNTHETIC_PATIENT_PRIVATE_VALUE')

    monkeypatch.setattr(E, 'current_source_inputs', raw_error)
    result = G.run_audit(repo)
    assert result['reason'] == 'AUDIT_INPUT_SCHEMA_OR_INTEGRITY_ERROR'
    assert all('SYNTHETIC_PATIENT_PRIVATE_VALUE' not in path.read_text() and str(repo) not in path.read_text()
               for path in target.iterdir())


def test_consume_only_verified_existing_controlled_review(published, automatic, tmp_path):
    from src._internal.studies.graph.stage03 import s03_n3_controlled as controlled

    repo, paths, _, target = published
    private = automatic[2]
    inference = private / 'institution' / 'inference'
    decisions = inference / 'decisions'
    decisions.mkdir(parents=True)
    (private / 'trust').mkdir(exist_ok=True)
    context = E._source_settings(repo)[1]['context']
    reviewed = private / 'stages' / 'build-reviewed' / 'synthetic' / 'source' / 'runs' / 'synthetic'
    reviewed.mkdir(parents=True)
    measurements = reviewed / 'reviewed_instrument_measurements.parquet'
    pd.DataFrame({'synthetic': []}).to_parquet(measurements)
    plan = yaml.safe_load((repo / E.CONFIGS / 'n3_controlled_inference.yaml').read_text())
    spec = dict(representation_id='R0', source_column=RF, requested_models=['A', 'B'],
                n1_basis=[], use_pop=False, topology_scope='full', model_family='gaussian_ols',
                hypothesis_family='rheumatoid_factor')
    plan.update(outcomes=[spec], authorized_reviewers=['SYNTHETIC_ONLY_REVIEWER'], decisions=[],
                input_sha256=controlled.input_pins(paths['graph03_run'], paths['graph02_release'],
                                                   context, measurements, repo))
    attestations(decisions, plan, spec)
    plan['decisions'] = [item for item in plan['decisions'] if item['section'] == 'independence']
    plan_path = inference / 'active.yaml'
    plan_path.write_text(yaml.safe_dump(plan))
    key, signature = tmp_path / 'review-private.pem', inference / 'active.sig'
    run_command('openssl', 'genpkey', '-algorithm', 'RSA', '-pkeyopt', 'rsa_keygen_bits:2048', '-out', str(key))
    run_command('openssl', 'pkey', '-in', str(key), '-pubout', '-out', str(private / 'trust' / 'pair_public.pem'))
    sign(plan_path, signature, key)
    G.run_audit(repo)
    queue = read_output(target, 'review_queue').set_index(G.PAIRS)
    assert queue.loc['R0', RF].controlled_review_evidence == 'CONTROLLED_RECORD_CONTENT_VERIFIED'
    assert queue.loc['R0', RF].review_status == 'PENDING'
    assert not queue.signature.any()
    assert 'SYNTHETIC_ONLY_REVIEWER' not in (target / '03g_REVIEW_PACKET.md').read_text()
    signature.write_bytes(b'synthetic invalid signature')
    G.run_audit(repo)
    queue = read_output(target, 'review_queue').set_index(G.PAIRS)
    assert queue.loc['R0', RF].controlled_review_evidence == 'PENDING'
