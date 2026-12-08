from importlib import import_module
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from src.studies.graph._pipeline import digest
from src._internal.studies.graph.stage03.dimensional.d03_decision import review_document
from src._internal.studies.graph.stage03.dimensional.d03_geometry import MFA, encode
from src._internal.studies.graph.stage03.dimensional.d03_pipeline import CONFIG, load_config, run
from src._internal.studies.graph.stage03.dimensional.d03_reference import BaselineRelease
from src._internal.studies.graph.stage03.dimensional.d03_stability import stability_plan
from src._internal.studies.graph.stage03.dimensional.d03_statistics import contiguous_prefix, max_test, permuted_bundle
from tests.test_graph03a_geometry import graph_model

cli = import_module('src.studies.graph.03_graph_dimensional_characterization')


def test_null_preserves_masks_and_stratum_marginals_without_mutation():
    bundle = graph_model(missing=True).panel.bundle
    original = bundle.values.copy()
    strata = pd.Series(np.arange(len(original)) % 3, index=original.index)
    permuted, possible = permuted_bundle(bundle, 1, strata)
    repeated, _ = permuted_bundle(bundle, 1, strata)
    for field in ('observed', 'applicability', 'opportunity', 'reasons'):
        pd.testing.assert_frame_equal(getattr(bundle, field), getattr(permuted, field))
    for label in strata.unique():
        for name in original:
            selected = strata == label
            assert sorted(original.loc[selected, name].dropna()) == sorted(permuted.values.loc[selected, name].dropna())
    assert possible == 1 and not original.equals(permuted.values)
    pd.testing.assert_frame_equal(original, bundle.values)
    pd.testing.assert_frame_equal(repeated.values, permuted.values)


def test_symmetric_max_statistic_and_null_incomplete():
    draws = np.random.default_rng(77).normal(size=(199, 3))
    observed = [100., 0., 100.]
    results = max_test(observed, draws, 199)
    assert results[0]['p_adj'] == results[2]['p_adj'] == .005
    assert contiguous_prefix(results, .05) == 1
    assert contiguous_prefix(max_test([0., 0., 0.], draws, 199), .05) == 0
    assert max_test(observed, draws[:-1], 199)[0]['status'] == 'INCONCLUSIVE_NULL_INCOMPLETE'
    assert max_test([1.], np.ones((199, 1)), 199)[0]['p_adj'] is None
    assert max_test([100.], np.zeros((5, 1)), 5)[0]['p_adj'] == pytest.approx(1 / 6)


def test_stability_plan_preserves_required_stress_design():
    plan = list(stability_plan(load_config(CONFIG), 'screen', 159))
    assert len([r for r in plan if r[0] == 'E2']) == 25
    assert all(len(r[2]) == 127 for r in plan if r[0] in ('E2', 'E4'))
    assert {r[3]: r[4] for r in plan if r[0] == 'E3'} == {'I1': 10, 'I6': 10, 'I3': 3, 'I4': 3}
    assert {r[3] for r in plan if r[0] == 'E4'} == {'I1', 'I6'}
    assert all(r[4] == 3 for r in plan if r[0] == 'E4')


def test_baseline_reader_rejects_historical_topology_and_unprojected_baseline(tmp_path):
    release = object.__new__(BaselineRelease)
    release.path = tmp_path
    with pytest.raises(ValueError, match='NOT_ALLOWLISTED'):
        release.read('02_patient_membership.parquet')
    (tmp_path / '02_graph_baseline_raw.csv').write_text('patient_id,ESSDAI,x0\np1,5,3\n')
    with pytest.raises(ValueError, match='BASELINE_PROJECTION_REQUIRED'):
        release.read('02_graph_baseline_raw.csv')
    with pytest.raises(SystemExit):
        cli.parse_args(['--profile', 'screen', '--resume-from', 'null', '--parent-run-dir', str(tmp_path)])


def synthetic_reference(paths):
    model = graph_model(missing=True)
    raw = encode(model, model.fit_imputer('I0', 27), model.panel.bundle, 0)
    return model, raw, MFA.fit(model, raw), dict(historical_replay='SYNTHETIC_FIXTURE')


def test_smoke_runs_all_diagnostics_and_detects_corrupt_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    # The CLI sets umask 077. Prepare a private fixture run directory the same way.
    import os
    args = cli.parse_args(['--profile', 'smoke', '--output-dir', str(tmp_path)])
    old = os.umask(0o077)
    try:
        with threadpool_limits(limits=1):
            assert run(args, synthetic_reference) == 0
            directory, = (tmp_path / 'smoke').iterdir()
            manifest = json.loads((directory / 'run_manifest.json').read_text())
            decision = json.loads((directory / 'graph03a_decision.json').read_text())
            assert manifest['phase'] == 'stability'
            assert manifest['outcome_access'] is decision['graph03b_authorized'] is False
            assert decision['status'] == 'SMOKE_ONLY'
            assert decision['gate2']['R2_MFA']['status'] == 'SMOKE_ONLY'
            assert all(digest(directory / name) == sha for name, sha in manifest['artifact_sha256'].items())
            assert pd.read_csv(directory / 'mask_prediction_cv.csv').status.eq('COMPLETE').any()
            assert pd.read_csv(directory / 'artificial_masking_results.csv').representation.eq('R3_OBS').any()
            assert pd.read_csv(directory / 'parallel_analysis.csv').n_valid.eq(5).any()
            assert pd.read_csv(directory / 'fit_manifest.csv').experiment.eq('E4').any()
            assert 'patient_id' not in (directory / 'graph03a_report.html').read_text()
            assert run(args, synthetic_reference) == 0
            (directory / 'internal_checkpoints' / 'null_N0_000.json').write_text(
                json.dumps(dict(identity='x', payload={}, checksum='x')))
            with pytest.raises(ValueError, match='CHECKPOINT_INTEGRITY_FAILURE'):
                run(args, synthetic_reference)
    finally:
        os.umask(old)


def test_review_signature_and_stale_parent(tmp_path):
    private, public, review = (tmp_path / name for name in ('private.pem', 'public.pem', 'review.json'))
    signature = Path(str(review) + '.sig')
    subprocess.run(['openssl', 'genpkey', '-algorithm', 'RSA', '-pkeyopt', 'rsa_keygen_bits:2048',
                    '-out', str(private)], capture_output=True, check=True)
    subprocess.run(['openssl', 'pkey', '-in', str(private), '-pubout', '-out', str(public)], check=True)
    manifest = dict(config_sha256='a', evidence_sha256='b', written_date='2026-12-03')
    review.write_text(json.dumps(dict(schema_version='graph03a.review.v1', gate='gate1',
        parent_manifest_sha256='test-parent', config_sha256='a', evidence_sha256='b',
        author='Synthetic fixture', justification='Signature verification test', review_id='fixture',
        date='2026-12-03', scope=['R2_MFA'], decision='CONTINUE_EXPLORATORY')))
    subprocess.run(['openssl', 'dgst', '-sha256', '-sign', str(private), '-out', str(signature), str(review)], check=True)
    assert review_document(review, public, digest(public), 'gate1', 'test-parent', manifest)[0]['scope'] == ['R2_MFA']
    with pytest.raises(ValueError, match='REVIEW_SCOPE_OR_EVIDENCE_MISMATCH'):
        review_document(review, public, digest(public), 'gate1', 'different-parent', manifest)


def test_screen_stops_at_gate_then_accepts_signed_resume(tmp_path, monkeypatch):
    import os

    pipeline = import_module('src._internal.studies.graph.stage03.dimensional.d03_pipeline')
    output = tmp_path / 'runs'
    old = os.umask(0o077)
    try:
        args = cli.parse_args(['--profile', 'screen', '--stop-after', 'missingness', '--output-dir', str(output)])

        def tiny_missingness(*args):
            return dict(mask_prediction_cv=[dict(fold=0, n_test=8, status='COMPLETE', r2=.2)])

        def tiny_null(*args):
            return {}, {rep: dict(status='NULL_COMPATIBLE', q_null=0) for rep in ('R2_MFA', 'R3_OBS')}

        monkeypatch.setattr(pipeline, 'gate1_tables', tiny_missingness)
        monkeypatch.setattr(pipeline, 'null_stage', tiny_null)
        with threadpool_limits(limits=1):
            assert run(args, synthetic_reference) == 0
            parent, = (output / 'screen').iterdir()
            manifest_path = parent / 'run_manifest.json'
            manifest = json.loads(manifest_path.read_text())
            parent_sha = digest(manifest_path)
            assert manifest['phase'] == 'missingness' and manifest['status'] == 'AWAITING_OBSERVATION_REVIEW'
            review = tmp_path / 'fixture-review.json'
            key, pub = tmp_path / 'test-private.pem', tmp_path / 'test-public.pem'
            subprocess.run(['openssl', 'genpkey', '-algorithm', 'RSA', '-pkeyopt', 'rsa_keygen_bits:2048',
                            '-out', str(key)], capture_output=True, check=True)
            subprocess.run(['openssl', 'pkey', '-in', str(key), '-pubout', '-out', str(pub)], check=True)
            review.write_text(json.dumps(dict(
                schema_version='graph03a.review.v1', gate='gate1', parent_manifest_sha256=parent_sha,
                config_sha256=manifest['config_sha256'], evidence_sha256=manifest['evidence_sha256'],
                author='Synthetic test', justification='Exercise the Screen handoff', review_id='fixture',
                date=manifest['written_date'], scope=['R2_MFA', 'R3_OBS'], decision='CONTINUE_EXPLORATORY')))
            subprocess.run(['openssl', 'dgst', '-sha256', '-sign', str(key), '-out', str(review) + '.sig',
                            str(review)], check=True)
            child_args = cli.parse_args(['--profile', 'screen', '--resume-from', 'null', '--stop-after', 'null',
                '--parent-run-dir', str(parent), '--review', str(review), '--review-key', str(pub),
                '--review-key-sha256', digest(pub), '--output-dir', str(output)])
            assert run(child_args, synthetic_reference) == 0
            child, = set((output / 'screen').iterdir()) - {parent}
            result = json.loads((child / 'run_manifest.json').read_text())
            assert result['parent_manifest_sha256'] == digest(manifest_path) == parent_sha
            assert result['phase'] == 'null' and result['status'] == 'NO_STRUCTURAL_CANDIDATE'
            assert pd.read_csv(child / 'mask_prediction_cv.csv').r2.iloc[0] == .2
    finally:
        os.umask(old)


def test_screen_runs_unsigned_by_default_and_keeps_null_gate(tmp_path, monkeypatch):
    import os
    pipeline = import_module('src._internal.studies.graph.stage03.dimensional.d03_pipeline')
    old = os.umask(0o077)
    try:
        args = cli.parse_args(['--profile', 'screen', '--output-dir', str(tmp_path)])
        monkeypatch.setattr(pipeline, 'gate1_tables', lambda *a: dict(mask_prediction_cv=[dict(fold=0, status='COMPLETE', r2=.2)]))
        monkeypatch.setattr(pipeline, 'null_stage', lambda *a: ({}, {rep: dict(status='NULL_COMPATIBLE', q_null=0) for rep in ('R2_MFA', 'R3_OBS')}))
        def unexpected(*args):
            raise AssertionError('Null-compatible families must not run candidate stability')
        monkeypatch.setattr(pipeline, 'stability_stage', unexpected)
        with threadpool_limits(limits=1):
            assert run(args, synthetic_reference) == 0
        directory, = (tmp_path / 'screen').iterdir()
        decision = json.loads((directory / 'graph03a_decision.json').read_text())
        manifest = json.loads((directory / 'run_manifest.json').read_text())
        assert manifest['phase'] == 'null'
        assert decision['gate1'] == 'CONTINUE_EXPLORATORY'
        assert decision['gate1_basis'] == 'UNSIGNED_EXPLORATORY_EXECUTION'
        assert decision['status'] == 'NO_STRUCTURAL_CANDIDATE'
        assert decision['graph03b_authorized'] is False
    finally:
        os.umask(old)


def test_unsigned_candidate_reaches_stability_without_auto_promotion(tmp_path, monkeypatch):
    import os
    pipeline = import_module('src._internal.studies.graph.stage03.dimensional.d03_pipeline')
    old = os.umask(0o077)
    try:
        args = cli.parse_args(['--profile', 'screen', '--output-dir', str(tmp_path)])
        monkeypatch.setattr(pipeline, 'gate1_tables', lambda *a: {})
        monkeypatch.setattr(pipeline, 'null_stage', lambda *a: ({}, {'R2_MFA': dict(status='STRUCTURAL_CANDIDATE', q_null=1), 'R3_OBS': dict(status='NULL_COMPATIBLE', q_null=None)}))
        monkeypatch.setattr(pipeline, 'stability_stage', lambda *a: dict(fit_manifest=[], subspace_stability=[], neighborhood_stability=[]))
        monkeypatch.setattr(pipeline, 'gate3_status', lambda *a: {'R2_MFA': dict(status='AWAITING_ROBUSTNESS_REVIEW', experiments=[]), 'R3_OBS': dict(status='NOT_RUN_GATE_BLOCKED', experiments=[])})
        with threadpool_limits(limits=1):
            assert run(args, synthetic_reference) == 0
        directory, = (tmp_path / 'screen').iterdir()
        decision = json.loads((directory / 'graph03a_decision.json').read_text())
        assert decision['status'] == 'AWAITING_ROBUSTNESS_REVIEW'
        assert decision['gate3']['R2_MFA']['status'] == 'AWAITING_ROBUSTNESS_REVIEW'
        assert decision['graph03b_authorized'] is decision['clinical_release'] is False
        assert pd.read_csv(directory / 'feature_contribution.csv').interpretation_status.eq('EXPLORATORY_UNADJUDICATED').all()
    finally:
        os.umask(old)
