#!/usr/bin/env python3
"""Audit corrected R0/I0 through the PCA quality gate on the frozen study cohort."""
from argparse import ArgumentParser
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.studies.graph._pipeline import digest, git_commit, load_pipeline, output_root, stage_outputs, write_json
from src._internal.studies.graph.stage02.s02_demography_ablation import exclude_demography
from src._internal.studies.graph.stage02.s02_observed_scaling import APPROVED_POLICY as POLICY, ObservedR0, representation_qc, variance_by_feature, QC_DOMAIN_ALIASES
from src._internal.studies.graph.stage02.s02_reconstruction_data import NotEstimable, child_seed, fingerprint

diagnosis = import_module('src.studies.graph.02_graph_scaling_diagnosis')
support = diagnosis.frozen_support
DEFAULT_REVIEW = Path(__file__).with_name('configs') / 'observed_scaling_review.json'
ABLATION = DEFAULT_REVIEW.with_name('demography_ablation.json')
OUTPUT = diagnosis.OUTPUT.with_name('pre_mapper')
STATUS = 'representation_qc.json'
MANIFEST = 'run_manifest.json'
REGISTRY = 'transformation_registry.csv'
FILES = {
    REGISTRY, STATUS, MANIFEST, diagnosis.CSV, diagnosis.SUMMARY, 'observed_scaler_audit.csv',
    'feature_contribution.csv', 'block_weights.csv', 'construct_contribution_by_block.csv',
    'domain_contribution_by_pc.csv', 'original_domain_contribution_by_pc.csv', 'retained_squared_loadings.csv', 'pca_components.csv',
    'community_stability.csv', 'resampling_attempts.csv', 'resampling_matching.csv', 'i3_matching.csv',
    'i3_attempts.csv', 'region_selection.json', 'community_membership_internal.csv', 'baseline_selection_internal.csv',
    'reference_coverage.csv', 'phase_d_qc.json', 'mapper_nodes_internal.csv', 'mapper_edges.csv', 'community_dictionary.csv',
}


def load_review(path):
    review = json.loads(path.read_text())
    template = json.loads(DEFAULT_REVIEW.read_text())
    support.require(isinstance(review, dict), 'INVALID_OBSERVED_SCALING_REVIEW_CONTRACT')
    sources = review.get('sources', {})
    gate = review.get('domain_gate', {})
    fields = ('schema_version', 'policy', 'historical_source_count', 'corrected_construct_count', 'corrected_lab_count')
    support.require(all(review.get(key) == template[key] for key in fields)
                    and isinstance(sources, dict) and template['sources'].keys() == sources.keys()
                    and all(isinstance(row, dict) and row.get('decision') == 'OBSERVED_LOG_APPROVED'
                            and row.get('reference_rule') == 'observed_median_then_q3' for row in sources.values())
                    and review.get('investigator_approval') == template['investigator_approval']
                    and isinstance(gate, dict) and gate.get('minimum') == .01 and type(gate.get('approved')) is bool
                    and (not gate['approved'] or isinstance(gate.get('evidence'), str) and gate['evidence'].strip()),
                    'INVALID_OBSERVED_SCALING_REVIEW_CONTRACT')
    return review


def write_tables(target, tables):
    for name, table in tables.items():
        table.to_csv(target / name, index=False)


def code_fingerprint():
    graph = Path(__file__).parent
    internal = ROOT / 'src/_internal/studies/graph'
    paths = [Path(__file__), Path(diagnosis.__file__), Path(support.__file__),
             *graph.glob('_*.py'), *(internal / 'stage02').glob('s02_*.py'),
             *(internal / '_01_run_topological_phenotyping').glob('*.py')]
    return fingerprint([(str(path.relative_to(ROOT)), digest(path)) for path in sorted(paths)])


def prepare_reference(replay, review):
    frozen = replay[2]
    require = support.require
    plan = json.loads(ABLATION.read_text())['ablation']
    panel = exclude_demography(frozen, plan, require_supported=False)
    domains = {domain: n for domain, n in support.DOMAIN_SIZES.items() if domain != plan['exclude_domain']}
    meta = panel.bundle.metadata
    require(len(frozen.bundle.metadata) == review['historical_source_count']
            and meta.construct.nunique() == review['corrected_construct_count']
            and meta.family.str.upper().eq('LAB').sum() == review['corrected_lab_count']
            and meta.domain.value_counts().to_dict() == domains,
            'CORRECTED_FROZEN_PANEL_IDENTITY_MISMATCH')
    require(review['sources'].keys() <= set(meta.index), 'REVIEW_SOURCE_OUTSIDE_CORRECTED_FROZEN_PANEL')
    model = ObservedR0(panel, review['sources'])
    eligible = set(model.scaler.audit.loc[model.scaler.audit.decision.ne('IDENTITY_NOT_ELIGIBLE'), 'source'])
    prespecified = set(load_review(DEFAULT_REVIEW)['sources'])
    require(eligible == prespecified, 'CORRECTED_LOG_CANDIDATE_SET_MISMATCH')
    qc_domains = model.scaler.audit.drop_duplicates('construct').qc_domain.value_counts().to_dict()
    require(qc_domains == {'IMMUNOLOGY': 24, 'SYSTEMIC_LABS': 52, 'SALIVARY_GLAND': 7,
                           'IMAGING': 5, 'SYMPTOMS_QOL': 15}, 'CORRECTED_QC_DOMAIN_COUNTS_MISMATCH')
    return model, tuple(sorted(qc_domains))


def compare_historical(tables, model, historical_space):
    audit = model.scaler.audit
    before = historical_space.legacy_rep.pca_input(historical_space.raw)
    meta = audit[['encoded', 'source', 'construct', 'domain', 'family', 'qc_domain']]
    # Measure both shares on the common non-demographic panel. The historical
    # column variances still come from the original PCA input, with original weights.
    history = variance_by_feature(before.loc[:, audit.encoded], meta)
    after = tables['observed_scaler_audit.csv']
    after['historical_weighted_variance'] = after.encoded.map(history.variance)
    features = tables['feature_contribution.csv']
    for key in ('source', 'construct', 'domain', 'original_clinical_domain', 'family'):
        chosen = features.level.eq(key)
        features.loc[chosen, 'historical_common_panel_share'] = features.loc[chosen, 'name'].map(
            history.groupby(key).share.sum())
    chosen = features.level.eq('encoded')
    features.loc[chosen, 'historical_common_panel_share'] = features.loc[chosen, 'name'].map(history.share)
    features['share_change'] = features.share - features.historical_common_panel_share


def evaluate_reference(model, domains, gate, *, capture=None):
    reasons = []
    if gate['minimum'] != .01:
        raise ValueError('INVALID_OBSERVED_SCALING_DOMAIN_MINIMUM')
    if model.scaler.pending:
        reasons.append('PENDING_TRANSFORMATION_REVIEW')
    if not gate['approved']:
        reasons.append('DOMAIN_MINIMUM_AWAITING_APPROVAL')
    if reasons:
        return dict(status='QC_BLOCKED', reasons=reasons, n_pca_fits=0), {}
    seed = child_seed(model.panel.protocol.seed, POLICY, 'R0', 'I0', 'NATIVE', 0)
    imputer = model.fit_imputer('I0', seed)
    try:
        space, completion = model.space(imputer)
    except support.legacy.BlockNotEstimable as exc:
        return dict(status='QC_BLOCKED', reasons=['S3_BLOCK_NOT_ESTIMABLE'], n_pca_fits=0), {
            'block_weights.csv': exc.balance_audit}
    except ValueError as exc:
        if str(exc).startswith('S3 PCA could not reach target variance'):
            return dict(status='QC_BLOCKED', reasons=['S3_PCA_VARIANCE_TARGET_NOT_REACHED'], n_pca_fits=1), {
                'block_weights.csv': exc.balance_audit}
        raise
    qc, tables = representation_qc(model, space, completion, domains, domain_minimum=gate['minimum'])
    qc.update(n_pca_fits=1, n_retained_components=qc['n_components'])
    if qc['status'] == 'PASS' and capture is not None:
        capture['space'] = space
    return qc, tables


def run(release_path, original_dir, review_path, output, *, phase_d=False):
    release_path, original_dir, review_path, output = (
        path.resolve() for path in (release_path, original_dir, review_path, output))
    for path in (release_path, original_dir, diagnosis.OUTPUT, diagnosis.OUTPUT.with_name('phase_a'),
                 ROOT / 'outputs' / 'graph02_demography_ablation', ROOT / 'outputs' / 'graph02_reconstruction',
                 output_root(load_pipeline(), '02') / 'reconstruction'):
        support.require(not output.is_relative_to(path) and not path.is_relative_to(output),
                        'OBSERVED_SCALING_OUTPUT_OVERLAPS_PROTECTED_INPUTS')
    review = load_review(review_path)
    review_hash = digest(review_path)
    original_hashes = {name: digest(original_dir / name) for name in (diagnosis.CSV, diagnosis.SUMMARY)}
    source_hash = digest(release_path / support.MANIFEST)
    code_hash = code_fingerprint()
    run_id = fingerprint(POLICY, 'phase_d' if phase_d else 'pre_mapper', source_hash, original_hashes, digest(ABLATION), review_hash, code_hash)
    destination = output / run_id[:24]
    qc = dict(status='QC_BLOCKED', phase='B/C pre-Mapper', policy=POLICY, n_mapper_refits=0,
              n_pca_fits=None, construct_limit=.10, domain_minimum=.01,
              domain_minimum_approved=review['domain_gate']['approved'],
              visibility='INTERNAL_RESTRICTED_INSTITUTIONAL_REVIEW_BEFORE_SHARING')
    with stage_outputs({'audit': destination}, lambda _, name: name in FILES,
                       failure=('audit', 'pre_mapper_failure.json'), completion=destination / STATUS) as staging:
        target = staging['audit']
        training_id = None
        try:
            replay = diagnosis.frozen_replay(release_path)
            audit, revision = diagnosis.summarize_replay(replay, original_dir=original_dir)
            support.require(revision['original_sha256'] == original_hashes, 'ORIGINAL_DIAGNOSIS_CHANGED_DURING_RUN')
            write_tables(target, {diagnosis.CSV: audit})
            write_json(target / diagnosis.SUMMARY, revision)
            model, domains = prepare_reference(replay, review)
            registry = model.scaler.audit.drop_duplicates('source').drop(
                columns=['encoded', 'center', 'scale', 'scale_rule', 'estimable', 'n_levels_observed',
                         'observed_scaled_variance'])
            write_tables(target, {REGISTRY: registry, 'observed_scaler_audit.csv': model.scaler.audit})
            training_id = model.scaler.training_id
            qc['pending_transformation_sources'] = model.scaler.pending
            qc['prespecified_domains'] = list(domains)
            captured = {}
            result, tables = evaluate_reference(model, domains, review['domain_gate'], capture=captured)
            if 'feature_contribution.csv' in tables:
                compare_historical(tables, model, replay[3])
            write_tables(target, tables)
            qc.update(result)
            if phase_d and qc['status'] == 'PASS':
                from src._internal.studies.graph.stage02.s02_observed_scaling_phase_d import execute_phase_d
                try:
                    d_status, d_tables = execute_phase_d(model, captured['space'], domains, run_id)
                    for name, table in d_tables.items():
                        if isinstance(table, dict):
                            write_json(target / name, table)
                        else:
                            write_tables(target, {name: table})
                    qc['phase_d'] = d_status
                    qc['n_mapper_refits'] = d_status['n_mapper_attempts']
                except (ValueError, ArithmeticError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
                    qc['phase_d'] = dict(status='FAILED', reason=type(exc).__name__)
            elif phase_d:
                qc['phase_d'] = dict(status='NOT_RUN_QC_BLOCKED', n_mapper_attempts=0)
        except NotEstimable as exc:
            qc['reasons'] = [str(exc)]
        except (ArithmeticError, ValueError, KeyError, TypeError, OSError, np.linalg.LinAlgError) as exc:
            qc['reasons'] = [type(exc).__name__]
        manifest = dict(profile='r0_observed_scaling', phase=qc['phase'], status=qc['status'], run_id=run_id,
                        policy=POLICY, git_commit=git_commit(), code_sha256=code_hash,
                        training_id=training_id, original_diagnosis_sha256=original_hashes,
                        review_sha256=review_hash, source_release_sha256=source_hash,
                        source_release=support.RELEASE_ID, source_experiment=support.EXPERIMENT_IDS['I0', 0],
                        seed=20261130, domain_gate=review['domain_gate'], dependencies=support.dependency_versions(),
                        investigator_approval=review['investigator_approval'],
                        phase_d_requested=phase_d, phase_d=qc.get('phase_d'),
                        n_mapper_refits=qc['n_mapper_refits'], clinical_release=False,
                        artifact_sha256={path.name: digest(path) for path in target.iterdir()})
        write_json(target / STATUS, qc)
        manifest['artifact_sha256'][STATUS] = digest(target / STATUS)
        write_json(target / MANIFEST, manifest)
    return qc, destination


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--release-dir', type=Path, default=support.RELEASE)
    parser.add_argument('--original-dir', type=Path, default=diagnosis.OUTPUT.with_name('phase_a'))
    parser.add_argument('--review', type=Path, default=DEFAULT_REVIEW)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--phase-d', action='store_true', help='Run only the approved 25 I0 refits and 3 I3 draws after PASS')
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=1):
            qc, output = run(args.release_dir, args.original_dir, args.review, args.output_dir, phase_d=args.phase_d)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print('QC_BLOCKED', type(exc).__name__, str(exc) if isinstance(exc, NotEstimable) else '', file=sys.stderr)
        return 1
    print(qc['status'], output)
    return int(qc['status'] != 'PASS' or (args.phase_d and qc.get('phase_d', {}).get('status') != 'COMPLETE'))


if __name__ == '__main__':
    sys.exit(main())
