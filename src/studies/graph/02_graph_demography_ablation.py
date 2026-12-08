#!/usr/bin/env python3
"""Run the targeted Graph02 Screen refit and original-C0 recruitment audit."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.studies.graph._pipeline import digest, git_commit, load_pipeline, output_lock, save_table, stage_outputs, write_json
from src._internal.studies.graph.stage02 import s02_demography_ablation as ablation
from src._internal.studies.graph.stage02.s02_contracts import MANIFEST as COMPANION, safe_artifact
from src._internal.studies.graph.stage02.s02_reconstruction_data import fingerprint
from src._internal.studies.graph.stage02.s02_reconstruction_run import dependency_versions
from src._internal.studies.graph.stage03.s03_demography_recruitment import audit_recruitment
from src._internal.studies.graph.stage03.s03_demography_reporting import (
    SUPPORT_DEFINITION, clinical_profiles, frozen_directions, plot_directions, primary_longitudinal,
)
from src._internal.studies.graph.stage03.s03_screen_release import ENDPOINT_RANGES, RELEASE, read_effective, read_screen

audit = ablation.audit
PLAN = Path(__file__).parent / 'configs/demography_ablation.json'
PLAN_SHA256 = '4a35149011ffed9982f79cf94acc5a108a84dbc0c563d4a5a571a8eee861cd16'
OUTPUT = ROOT / 'outputs/graph02_demography_ablation'
PREFIX = 'demography_ablation_'
RESULTS = PREFIX + 'results.json'
FAILURE = PREFIX + 'failure.json'
INPUT_ERRORS = (OSError, ValueError, KeyError, TypeError, ArithmeticError, RuntimeError, np.linalg.LinAlgError)


def reason(exc):
    # Backend and parser errors can include individual source values.
    message = str(exc)
    return message if re.fullmatch(r'[A-Z][A-Z0-9_]{2,100}', message) else type(exc).__name__


def read_plan():
    payload = PLAN.read_bytes()
    if sha256(payload).hexdigest() != PLAN_SHA256:
        raise ValueError('PRESPECIFIED_PLAN_HASH_MISMATCH')
    return payload, json.loads(payload)


def run_reference(inputs, plan, qc, log):
    pin, matching = plan['reference'], plan['matching']
    release = inputs.release
    ref = audit.reference_topology(release)
    # The CLI directory ID and the internal reconstruction ID use distinct
    # fingerprints. Verify the latter through its pinned experiment identity.
    experiment_id = fingerprint(release.manifest['run_id'], release.manifest['cohort_id'], 'values',
                                dict(representation='R0', method='I0', panel='NATIVE', draw=0),
                                pin['feature_set_id'])[:24]
    audit.require(release.manifest['git_commit'] == pin['source_commit']
                  and release.manifest['reference_config_id'] == pin['configuration']
                  and ref.row.experiment_id == experiment_id == pin['experiment_id']
                  and ref.row.feature_set_id == pin['feature_set_id']
                  and ref.row.seed == pin['experiment_seed']
                  and ref.communities[matching['primary_reference']] == inputs.communities['C0']
                  and ref.communities[matching['secondary_reference']] == inputs.communities['C2'],
                  'PINNED_SCREEN_IDENTITY_MISMATCH')
    audit.require((audit.MIN_CANDIDATE, audit.MIN_REFERENCE, audit.MATCH_THRESHOLD, audit.RTOL, audit.ATOL) ==
                  (matching['minimum_candidate_size'], matching['minimum_global_reference_size'],
                   matching['jaccard_threshold'], pin['lens_rtol'], pin['lens_atol']), 'PINNED_PIPELINE_RULE_MISMATCH')
    obs = audit.observation(release)
    _, selection = audit.baseline_reassignment(release, inputs.baseline.index)
    panel, encoded = audit.panel_features(obs, ref)
    audit.require(len(panel) == pin['source_constructs'] and len(encoded) == pin['encoded_columns'],
                  'PINNED_PANEL_DIMENSIONS_MISMATCH')
    frozen = audit.frozen_panel(release, obs, ref, panel, encoded, selection, log)
    audit.require(set(frozen.bundle.values.index) == set(inputs.baseline.index), 'FROZEN_REFERENCE_COHORT_MISMATCH')
    qc.update(frozen_panel=ablation.feature_qc(frozen), cohort_fingerprint=release.manifest['cohort_id'],
              reconstruction_run_id=release.manifest['run_id'],
              frozen_software=release.manifest.get('dependencies', {}),
              checked_baseline_episode_keys=True, graph03_c0_set_equals_graph02=True,
              pipeline_config_sha256=release.compatibility['config_sha256'],
              reconstruction_config_sha256=frozen.protocol.sha256,
              frozen_cohort=dict(size=len(inputs.baseline), covered=len(ref.covered), c0=len(inputs.communities['C0'])),
              fixed_fit_rules={key: frozen.config[key] for key in
                               ('analysis_mode', 'feature_policy', 'random_seed', 'pca', 'mapper', 'community_detection')},
              imputation_support_rules={key: frozen.protocol.settings[key] for key in ('min_observations', 'min_fraction')})
    return ref, frozen


def run_refit(inputs, plan, qc, log, tables, *, preflight_only):
    ref, frozen = run_reference(inputs, plan, qc, log)
    lens = audit.reference_lens(inputs.release, ref, frozen.bundle.values.index)
    try:
        _, original_space, _, _ = audit.replay(frozen, ref, lens, log)
    except ValueError as exc:
        if str(exc).startswith('S3 PCA could not reach'):
            raise audit.NotEstimable('REFERENCE_PCA_VARIANCE_TARGET_NOT_REACHED') from exc
        raise
    original_features, original_blocks = ablation.weighting_audit(frozen, original_space, 'reference')
    tables.update(feature_audit=original_features, block_weights=original_blocks)
    positive = ablation.verify_reference_mapper(original_space, frozen, ref, inputs.release, log)
    reduced = ablation.exclude_demography(frozen, plan['ablation'])
    qc.update(candidate_panel=ablation.feature_qc(reduced),
              excluded_sources=plan['ablation']['exclude_sources'],
              excluded_encoded_columns=sorted(set(frozen.encoded) - set(reduced.encoded)),
              direct_demographic_proxy_audit='PASS',
              proxy_audit_basis='registry source and encoded names, derivation groups, subdomains, roles and technical families',
              technical_replay='exact topology membership and sign-aligned first two PCs')
    if preflight_only:
        return None
    space, candidate = ablation.fit_ablation(reduced, plan['reference']['experiment_seed'])
    candidate_features, candidate_blocks = ablation.weighting_audit(reduced, space, 'ablation')
    patients = set(reduced.bundle.values.index)
    matching, match_rows = ablation.match_communities(ref.communities, candidate.communities, patients, plan['matching'])
    primary = matching[plan['matching']['primary_reference']]
    c0 = inputs.communities['C0']
    primary.update(n_candidate_covered=len(candidate.covered), n_candidate_uncovered=len(patients - candidate.covered),
                   n_reference_covered=len(ref.covered), coverage_change=len(candidate.covered) - len(ref.covered),
                   n_covered_in_both=len(candidate.covered & ref.covered),
                   n_reference_covered_now_uncovered=len(ref.covered - candidate.covered),
                   n_reference_uncovered_now_covered=len(candidate.covered - ref.covered),
                   n_original_c0_now_uncovered=len(c0 - candidate.covered))
    selected = candidate.communities[primary['local_candidate']] if primary['decision'] == 'RECOVERED' else None
    clinical = reduced.bundle.metadata.groupby('domain').groups
    support = audit.support_metrics(reduced.bundle.observed, reduced.bundle.applicability, clinical)
    qc['candidate_geometry'] = candidate.counts
    log.add('ablation', 'fitted Mapper', status='PASS', **candidate.counts)
    tables.update(feature_audit=pd.concat([original_features, candidate_features], ignore_index=True),
                  block_weights=pd.concat([original_blocks, candidate_blocks], ignore_index=True),
                  matching=match_rows, overlap=ablation.overlap_rows(positive, candidate, patients))
    return primary, matching[plan['matching']['secondary_reference']], selected, support['balanced_support', 'CLINICAL']


def pinned_screen(release_dir, plan):
    try:
        inputs = read_screen(release_dir)
        pin = plan['reference']
        labels = {row['community']: row for row in inputs.mapping}
        c0 = labels['C0']
        audit.require(inputs.release.manifest['seed'] == pin['release_seed']
                      and len(inputs.baseline) == pin['cohort_size']
                      and len(inputs.communities['C0']) == pin['c0_size']
                      and len(set().union(*inputs.communities.values())) == pin['covered']
                      and c0['mapper_community_id'] == int(c0['membership_community_id']) == plan['matching']['primary_reference'],
                      'PINNED_SCREEN_IDENTITY_MISMATCH')
        return inputs
    except INPUT_ERRORS as exc:
        status = reason(exc)
        if not re.fullmatch(r'[A-Z][A-Z0-9_]{2,100}', status):
            status = 'INVALID_FROZEN_SCREEN_CONTRACT'
        raise ValueError(status) from None


def snapshot(directory):
    """Capture every referenced byte before use, with no individual identifiers."""
    names = (audit.MANIFEST, COMPANION)
    hashes = {name: digest(safe_artifact(directory, name)) for name in names}
    manifest, companion = (json.loads((directory / name).read_text()) for name in names)
    for inventory in (manifest.get('sha256_by_artifact', {}), companion.get('baseline_artifacts', {}),
                      companion.get('sha256_by_artifact', {}),
                      companion.get('reconstruction_v2', {}).get('sha256_by_current_artifact', {})):
        for name, expected in inventory.items():
            if name not in hashes:
                hashes[name] = digest(safe_artifact(directory, name))
            audit.require(hashes[name] == expected, 'FROZEN_ARTIFACT_CHECKSUM_MISMATCH')
    return hashes


def report(folder, result, blocks, recruitment):
    primary = result['primary']
    additional = {
        'RECOVERED': 'The matched region is recoverable without direct demographic inputs in this refit. '
                     'Residual composition and stability still require validation.',
        'NOT_RECOVERED': 'The reference region is sensitive to excluding demography under the fixed pipeline. '
                         'The clinical-only map is a candidate representation for subsequent validation.',
        'NOT_ESTIMABLE': 'Technical or provenance limitations prevent an inference about demographic dependence.',
    }
    lines = ['# Graph02 demographic ablation and Graph03 recruitment audit', '',
             'Prespecified targeted sensitivity after reference discovery.', '',
             f"**C0 decision is {primary['decision']}**", '', additional[primary['decision']], '']
    if primary.get('maximum_jaccard') is not None:
        lines += [f"Maximum Jaccard was {primary['maximum_jaccard']:.3f} on the full 159-patient universe. "
                  f"The matched candidate contained {primary['n_candidate']} patients and shared "
                  f"{primary['n_intersection']} with reference C0. Coverage changed from {primary['n_reference_covered']} "
                  f"to {primary['n_candidate_covered']}, with {primary['n_original_c0_now_uncovered']} original C0 members "
                  'uncovered after refitting.', '']
    elif primary.get('reason'):
        lines += [f"The decision code is `{primary['reason']}`.", '']
    if blocks is not None:
        by_domain = blocks.loc[blocks.scope.eq('clinical_domain') & blocks.fit.eq('reference')].set_index('clinical_domain')
        if {'DEMOGRAPHY', 'SYSTEMIC_LABS'} <= set(by_domain.index):
            for label in ('DEMOGRAPHY', 'SYSTEMIC_LABS'):
                row = by_domain.loc[label]
                lines += [f"- {label} contributed {row.n_sources} constructs and {row.n_encoded} encoded columns. "
                          f"Its transformed variance was {row.weighted_variance:.3g}, and its squared loading shares "
                          f"were {row.pc1_squared_loading:.1%} for PC1 and {row.pc2_squared_loading:.1%} for PC2."]
            lines += ['', 'R0 divides robust-scaled, construct-weighted columns by their actual technical block’s '
                      'first singular value. This normalizes the leading singular value within each fitted block. '
                      'The total variance and individual PC contributions are reported separately.', '']
    lines += ['## Recruitment and calendar', '',
              f"- Verified enrollment protocol is {result['recruitment']['enrollment']['status']}.",
              f"- Verified enrollment year is {result['recruitment']['enrollment_year']['status']}.",
              '- Baseline calendar year uses the selected clinical episode date and is reported as a proxy.',
              '- Protocol and era associations describe cohort composition. Recruitment mechanisms remain unresolved.']
    for row in recruitment:
        if 'cramers_v' in row:
            label = row['table'].replace('_', ' ')
            lines += [f"- {label.capitalize()} Cramér’s V was {row['cramers_v']:.3f} among observed records."]
        if 'overlapping_years' in row:
            label = row['table'].removesuffix('_numeric').replace('_', ' ')
            lines += [f"- {label.capitalize()} shared {row['n_overlapping_years']} observed years between C0 and its complement."]
    lines += ['', '## Clinical interpretation', '',
              'The most prominent region in the reference map was strongly differentiated by age and demographic '
              'composition, with selected serological differences. The reference analyses did not establish differences '
              'in baseline disease activity or subsequent ESSDAI/ESSPRI trajectories.', '',
              'The IgG and total IgG assays remain separate. The three-way coverage partition compares their observed '
              'distributions and missingness without applying a hypergammaglobulinemia threshold.', '',
              'A single deterministic refit assesses direct feature dependence under the fixed pipeline. '
              'Indirect demographic information can remain in clinical data, selection and measurement patterns.', '',
              f'Clinical information support. {SUPPORT_DEFINITION}', '',
              'Artifacts are restricted to internal review. Institutional disclosure review is required for external use.', '']
    (folder / (PREFIX + 'summary.md')).write_text('\n'.join(lines))


def run(*, graph02_release=RELEASE, output=OUTPUT, effective_input=None, enrollment_contract=None, preflight_only=False):
    payload, plan = read_plan()
    release_dir, output = Path(graph02_release).resolve(), Path(output).resolve()
    if output.is_relative_to(release_dir) or release_dir.is_relative_to(output):
        raise ValueError('ABLATION_OUTPUT_OVERLAPS_FROZEN_RELEASE')
    owned = lambda _, name: name.startswith(PREFIX)
    with stage_outputs({'audit': output}, owned, failure=('audit', FAILURE),
                       completion=output / RESULTS, diagnostic=preflight_only,
                       failure_details={'primary_decision': 'NOT_ESTIMABLE', 'plan_sha256': PLAN_SHA256}) as staging:
        folder = staging['audit']
        if not release_dir.is_dir():
            raise ValueError('FROZEN_SCREEN_RELEASE_UNAVAILABLE')
        with output_lock(release_dir, shared=True), threadpool_limits(limits=plan['ablation']['thread_limit']):
            before = snapshot(release_dir)
            inputs = pinned_screen(release_dir, plan)
            identity = inputs.release.compatibility['source_inputs']['integrated']
            audit.require(identity['sha256'] == inputs.release.manifest['source_input_hash'],
                          'FROZEN_SCREEN_EFFECTIVE_HASH_CONTRACT_MISMATCH')
            effective = Path(effective_input or identity['path']).resolve()
            validation = load_pipeline()['validation']
            minimum = validation['minimum_group_patients']
            software = {**dependency_versions(), **{pkg: version(pkg) for pkg in ('matplotlib', 'statsmodels')}}
            qc = dict(plan_sha256=PLAN_SHA256, reference=plan['reference'], software=software,
                      code_commit=git_commit(), release_manifest_sha256=before[audit.MANIFEST],
                      companion_manifest_sha256=before[COMPANION], effective_sha256=identity['sha256'],
                      minimum_group_patients=minimum)
            log = audit.Results()
            primary = {'decision': 'NOT_ESTIMABLE'}
            secondary = candidate = support = None
            tables = {}
            # Phase A gates do not invalidate the independently verified original-C0 audit.
            try:
                result = run_refit(inputs, plan, qc, log, tables, preflight_only=preflight_only)
            except (audit.NotEstimable, audit.legacy.BlockNotEstimable, np.linalg.LinAlgError) as exc:
                primary['reason'] = reason(exc)
                qc['ablation_gate'] = 'NOT_ESTIMABLE'
                previous = output / RESULTS
                if not preflight_only and previous.is_file():
                    prior = json.loads(previous.read_text())
                    if prior['primary']['decision'] in ('RECOVERED', 'NOT_RECOVERED'):
                        raise ValueError('ABLATION_BLOCKED_PRIOR_VALID_RESULT_PRESERVED') from None
            else:
                qc['ablation_gate'] = 'PASS'
                if result is not None:
                    primary, secondary, candidate, support = result
            qc['log'] = log.rows
            qc['verified_artifacts'] = {name: before[name] for name in sorted(inputs.release.verified) if name in before}
            qc['effective_status'] = 'UNVERIFIED'
            try:
                baseline, master, source_status = read_effective(inputs, effective_input)
            except INPUT_ERRORS as exc:
                baseline, master, source_status = inputs.baseline, pd.DataFrame(), 'FROZEN_EFFECTIVE_UNVERIFIED'
                qc['effective_reason'] = reason(exc)
            qc['effective_status'] = source_status
            if source_status != 'AVAILABLE':
                baseline = baseline.drop(columns=list(ENDPOINT_RANGES), errors='ignore')
            if preflight_only:
                audit.require(snapshot(release_dir) == before, 'FROZEN_RELEASE_BYTES_CHANGED')
                write_json(folder / (PREFIX + 'preflight.json'), dict(qc, release_bytes_unchanged=True))
                return 'PREFLIGHT_ONLY' if qc['ablation_gate'] == 'PASS' else 'PREFLIGHT_BLOCKED'

            recruitment, recruitment_qc = audit_recruitment(inputs, plan['recruitment'], minimum,
                contract_path=Path(enrollment_contract).resolve() if enrollment_contract else None,
                effective_path=effective, effective_sha=identity['sha256'], release_id=plan['reference']['release_id'])
            if 'matching' not in tables:
                tables['matching'] = [dict(reference_id=plan['matching']['primary_reference'], **primary)]
            tables.update(
                clinical_profiles=clinical_profiles(inputs, baseline, support, candidate, plan['follow_through'],
                                                   minimum, validation['effect_ci_replicates'], plan['reference']['release_seed']),
                longitudinal=primary_longitudinal(master, baseline, inputs, candidate, primary['decision'], source_status, validation),
                recruitment=recruitment,
                figure_status=plot_directions(frozen_directions(inputs, baseline, validation), folder, plan['figure'], minimum),
            )
            for name, table in tables.items():
                save_table(folder / (PREFIX + name + '.csv'), table)
            audit.require(snapshot(release_dir) == before, 'FROZEN_RELEASE_BYTES_CHANGED')
            write_json(folder / (PREFIX + 'input_qc.json'), dict(qc, release_bytes_unchanged=True))
            write_json(folder / (PREFIX + 'recruitment_qc.json'), recruitment_qc)
            (folder / (PREFIX + 'plan.json')).write_bytes(payload)
            status = ('COMPLETE_WITH_LIMITATIONS'
                      if primary['decision'] == 'NOT_ESTIMABLE' or source_status != 'AVAILABLE'
                      or any(recruitment_qc[key]['status'] != 'AVAILABLE' for key in ('enrollment', 'enrollment_year'))
                      else 'COMPLETE')
            result = dict(execution_status=status, primary=primary, secondary_c2=secondary,
                          recruitment=recruitment_qc, plan_sha256=PLAN_SHA256, reference=plan['reference'],
                          privacy_class='INTERNAL_RESTRICTED', external_release_approved=False,
                          source_sha256=dict(release=before[audit.MANIFEST], companion=before[COMPANION],
                                             effective=identity['sha256']),
                          limitations=['One deterministic refit', 'Overlapping node-union memberships',
                                       'Pointwise uncertainty conditional on fixed membership',
                                       'No causal interpretation of recruitment associations'])
            report(folder, result, tables.get('block_weights'), recruitment)
            result['artifacts'] = {path.name: digest(path) for path in sorted(folder.iterdir()) if path.is_file()}
            write_json(folder / RESULTS, result)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph02-release', type=Path, default=RELEASE)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--effective-input', type=Path)
    parser.add_argument('--enrollment-contract', type=Path)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    try:
        status = run(graph02_release=args.graph02_release, output=args.output_dir, effective_input=args.effective_input,
                     enrollment_contract=args.enrollment_contract, preflight_only=args.preflight_only)
    except INPUT_ERRORS as exc:
        print(f'Graph02 demography ablation blocked: {reason(exc)}', file=sys.stderr)
        return 1
    print(f'Graph02 demography ablation {status}: {args.output_dir}')
    return int(status == 'PREFLIGHT_BLOCKED')


if __name__ == '__main__':
    sys.exit(main())
