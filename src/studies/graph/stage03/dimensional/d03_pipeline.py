"""Stage and audit Graph03A without opening longitudinal or outcome inputs."""
from contextlib import contextmanager
from datetime import datetime
import fcntl
from pathlib import Path
import sys
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import yaml

from ..._pipeline import digest, git_commit
from ...stage02.s02_reconstruction_data import child_seed, fingerprint
from .d03_decision import CANDIDATES, FAMILIES, gate3_status, parent_manifest, review_document
from .d03_geometry import ObservedGower, distances, thresholds
from .d03_missingness import FIT_ERRORS, association, heldout, inventory, reason
from .d03_null import null_stage
from .d03_reference import DEFAULTS, ROOT, entry, focused, reference, support
from .d03_reporting import report
from .d03_stability import stability_stage
from .d03_statistics import graph_variants, quantiles, tie_ranks

GRAPH = Path(__file__).resolve().parents[2]
CONFIG = GRAPH / 'configs' / 'dimensional_03a.yaml'
OUTPUT = ROOT / 'outputs' / 'graph03a_structural_geometry'
STAGES = ('preflight', 'missingness', 'null', 'stability', 'interpretation')
SCHEMA = 'graph03a.structural_geometry.v2'
FLAGS = dict(outcome_access=False, clinical_release=False, graph03_defining=False, graph03b_authorized=False)
SCHEMAS = {
    'missingness_audit': 'level name n_cells n_eligible n_observed n_unknown',
    'support_distribution': 'level name n p10 p50 p90',
    'mask_cooccurrence': 'left_domain right_domain n_source_pairs n_patients p10 p50 p90',
    'geometry_mask_association': 'representation comparison statistic value n_pairs n_nodes p_raw p_holm',
    'association_permutations': 'representation comparison scheme permutation n_pairs rho',
    'mask_prediction_cv': 'fold model rank n_train n_test sse sst r2',
    'artificial_masking_results': 'mechanism target_rate actual_rate replicate fold representation n_eligible',
    'gower_pair_support_summary': 'representation threshold n_pairs_possible n_pairs_valid',
    'gower_construct_support': 'source domain mass n_pairs saturated',
    'graph_support_summary': 'representation k n_nodes n_full_k n_partial n_isolated n_edges ties',
    'null_attempts': 'null b representation seed clinical_qc rank',
    'parallel_analysis': 'representation null sensitivity pc observed p_raw p_adj selected_prefix',
    'null_eigenspectra': 'null b pc rank eigenvalue explained_fraction',
    'graph_null_statistics': 'null representation k metric observed effect p_raw p_adj n_valid',
    'graph_null_draws': 'null b representation k metric value n_nodes_eligible',
    'subspace_stability': 'experiment method draw subset representation comparator q n_common similarity',
    'subspace_angles': 'experiment method draw subset representation comparator q angle_index angle_deg',
    'imputation_sensitivity': 'experiment method draw draw_comparator subset k comparator n_eligible',
    'neighborhood_stability': 'experiment representation method draw subset k candidate_policy n_eligible',
    'dimension_evidence': 'representation pc q_null p_adj interpretation_status',
    'feature_contribution': 'representation level name pc contribution n_observed',
    'fit_manifest': 'experiment representation method draw subset seed n_train',
}


def load_config(path):
    cfg = yaml.safe_load(path.read_bytes())
    template = yaml.safe_load(CONFIG.read_bytes())
    # Parameters are a frozen proposal. Revision requires a new protocol and implementation review.
    if cfg != template or cfg['schema_version'] != SCHEMA:
        raise ValueError('GRAPH03A_CONFIG_CONTRACT_MISMATCH')
    return cfg


def version_identity(config, path, inputs):
    dependencies = {**support.dependency_versions(), 'python': sys.version.split()[0]}
    modules = [GRAPH / '03_graph_dimensional_characterization.py', GRAPH / 'run_graph03a.slurm',
               *Path(__file__).parent.glob('*.py')]
    code = {str(p.relative_to(ROOT)): digest(p) for p in sorted(modules)}
    return dict(schema_version=SCHEMA, git_commit=git_commit(), config_sha256=digest(path),
                code_sha256=code, graph02_code_identity=entry.code_fingerprint(), input_reference=inputs,
                dependencies=dependencies, settings=config)


def validate_output(root, inputs, parent):
    root = root.resolve()
    protected = [*map(Path, inputs), ROOT / '.git', ROOT / 'src', ROOT / 'data', ROOT / 'tests', ROOT / 'docs']
    historical = ROOT / 'outputs'
    if root.is_relative_to(historical) and not root.is_relative_to(OUTPUT.resolve()):
        raise ValueError('OUTPUT_OVERLAPS_HISTORICAL_TREE')
    if any(root.is_relative_to(source.resolve()) or source.resolve().is_relative_to(root) for source in protected):
        raise ValueError('OUTPUT_OVERLAPS_PROTECTED_PATH')
    if parent and root.is_relative_to(parent.resolve()):
        raise ValueError('OUTPUT_OVERLAPS_PARENT')
    return root


@contextmanager
def locked(directory):
    if directory.is_symlink():
        raise ValueError('UNSAFE_OUTPUT_DIRECTORY')
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    if directory.stat().st_mode & 0o077:
        raise ValueError('OUTPUT_DIRECTORY_MUST_BE_PRIVATE')
    path = directory / '.lock'
    if path.is_symlink():
        raise ValueError('UNSAFE_OUTPUT_LOCK')
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def atomic_text(path, content):
    if path.is_symlink():
        raise ValueError('UNSAFE_OUTPUT_ARTIFACT')
    with tempfile.NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as tmp:
        tmp.write(content)
        tmp.flush()
        target = Path(tmp.name)
    try:
        target.replace(path)
    finally:
        target.unlink(missing_ok=True)


def checkpoints(directory, identity, phase):
    folder = directory / 'internal_checkpoints'
    if folder.is_symlink():
        raise ValueError('UNSAFE_CHECKPOINT_DIRECTORY')
    folder.mkdir(exist_ok=True, mode=0o700)

    def run(name, compute):
        path = folder / f'{phase}_{name}.json'
        if path.is_symlink():
            raise ValueError('UNSAFE_CHECKPOINT')
        return focused.cached(path, fingerprint(identity, phase, name), compute)

    return run


def protocol_metadata(path, sha, bundle):
    if path is None:
        return None
    if digest(path) != sha:
        raise ValueError('PROTOCOL_INPUT_CHECKSUM_MISMATCH')
    frame = pd.read_csv(path, usecols=['patient_id', 'protocol'], dtype='string').set_index('patient_id')
    ids = bundle.values.index
    if frame.index.has_duplicates or set(frame.index) != set(ids) or frame.protocol.isna().any():
        raise ValueError('PROTOCOL_METADATA_COHORT_MISMATCH')
    return frame.protocol.reindex(ids)


def gate1_tables(model, mfa, ds, observed, protocol, ties, cfg, profile, cache):
    audit, support_rows, cooccurrence = inventory(model)
    labels = model.panel.bundle.values.index
    alt_ties = tie_ranks(labels, labels, child_seed(cfg['seed'], 'alternate_tie'))
    gower_rows = []
    tri = np.triu_indices(len(labels), 1)
    for name, relative, total, domains in thresholds(cfg):
        valid = np.isfinite(ds[f'R3_OBS/{name}'][tri])
        gower_rows.append(dict(representation='R3_OBS', threshold=name, n_pairs_possible=len(valid),
            n_pairs_valid=int(valid.sum()), n_zero_shared=int((observed.shared[tri] == 0).sum()),
            n_zero_joint=int((observed.joint[tri] == 0).sum()),
            n_below_relative=int((observed.relative[tri] < relative).sum()),
            n_below_total=int((observed.total[tri] < total).sum()),
            n_below_domains=int((observed.domains[tri] < domains).sum()),
            **{'relative_' + k: v for k, v in quantiles(observed.relative[tri]).items()},
            **{'total_' + k: v for k, v in quantiles(observed.total[tri]).items()},
            **{'domains_' + k: v for k, v in quantiles(observed.domains[tri]).items()}))
    ds_obs = ds['R3_OBS/primary']
    triangle_violations, n_valid_triangles = 0, 0
    for a in range(len(ds_obs)):
        for b in range(a + 1, len(ds_obs)):
            x = ds_obs[a, b]
            y, z = ds_obs[a, b + 1:], ds_obs[b, b + 1:]
            valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            n_valid_triangles += int(valid.sum())
            triangle_violations += int((valid & (2 * np.maximum(x, np.maximum(y, z)) > x + y + z + 1e-12)).sum())
    gower_rows[0].update(n_valid_triangles=n_valid_triangles, n_triangle_violations=triangle_violations)
    associations, permutations = cache('association', lambda: association(model, mfa, ds, cfg, profile, protocol, ties))
    cv, masking = cache('heldout', lambda: heldout(model, cfg, profile, protocol))
    return dict(missingness_audit=audit, support_distribution=support_rows, mask_cooccurrence=cooccurrence,
                geometry_mask_association=associations,
                association_permutations=permutations, mask_prediction_cv=cv, artificial_masking_results=masking,
                gower_pair_support_summary=gower_rows, gower_construct_support=observed.mass,
                graph_support_summary=[dict(representation=rep, k=k, **row)
                                       for rep, k, row in graph_variants(ds, labels, ties, cfg, alt_ties)])


def contributions(model, mfa, distances_by_rep, ids, ties, config, allowed, q):
    bundle = model.panel.bundle
    rows = []
    if 'R2_MFA' in allowed:
        audit = model.scaler.audit.set_index('encoded').loc[model.panel.encoded]
        vectors = mfa.pca.components_[:q].copy()
        anchors = np.argmax(np.abs(vectors), axis=1)
        signs = np.sign(vectors[np.arange(q), anchors])
        vectors *= signs[:, None]
        eigenvalues = mfa.pca.explained_variance_
        for j, vector in enumerate(vectors):
            # A small adjacent eigenvalue gap makes a signed axis hard to identify.
            neighbors = [n for n in (j - 1, j + 1) if 0 <= n < len(eigenvalues)]
            identified = all(abs(eigenvalues[j] - eigenvalues[n]) > config['interpretation']['adjacent_eigenvalue_relative_gap'] * eigenvalues[j] for n in neighbors)
            for k, (feature, entry_row) in enumerate(audit.iterrows()):
                values = bundle.values[entry_row.source].to_numpy(float)
                ok = np.isfinite(values)
                r = spearmanr(values[ok], mfa.scores[ok, j] * signs[j]).statistic if (
                    identified and ok.sum() >= 3 and np.ptp(values[ok])) else None
                rows.append(dict(representation='R2_MFA', level='FEATURE', name=feature, pc=j + 1,
                                 contribution=vector[k] ** 2, loading=vector[k] if identified else None,
                                 eigenvalue=eigenvalues[j], explained_fraction=mfa.pca.explained_variance_ratio_[j],
                                 n_observed=int(ok.sum()), observed_score_rho=r,
                                 status='AXIS_DESCRIPTIVE' if identified else 'BLOCK_ONLY_CLOSE_EIGENVALUES'))
        mass = pd.Series(np.sum(vectors ** 2, axis=0), index=audit.index)
        for domain, names in audit.groupby('qc_domain'):
            rows.append(dict(representation='R2_MFA', level='DOMAIN', name=domain, q=q,
                             contribution=mass.loc[names.index].sum() / q,
                             n_observed=int(bundle.observed[names.source.tolist()].any(axis=1).sum()),
                             status='ROTATION_INVARIANT_SUBSPACE_SHARE'))
    if 'R3_OBS' in allowed:
        from .d03_statistics import candidates, neighbors

        distance = distances_by_rep['R3_OBS/primary']
        graph = neighbors(distance, candidates(distance, ids, ids), ties, config['gower']['k_primary'])
        degree = graph.edges.sum(axis=0)
        observed_fraction = bundle.observed.mean(axis=1).to_numpy()
        levels = np.unique(np.quantile(degree, [0, .25, .50, .75, 1]))
        for index, (lo, hi) in enumerate(zip(levels, levels[1:])):
            pool = (degree >= lo) & ((degree <= hi) if hi == levels[-1] else (degree < hi))
            rows.append(dict(representation='R3_OBS', level='GRAPH_AGGREGATE', name=f'IN_DEGREE_BIN_{index + 1}',
                             n_observed=int(pool.sum()), degree_low=lo, degree_high=hi,
                             **{'support_' + key: value for key, value in quantiles(observed_fraction[pool]).items()},
                             status='AGGREGATE_PROFILE'))
    return rows


def evidence(tables, decision):
    candidates = []
    for row in tables.get('parallel_analysis', []):
        if row['null'] == 'N0' and row['sensitivity'] == 'PRIMARY':
            candidates.append(dict(representation='R2_MFA', pc=row['pc'], q_null=row['q_null'], p_adj=row.get('p_adj'),
                                   selected_prefix=row['selected_prefix'], status=row['status']))
    for row in tables.get('graph_null_statistics', []):
        if row['null'] == 'N0' and row['representation'] == 'R3_OBS/primary':
            candidates.append(dict(representation='R3_OBS', k=row['k'], metric=row['metric'],
                                   p_adj=row.get('p_adj'), status=row['status']))
    for row in candidates:
        rep = row['representation']
        robustness = decision.get('gate3', {}).get(rep, {})
        row.update(interpretation_status=robustness.get('status', 'NOT_RUN_GATE_BLOCKED'),
                   n_stability_sets=len(robustness.get('experiments', [])),
                   mask_comparison='geometry_mask_association.csv')
    return candidates


def write_outputs(directory, identity, tables, decision, ref, phase, verify_inputs):
    tables = {**tables, 'dimension_evidence': evidence(tables, decision)}
    for table, columns in SCHEMAS.items():
        rows = tables.get(table) or [dict(status='NOT_RUN_GATE_BLOCKED', reason=decision['status'])]
        rows = [dict(status='COMPLETE', **row) if 'status' not in row else row for row in rows]
        schema = list(dict.fromkeys([*columns.split(), 'status', 'reason', *[k for row in rows for k in row]]))
        atomic_text(directory / f'{table}.csv', pd.DataFrame(focused.clean(rows), columns=schema).to_csv(index=False))
    focused.atomic(directory / 'reference_manifest.json', ref)
    focused.atomic(directory / 'graph03a_decision.json', decision)
    if phase != 'preflight' and decision['status'] in ('AWAITING_OBSERVATION_REVIEW', 'AWAITING_ROBUSTNESS_REVIEW'):
        gate = 'gate1' if decision['status'] == 'AWAITING_OBSERVATION_REVIEW' else 'gate3'
        focused.atomic(directory / f'{gate}_review_template.json',
                       dict(schema_version='graph03a.review.v1', gate=gate, parent_manifest_sha256=None,
                            config_sha256=identity['config_sha256'], evidence_sha256=None, author=None,
                            review_id=None, date=None, justification=None, scope=[], decision=None, decisions={}))
    cfg = identity['settings']
    atomic_text(directory / 'graph03a_report.html', report(focused.clean(tables), decision, cfg['disclosure']['report_minimum_cell']))
    artifacts = {p.name: digest(p) for p in sorted(directory.iterdir()) if p.is_file()
                 and p.name not in ('run_manifest.json', '.lock')}
    if not verify_inputs():
        raise ValueError('INPUT_CHANGED_DURING_RUN')
    focused.atomic(directory / 'run_manifest.json', dict(**identity, **FLAGS, phase=phase,
        visibility='INTERNAL_RESTRICTED', written_date=datetime.now(ZoneInfo('America/New_York')).date().isoformat(),
        artifact_sha256=artifacts, evidence_sha256=fingerprint(artifacts), status=decision['status'],
        execution_status=decision['execution_status']))
    focused.verified_manifest(directory)


def run(args, reference_loader=reference):
    cfg = load_config(args.config)
    paths = {key: getattr(args, key) for key in DEFAULTS}
    root = validate_output(args.output_dir, [*paths.values(), args.config, *filter(None, [
        args.protocol_metadata, args.review, args.review_key])], args.parent_run_dir)
    snapshot = {}
    ref = dict(historical_replay='NOT_RUN', **FLAGS)
    blocked = None
    try:
        model, raw, mfa, ref = reference_loader(paths)
        bundle = model.panel.bundle
        protocol = protocol_metadata(args.protocol_metadata, args.protocol_sha256, bundle)
        observed = ObservedGower.fit(bundle, model.scaler, model.settings).distance(bundle)
        ds = distances(model, mfa, raw, observed, cfg)
        if args.protocol_metadata:
            snapshot[args.protocol_metadata] = args.protocol_sha256
        for label, sha in ref.get('sha256', {}).items():
            if label in DEFAULTS:
                path = paths[label]
                snapshot[path / 'run_manifest.json' if path.is_dir() else path] = sha
            elif '/' in label:
                folder, name = label.split('/', 1)
                snapshot[paths['original_dir' if folder == 'phase_a' else folder] / name] = sha
            else:
                snapshot[paths['release_dir'] / label] = sha
    except (*FIT_ERRORS, FileNotFoundError, TypeError) as exc:
        blocked = reason(exc)
        ref.update(historical_replay='PREFLIGHT_BLOCKED', reason=blocked)
    identity = version_identity(cfg, args.config, ref)
    if args.protocol_metadata:
        identity['protocol_sha256'] = args.protocol_sha256
    scientific_identity = fingerprint(identity)
    parent = parent_sha = review = None
    parent_decision = {}
    if args.resume_from and not blocked:
        parent, parent_sha = parent_manifest(args.parent_run_dir, args.profile, scientific_identity)
        if STAGES.index(parent['phase']) != STAGES.index(args.resume_from) - 1:
            raise ValueError('INVALID_PARENT_PHASE')
        snapshot[args.parent_run_dir / 'run_manifest.json'] = parent_sha
        snapshot.update({args.parent_run_dir / name: sha for name, sha in parent['artifact_sha256'].items()})
        parent_decision = focused.read_json(args.parent_run_dir / 'graph03a_decision.json')
        if args.review is not None:
            gate = 'gate1' if args.resume_from == 'null' else 'gate3'
            review, checked = review_document(args.review, args.review_key, args.review_key_sha256, gate, parent_sha, parent)
            snapshot.update(checked)
            identity['review_sha256'] = sorted(checked.values())
        if args.resume_from == 'stability' and (
            not parent_decision.get('gate2') or not (args.technical_only or any(
                family['status'] in CANDIDATES for family in parent_decision['gate2'].values()))
        ):
            raise ValueError('GATE2_PARENT_CANDIDATE_REQUIRED')
    identity.update(profile=args.profile, scientific_identity=scientific_identity,
                    parent_manifest_sha256=parent_sha, technical_only=args.technical_only or args.profile == 'smoke',
                    start=args.resume_from or 'preflight', stop_after=args.stop_after, preflight_only=args.preflight_only)
    run_id = fingerprint(identity)[:24]
    identity['run_id'] = run_id
    directory = root / args.profile / run_id
    if directory.resolve() != directory:
        raise ValueError('UNSAFE_OUTPUT_PATH')
    snapshot[args.config] = identity['config_sha256']

    def verify_inputs():
        return all(path.is_file() and digest(path) == sha for path, sha in snapshot.items())

    with locked(directory):
        if (directory / 'run_manifest.json').is_file():
            saved = focused.verified_manifest(directory)
            if saved['run_id'] != run_id or not verify_inputs():
                raise ValueError('OUTPUT_IDENTITY_OR_INPUT_MISMATCH')
            for path in (directory / 'internal_checkpoints').glob('*.json'):
                envelope = focused.read_json(path)
                phase, name = path.stem.split('_', 1)
                if (envelope['identity'] != fingerprint(run_id, phase, name)
                        or envelope['checksum'] != fingerprint(envelope['payload'])):
                    raise ValueError('CHECKPOINT_INTEGRITY_FAILURE')
            print(saved['status'], directory, flush=True)
            return int(saved['execution_status'] == 'PREFLIGHT_BLOCKED')
        tables = {}
        decision = dict(**FLAGS, execution_status='COMPLETE', status='INCONCLUSIVE',
                        gate1='NOT_RUN_GATE_BLOCKED', gate2={}, gate3={}, limitations=[])
        phase = 'preflight'
        if blocked is not None:
            decision.update(status='PREFLIGHT_BLOCKED', execution_status='PREFLIGHT_BLOCKED', reason=blocked)
        elif args.preflight_only:
            decision['status'] = 'SMOKE_ONLY' if args.profile == 'smoke' else 'AWAITING_OBSERVATION_REVIEW'
        else:
            decision, tables, phase = run_phases(args, model, mfa, observed, ds, protocol, cfg, directory,
                                                run_id, decision, parent_decision, review)
        write_outputs(directory, identity, tables, decision, ref, phase, verify_inputs)
    print(decision['status'], directory, flush=True)
    return int(blocked is not None)


def run_phases(args, model, mfa, observed, ds, protocol, cfg, directory, run_id, decision, parent_decision, review):
    ids = model.panel.bundle.values.index
    tie = tie_ranks(ids, ids, cfg['seed'])
    start = args.resume_from or 'missingness'
    stop = args.stop_after or ('interpretation' if start == 'interpretation' else 'stability')
    technical = args.profile == 'smoke' or args.technical_only
    tables = {}
    scope = list(FAMILIES)
    if args.parent_run_dir is not None:
        # Copy only aggregate tables, never a checkpoint/model or patient-level artifact.
        for name in SCHEMAS:
            previous = pd.read_csv(args.parent_run_dir / f'{name}.csv', float_precision='round_trip')
            previous = previous.loc[previous.status.ne('NOT_RUN_GATE_BLOCKED')]
            tables[name] = previous.astype(object).where(previous.notna(), None).to_dict('records')
        for key in ('gate1', 'gate1_basis', 'gate2', 'gate3', 'limitations', 'scope'):
            if key in parent_decision:
                decision[key] = parent_decision[key]
        scope = decision.get('scope', scope)
    if protocol is None:
        decision['limitations'] = list(dict.fromkeys([*decision['limitations'], 'NOT_ESTIMABLE_DESIGN_METADATA']))
    phase = start
    if start == 'missingness':
        print('GRAPH03A MISSINGNESS', flush=True)
        tables.update(gate1_tables(model, mfa, ds, observed, protocol, tie, cfg, args.profile,
                                   checkpoints(directory, run_id, 'missingness')))
        decision.update(gate1='TECHNICAL_ONLY' if technical else 'AWAITING_OBSERVATION_REVIEW',
                        status='SMOKE_ONLY' if args.profile == 'smoke' else 'AWAITING_OBSERVATION_REVIEW')
        if stop == 'missingness':
            return decision, tables, phase
    if start in ('missingness', 'null') and not technical:
        if review is not None:
            scope = review['scope']
            decision.update(gate1=review['decision'], gate1_basis='OPTIONAL_SIGNED_REVIEW', scope=scope)
            if review['decision'] != 'CONTINUE_EXPLORATORY':
                decision.update(status='COMPLETE_WITH_LIMITATIONS', limitations=[*decision['limitations'], review['decision']])
                return decision, tables, phase
        else:
            decision.update(gate1='CONTINUE_EXPLORATORY', gate1_basis='UNSIGNED_EXPLORATORY_EXECUTION', scope=scope)
            decision['limitations'] = list(dict.fromkeys([*decision['limitations'], 'OBSERVATION_REVIEW_NOT_CERTIFIED']))
    if start in ('missingness', 'null'):
        phase = 'null'
        print('GRAPH03A STRUCTURAL_NULL', flush=True)
        results, gate2 = null_stage(model, mfa, ds, protocol, tie, cfg, args.profile,
                                    checkpoints(directory, run_id, 'null'))
        tables.update(results)
        decision['gate2'] = {rep: r if rep in scope and not technical else dict(
            **{k: v for k, v in r.items() if k != 'status'},
            status='SMOKE_ONLY' if args.profile == 'smoke' else 'TECHNICAL_ONLY' if technical else 'NOT_RUN_GATE_BLOCKED')
            for rep, r in gate2.items()}
        possible = any(decision['gate2'][rep]['status'] in CANDIDATES for rep in scope)
        status = 'NO_STRUCTURAL_CANDIDATE' if all(decision['gate2'][rep]['status'] == 'NULL_COMPATIBLE' for rep in scope) else 'INCONCLUSIVE'
        if possible:
            status = 'STRUCTURAL_CANDIDATES_EXPLORATORY'
        decision['status'] = 'SMOKE_ONLY' if args.profile == 'smoke' else status
        if stop == 'null' or not (possible or technical):
            return decision, tables, phase
    if start != 'interpretation':
        phase = 'stability'
        print('GRAPH03A STABILITY', flush=True)
        gate2 = decision['gate2']
        dimensional = gate2['R2_MFA']
        q = (dimensional.get('q_null') or 0) if dimensional['status'] in CANDIDATES else 0
        fit_tables = stability_stage(model, mfa, ds, tie, cfg, args.profile, q,
                                     checkpoints(directory, run_id, 'stability'))
        tables.update(fit_tables)
        comparisons = [*fit_tables['subspace_stability'], *fit_tables['neighborhood_stability']]
        decision['gate3'] = gate3_status(gate2, fit_tables['fit_manifest'], cfg['stability']['min_success_fraction'],
                                         scope, comparisons, cfg['gower']['k_primary'])
        decision['status'] = ('SMOKE_ONLY' if args.profile == 'smoke' else
                              'AWAITING_ROBUSTNESS_REVIEW' if any(
                                  r['status'] == 'AWAITING_ROBUSTNESS_REVIEW' for r in decision['gate3'].values())
                              else 'COMPLETE_WITH_LIMITATIONS')
        if not technical:
            # Export numerical candidate summaries, not an adjudication of robustness.
            allowed = [rep for rep in scope if decision['gate3'].get(rep, {}).get('status') == 'AWAITING_ROBUSTNESS_REVIEW'
                       and gate2[rep]['status'] != 'CLINICAL_QC_REVIEW']
            if allowed:
                rows = contributions(model, mfa, ds, ids, tie, cfg, allowed, q)
                tables['feature_contribution'] = [dict(row, interpretation_status='EXPLORATORY_UNADJUDICATED') for row in rows]
                decision['limitations'] = list(dict.fromkeys([*decision['limitations'], 'ROBUSTNESS_NOT_ADJUDICATED']))
    else:
        if technical or decision['gate1'] != 'CONTINUE_EXPLORATORY':
            raise ValueError('INTERPRETATION_GATE1_BLOCKED')
        if review is None:
            # No signature is necessary to inspect exploratory numerical results.
            allowed = [rep for rep in scope if decision['gate3'].get(rep, {}).get('status') == 'AWAITING_ROBUSTNESS_REVIEW'
                       and decision['gate2'][rep]['status'] != 'CLINICAL_QC_REVIEW']
            q = decision['gate2']['R2_MFA'].get('q_null') or 0
            rows = contributions(model, mfa, ds, ids, tie, cfg, allowed, q)
            tables['feature_contribution'] = [dict(row, interpretation_status='EXPLORATORY_UNADJUDICATED') for row in rows]
            decision['limitations'] = list(dict.fromkeys([*decision['limitations'], 'ROBUSTNESS_NOT_ADJUDICATED']))
            decision['status'] = 'AWAITING_ROBUSTNESS_REVIEW' if allowed else 'COMPLETE_WITH_LIMITATIONS'
            return decision, tables, phase
        allowed = []
        for rep, status in review['decisions'].items():
            previous = decision['gate3'].get(rep, {})
            if rep not in scope or previous.get('status') != 'AWAITING_ROBUSTNESS_REVIEW':
                raise ValueError('INTERPRETATION_GATE3_BLOCKED')
            if status.startswith('STABLE_'):
                if (decision['gate2'][rep]['status'] == 'CLINICAL_QC_REVIEW'
                        and rep not in review.get('clinical_qc_reviewed', [])):
                    raise ValueError('CLINICAL_QC_NOT_REVIEWED')
                allowed.append(rep)
            previous['status'] = status
        q = decision['gate2']['R2_MFA'].get('q_null') or 0
        tables['feature_contribution'] = contributions(model, mfa, ds, ids, tie, cfg, allowed, q)
        decision['status'] = 'STRUCTURAL_CANDIDATES_EXPLORATORY' if allowed else 'COMPLETE_WITH_LIMITATIONS'
    return decision, tables, phase
