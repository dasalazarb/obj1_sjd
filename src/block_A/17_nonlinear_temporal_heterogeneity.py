#!/usr/bin/env python3
"""Step 17: one read-only upstream consumer for nonlinear temporal heterogeneity."""
from __future__ import annotations
import argparse
from itertools import combinations
from dataclasses import replace
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import scipy
import statsmodels
import common
from src.block_A._internal._15_secondary_trajectories_by_essdai_pattern.secondary_trajectory_analysis import ContractError, fixed_groups
from src.block_A._internal._17_nonlinear_temporal_heterogeneity.temporal_spline_config import VERSION, STEM, ANALYSIS_ROLE, load_config
from src.block_A._internal._17_nonlinear_temporal_heterogeneity.temporal_spline_contract import (
    code_paths, fingerprints, git_identity, load_inputs, measurements, metadata, sample_fingerprint, verify_unchanged,
)
from src.block_A._internal._17_nonlinear_temporal_heterogeneity.temporal_spline_feasibility import evaluate
from src.block_A._internal._17_nonlinear_temporal_heterogeneity.temporal_spline_models import fit_family
from src.block_A._internal._17_nonlinear_temporal_heterogeneity.temporal_spline_contrasts import characterize
from src.block_A._internal._17_nonlinear_temporal_heterogeneity.temporal_spline_inference import adjust_fdr
from src.block_A._internal._17_nonlinear_temporal_heterogeneity.temporal_spline_sensitivity import scenarios, consistency, bootstrap_patients
from src.block_A._internal._17_nonlinear_temporal_heterogeneity.temporal_spline_outputs import (
    TABLES, annotate, artifact_manifest, directories, install_bundle, preflight, write_manifest, write_table,
)
from src.block_A._internal._17_nonlinear_temporal_heterogeneity.temporal_spline_results import TEST_MODELS, classify, qc_summary, validate_bundle

MAPPING = dict(curves='03_group_curves', changes='03_within_group_change', derivatives='04_temporal_derivatives',
    pairs='04_pairwise_temporal_differences', bands='04_simultaneous_bands', intervals='05_separation_intervals',
    characteristics='05_temporal_characteristics', registry='06_non_estimable_registry')
# Frozen default used for the Step 17 institutional run; override for a different data freeze.
# Never derive this cutoff from wall-clock time (the same command must be reproducible).
DEFAULT_DATA_CUTOFF = '2026-05-31'


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--integrated', type=common.resolve_effective_longitudinal_input,
                        default=str(common.EFFECTIVE_LONGITUDINAL_PARQUET))
    p.add_argument('--baseline', type=Path, default=common.INTEGRATED_BASELINE_PARQUET)
    p.add_argument('--patterns', type=Path, default=common.DISEASE_ACTIVITY_PROGRESSION_DIR/'13_essdai_patient_observed_patterns_v2.parquet')
    p.add_argument('--patterns-manifest', type=Path, default=common.BLOCKA_QC_DIR/'13_disease_activity_progression/13_essdai_observed_pattern_manifest_v2.json')
    p.add_argument('--context', type=Path)
    p.add_argument('--source-registry', type=Path)
    p.add_argument('--input-origin', choices=('canonical', 'synthetic_validation'), default='canonical')
    p.add_argument('--threshold', choices=('3', '5', 'both'), default='both')
    p.add_argument('--time-axis', choices=('clinical_baseline', 'essdai_index'), default='clinical_baseline')
    p.add_argument('--analysis', choices=('feasibility', 'models', 'temporal', 'all'), default='all')
    p.add_argument('--sensitivity', choices=('none', 'standard', 'full'), default='standard')
    p.add_argument('--variables', nargs='+')
    p.add_argument('--config', type=Path)
    p.add_argument('--data-cutoff', default=DEFAULT_DATA_CUTOFF,
                   help=f'Frozen YYYY-MM-DD (default: {DEFAULT_DATA_CUTOFF}); override if the approved freeze differs')
    p.add_argument('--max-primary-years', type=float)
    p.add_argument('--seed', type=int)
    p.add_argument('--simulations', type=int)
    p.add_argument('--bootstrap-replicates', type=int)
    p.add_argument('--output-root', type=Path, default=common.PROJECT_ROOT)
    p.add_argument('--dry-run', action='store_true', help='Contracts, support and design matrices; zero model fits or writes')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--backup-root', type=Path)
    p.add_argument('--figures', choices=('none', 'priority', 'all'), default='priority')
    p.add_argument('--dpi', type=int, default=250)
    p.add_argument('--progress', action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args(argv)
    try:
        date.fromisoformat(args.data_cutoff)
    except ValueError:
        p.error('--data-cutoff requires YYYY-MM-DD')
    if args.dpi < 200:
        p.error('--dpi must be >=200')
    if args.overwrite and not args.backup_root and not args.dry_run:
        p.error('--overwrite requires --backup-root')
    return args


def combine(parts):
    nonempty = [p for p in parts if len(p)]
    return pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame(columns=['variable', 'status', 'reason'])


def analyze(evaluation, spec, cfg, meta, do_models, do_temporal):
    collected = {k: [] for k in TABLES}
    basis_name = evaluation.get('basis_specification', 'four_knots')
    k = 2 if basis_name == 'four_knots' else 1
    meta = dict(meta, basis_specification=basis_name, n_knots=k+2, nonlinear_df=k,
                analysis_role=ANALYSIS_ROLE, support_policy=cfg.c_support_policy, version=cfg.version)
    small_group = evaluation['counts'].n_patients.between(1, 4).any()
    if small_group:
        # A total plus the other three groups would reconstruct a suppressed cell.
        meta = dict(meta, n_patients=np.nan)
    def add(name, rows):
        d = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        if len(d):
            if small_group and name in ('00_variable_eligibility', '01_fit_attempts'):
                d = d.copy()
                d['n_patients'] = np.nan
            collected[name].append(annotate(d, meta))
    gate, basis = evaluation['gate'], evaluation['basis']
    add('00_variable_eligibility', [dict(**{k: v for k, v in gate.items() if k != 'support_policy'}, observation_semantics=spec.observation_semantics,
        basis=json.dumps(basis.as_dict(), sort_keys=True) if basis else '')])
    add('00_local_temporal_support', evaluation['support'])
    add('00_group_support', evaluation['counts'])
    add('00_design_diagnostics', evaluation['designs'])
    data = evaluation['data']
    if len(data) and spec.type in ('numeric', 'binary'):
        # Only numeric outcomes admit means and quantiles; categorical outcomes
        # remain in the eligibility inventory without fabricated numeric summaries.
        # One patient contributes once to a window's descriptive aggregate.
        observed = data.assign(annual_window=np.floor(data.time).astype(int))
        patient_windows = observed.groupby(['observed_pattern', 'annual_window', 'patient_id']).agg(
            value=('value', 'mean'), time=('time', 'mean')).reset_index()
        aggregates = []
        for (group, window), part in patient_windows.groupby(['observed_pattern', 'annual_window']):
            enough = len(part) >= cfg.minimum_prediction_patients
            aggregates.append(dict(observed_pattern=group, annual_window=window,
                time=float(part.time.mean()), n_patients=len(part),
                mean=part.value.mean() if enough else np.nan,
                median=part.value.median() if enough else np.nan,
                q25=part.value.quantile(.25) if enough else np.nan,
                q75=part.value.quantile(.75) if enough else np.nan,
                status='DESCRIPTIVE' if enough else 'SUPPRESSED_SMALL_CELL'))
        add('00_aggregated_observations', aggregates)
    fits, attempts, tests = fit_family(evaluation, spec, cfg) if do_models else ({}, [], [])
    add('01_fit_attempts', attempts)
    for model, fit in fits.items():
        for j, coefficient in enumerate(fit.beta):
            add('01_model_coefficients', [dict(model=model, term_index=j, estimate=float(coefficient),
                SE=float(np.sqrt(fit.covariance[j, j])), model_family=fit.family,
                effect_scale='log_odds_basis' if spec.type == 'binary' else spec.unit+'_basis', status='ESTIMATED')])
    if 'A' in fits:
        from src.block_A._internal._16_compare_secondary_trajectories.secondary_comparison_models import PATTERNS, design_row
        from src.block_A._internal._17_nonlinear_temporal_heterogeneity.temporal_spline_contrasts import effect
        for a, b in combinations(PATTERNS, 2):
            vector = (design_row(b, 1)-design_row(b, 0))-(design_row(a, 1)-design_row(a, 0))
            add('01_linear_pairwise_slopes', [dict(contrast=b+' - '+a, model='A', status='ESTIMATED',
                effect_scale='log_odds/year' if spec.type == 'binary' else spec.unit+'/year',
                interpretation='Linear model A slope; complementary horizon diagnostic, no post-selection test',
                **effect(float(vector@fits['A'].beta), vector, fits['A'].covariance))])
    for model in 'ABC':
        fit = fits.get(model)
        final_family = attempts[-1]['model_family'] if attempts else None
        failures = [a['reason'] for a in attempts if a['model'] == model and a['status'] != 'ESTIMATED'
                    and a['model_family'] == final_family]
        reason = gate['reason_'+model] or ('; '.join(failures) or 'required_lower_model_failed' if do_models else 'models_not_requested')
        fit_status = ('ESTIMATED' if fit else 'NOT_ESTIMABLE' if not gate['eligible_'+model]
                      else 'FIT_FAILED' if do_models else 'NOT_REQUESTED')
        add('01_model_comparison', [dict(model=model, status=fit_status, fit_status=fit_status,
            eligibility_status=gate['eligibility_status_'+model],
            reason='' if fit else reason, model_family=fit.family if fit else '',
            n_fixed_parameters=len(fit.beta) if fit else np.nan,
            logLik=fit.loglik if fit else np.nan, AIC=fit.aic if fit else np.nan, BIC=fit.bic if fit else np.nan,
            n_observations=gate['n_observations'], basis=json.dumps(basis.as_dict()) if basis else '',
            information_criterion_policy='ML only; GEE AIC/BIC are undefined',
            random_structure='patient_random_intercept' if fit and fit.family.startswith('MixedLM') else 'patient_cluster_robust_independence')])
        if not fit:
            add('06_non_estimable_registry', [dict(component=model, status=fit_status, reason=reason)])
    if do_models:
        by_test = {r['test']: r for r in tests}
        for test, model in TEST_MODELS.items():
            add('02_global_temporal_tests', [by_test.get(test, dict(test=test, model=model, status='NOT_ESTIMABLE',
                reason=gate['reason_'+model] or 'required_fit_failed', p=np.nan))])
    if do_temporal:
        temporal = characterize(evaluation, fits, spec, cfg)
        for key, name in MAPPING.items():
            add(name, temporal[key])
        if spec.variable_id in cfg.priority_variables and meta['scenario'] == 'main':
            add('06_patient_bootstrap_validation', bootstrap_patients(evaluation, fits, spec, cfg))
    return {name: combine(parts) for name, parts in collected.items()}, fits


def reconcile_step16(evaluation, fits, spec, cfg, axis):
    """Explicitly refit the Step 16 FUNCTION on the Step 17 sample, not prior products."""
    from src.block_A._internal._16_compare_secondary_trajectories.secondary_comparison_models import longitudinal, design
    if not evaluation['gate']['eligible_A']:
        return pd.DataFrame([dict(status='NOT_COMPARABLE', reason='A is not eligible on shared rows')])
    gate = dict(evaluation['gate'], status='ELIGIBLE', reason='')
    result = longitudinal(evaluation['data'], spec, gate, cfg, axis, 'step17_shared_sample_validation')
    d = result['global']
    if d.empty or not d.iloc[0].status == 'ESTIMATED':
        return pd.DataFrame([dict(status='NOT_COMPARABLE', reason='Step16 reference fit failed QC on shared sample')])
    if 'A' not in fits:
        return pd.DataFrame([dict(status='NOT_COMPARABLE', reason='Step17 A failed QC')])
    # Step 16's columns and fixed estimand are exactly the same by construction.
    old = result['coefficients'].estimate.to_numpy(float)
    difference = float(np.max(np.abs(old-fits['A'].beta)))
    old_family, new_family = d.iloc[0].model_family, fits['A'].family
    same_family = (old_family.startswith('MixedLM') == new_family.startswith('MixedLM'))
    expected_design = design(evaluation['data'])
    np.testing.assert_allclose(expected_design, evaluation['matrices']['A'], rtol=0, atol=0)
    if same_family and difference > 1e-5:
        raise ContractError('Step16/17 A mismatch on identical sample and family')
    return pd.DataFrame([dict(status='RECONCILED' if same_family else 'DIFFERENT_VALIDATED_FAMILY',
        reason='' if same_family else 'Step17 coherent ABC family fallback differs from Step16 A-only choice',
        same_sample=True, same_clock=True, same_scale=True, same_design=True,
        step16_family=old_family, step17_family=new_family, maximum_absolute_coefficient_difference=difference,
        estimand_difference='Previously published Step16 full horizon is not directly comparable with Step17 common-support capped horizon')])


def run(args):
    start = time.monotonic()
    code_hashes = fingerprints(code_paths(ROOT))
    config_snapshot = fingerprints({'config': args.config}) if args.config else {}
    cfg = load_config(args.config, **{k: getattr(args, k) for k in
        ('max_primary_years', 'seed', 'simulations', 'bootstrap_replicates')})
    x, baseline, patterns, specs, catalog, inputs, upstream = load_inputs(args)
    verify_unchanged(config_snapshot)
    identity = git_identity(ROOT)
    if args.variables and not set(args.variables).issubset({s.variable_id for s in specs.values()}):
        raise ContractError('unknown registered --variables identifier')
    selected = [s for s in specs.values() if not args.variables or s.variable_id in args.variables]
    if not selected:
        raise ContractError('no registered variables selected')
    thresholds = (3, 5) if args.threshold == 'both' else (int(args.threshold),)
    root = args.output_root.resolve()
    if args.input_origin == 'synthetic_validation':
        root /= 'synthetic_validation'
    bundles, report, destinations = {}, dict(dry_run=args.dry_run, input_origin=args.input_origin,
        status='PRELIMINARY / NOT_CLINICALLY_REVIEWED', thresholds={}), {}
    for threshold in thresholds:
        groups = fixed_groups(patterns, threshold)
        immutable = groups.copy(deep=True)
        for i, original_spec in enumerate(selected, 1):
            if args.progress:
                print(f'Step17 ±{threshold} {i}/{len(selected)} {original_spec.variable_id}: support/models/temporal', flush=True)
            frame, observation_status, qc, unit = measurements(x, groups, original_spec, args.data_cutoff, args.time_axis, cfg)
            spec = replace(original_spec, unit=unit)
            for scenario, subset, axis, fit_cap, inference_cap in scenarios(frame, args.time_axis, cfg, args.sensitivity):
                frozen_sample = None
                frozen_support = None
                for basis_name in cfg.basis_specifications:
                    ev = evaluate(subset, groups, spec, cfg, axis, fit_cap, inference_cap, basis_name)
                    sample_hash = sample_fingerprint(ev['data'])
                    if frozen_sample is not None:
                        if sample_hash != frozen_sample:
                            raise ContractError('basis specifications changed estimation sample')
                        pd.testing.assert_frame_equal(ev['support'], frozen_support)
                    frozen_sample, frozen_support = sample_hash, ev['support'].copy(deep=True)
                    meta = dict(metadata(spec, threshold, axis, cfg), scenario=scenario,
                        analysis_role=ANALYSIS_ROLE, c_support_policy=cfg.c_support_policy,
                        scenario_role='primary' if threshold == 3 and scenario == 'main' and axis == 'clinical_baseline' else 'sensitivity',
                        sample_fingerprint=sample_hash, n_patients=ev['gate']['n_patients'],
                        fit_horizon_cap=fit_cap, inference_horizon_cap=inference_cap,
                        observation_status=observation_status, basis_specification=basis_name,
                        n_knots=4 if basis_name == 'four_knots' else 3,
                        nonlinear_df=2 if basis_name == 'four_knots' else 1, support_policy=cfg.c_support_policy)
                    if ev['counts'].n_patients.between(1, 4).any():
                        meta['n_patients'] = np.nan
                    result, fits = analyze(ev, spec, cfg, meta,
                        do_models=not args.dry_run and args.analysis != 'feasibility',
                        do_temporal=not args.dry_run and args.analysis in ('temporal', 'all'))
                    if not args.dry_run and args.analysis in ('all', 'models') and scenario == 'main':
                        result['07_step16_reconciliation'] = annotate(reconcile_step16(ev, fits, spec, cfg, axis), meta)
                    key = (threshold, axis, scenario, basis_name)
                    destination = directories(root, axis, threshold, scenario, args.analysis, basis_name)
                    for area, path in destination.items():
                        destinations[f'{area}/{basis_name}/delta{threshold}/{axis}/{scenario}'] = path
                    target = bundles.setdefault(key, {name: [] for name in TABLES})
                    for name, table in result.items():
                        if len(table):
                            target[name].append(table)
                    if scenario == 'main':
                        details = report['thresholds'].setdefault(str(threshold), dict(
                            group_counts=groups.observed_pattern.value_counts().to_dict(), bases={}))
                        details['bases'].setdefault(basis_name, dict(feasibility=[]))['feasibility'].append(dict(
                            variable=spec.variable_id, domain=spec.domain, outcome_id=meta['outcome_id'], **ev['gate']))
            pd.testing.assert_frame_equal(groups, immutable)
    tables_by_key = {key: {name: combine(parts) for name, parts in collected.items()} for key, collected in bundles.items()}
    for tables in tables_by_key.values():
        tests = adjust_fdr(tables['02_global_temporal_tests'])
        tables['02_global_temporal_tests'] = tests
        tables['05_heterogeneity_classification'] = classify(tables['00_variable_eligibility'],
            tables['01_model_comparison'], tests, cfg.c_support_policy)
    for (threshold, axis, scenario, basis_name), tables in tables_by_key.items():
        if scenario == 'main':
            report['thresholds'][str(threshold)]['bases'][basis_name]['models'] = qc_summary(tables)
    consistency_table = consistency(tables_by_key)
    for (threshold, axis, scenario, basis_name), tables in tables_by_key.items():
        if len(consistency_table):
            tables['06_sensitivity_and_threshold_consistency'] = consistency_table.loc[
                consistency_table.threshold_abs.eq(threshold) & consistency_table.time_axis.eq(axis) & consistency_table.scenario.eq(scenario) &
                consistency_table.basis_specification.eq(basis_name)].copy()
        # Fill metadata on derived cross-scenario rows and typed empty tables too.
        inventory = tables['00_variable_eligibility'].set_index('outcome_id')
        columns = ['version', 'basis_specification', 'n_knots', 'nonlinear_df', 'analysis_role',
                   'support_policy', 'sample_fingerprint', 'unit', 'threshold_abs', 'time_axis', 'scenario']
        for name, table in tables.items():
            for col in columns:
                if col not in table:
                    table[col] = table.outcome_id.map(inventory[col]) if len(table) else pd.Series(dtype=inventory[col].dtype)
        validate_bundle(tables, temporal_requested=not args.dry_run and args.analysis in ('temporal', 'all'))
    verify_unchanged(inputs)
    verify_unchanged(code_hashes)
    for details in report['thresholds'].values():
        details['group_counts'] = {k: v if v == 0 or v >= 5 else None for k, v in details['group_counts'].items()}
        for detail in details['bases'].values():
            detail['feasibility'] = disclosure_table(pd.DataFrame(detail['feasibility'])).to_dict('records')
    if args.dry_run:
        report.update(analysis_seconds=time.monotonic()-start, code=identity,
                      c_support_policy=cfg.c_support_policy, analysis_role=ANALYSIS_ROLE)
        return report
    preflight(root, destinations, inputs, args.overwrite, args.backup_root)
    scratch = root/'work'
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='step17-', dir=scratch) as temporary:
        os.chmod(temporary, 0o700)
        stage, staging = Path(temporary), {}
        for key, tables in tables_by_key.items():
            threshold, axis, scenario, basis_name = key
            paths = {}
            for area in ('tables', 'figures', 'qc'):
                name = f'{area}/{basis_name}/delta{threshold}/{axis}/{scenario}'
                paths[area] = stage/name
                paths[area].mkdir(parents=True, exist_ok=True, mode=0o700)
                staging[name] = paths[area]
            for name, table in tables.items():
                write_table(disclosure_table(table), paths['tables']/(name+'.csv'), patterns.patient_id)
            rendered = []
            if args.figures != 'none':
                from src.block_A._internal._17_nonlinear_temporal_heterogeneity.temporal_spline_figures import render
                rendered = render({name: disclosure_table(table) for name, table in tables.items()},
                    paths['figures'], cfg, args.figures, args.dpi, args.input_origin)
            write_manifest(paths['qc']/'run_manifest.json', dict(
                version=VERSION, basis_specification=basis_name,
                n_knots=4 if basis_name == 'four_knots' else 3,
                nonlinear_df=2 if basis_name == 'four_knots' else 1,
                basis_execution_mode='both_for_all_applicable_outcomes',
                support_policy=cfg.c_support_policy, qc_status='PASS', scientific_status='PRELIMINARY',
                c_support_policy=cfg.c_support_policy, analysis_role=ANALYSIS_ROLE,
                model_counts=qc_summary(tables),
                supported_temporal_coverage=tables['00_variable_eligibility'][[
                    'outcome_id', 'sample_fingerprint', 'n_supported_grid_times', 'supported_grid_span_years',
                    'n_supported_regions', 'n_supported_annual_windows']].to_dict('records'),
                clinical_review_status='NOT_CLINICALLY_REVIEWED',
                input_origin=args.input_origin, upstream_status=upstream.get('qc_status'),
                threshold_abs=threshold, time_axis=axis, scenario=scenario, analysis=args.analysis,
                data_cutoff=args.data_cutoff, parameters=cfg.as_dict(), code=identity,
                invocation=vars(args), selected_variables=[s.variable_id for s in selected],
                fdr_policy='BH per test/threshold/axis/scenario/basis; domain q secondary; no joint cross-basis discovery claim',
                fdr_selection_scope='explicit_variable_subset' if args.variables else 'all_registered_variables',
                preliminary_dirty_code=identity['worktree_dirty'], inputs=inputs, code_hashes=code_hashes,
                created_at=datetime.now(timezone.utc).isoformat(), figures=rendered,
                observation_process='NOT_ESTIMABLE: no verified visit-opportunity denominator; no intensity weighting',
                privacy='Access-controlled aggregates; small nonzero count cells <5 suppressed. Institutional disclosure review required before release.',
                timing='No onset inference; characteristic timing not estimated without validated stability and timing intervals',
                simultaneous_inference='Asymptotic coefficient sup-t; joint six pairs x supported times x three estimands. Patient bootstrap optional for priority main.',
                real_data_validation='Not asserted by software QC; inspect input_origin and institutional smoke validation',
                software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, statsmodels=statsmodels.__version__),
                artifacts=artifact_manifest(paths['tables'])+[
                    dict(path='figures/'+a['path'], sha256=a['sha256']) for a in artifact_manifest(paths['figures'])]))
        verify_unchanged(inputs)
        verify_unchanged(code_hashes)
        install_bundle(staging, destinations, args.backup_root)
    report.update(analysis_seconds=time.monotonic()-start, published_bundles=len(tables_by_key), qc_status='PASS',
                  c_support_policy=cfg.c_support_policy, analysis_role=ANALYSIS_ROLE,
                  data_cutoff=args.data_cutoff,
                  output_directories={area: str(root/'outputs'/area/'block_A'/STEM/VERSION)
                                      for area in ('tables', 'figures', 'qc')})
    return report


def disclosure_table(table):
    """Conservative suppression is additional to institutional access controls."""
    d = table.copy()
    small_row = pd.Series(False, index=d.index)
    for col in d:
        if (col.startswith(('n_', 'N_')) and pd.api.types.is_numeric_dtype(d[col])
                and col not in ('n_fixed_parameters', 'n_columns', 'n_knots', 'n_supported_regions', 'n_supported_annual_windows', 'n_supported_grid_times')):
            mask = d[col].between(1, 4)
            small_row |= mask
            d.loc[mask, col] = np.nan
    for col in d:
        if col.startswith(('percent_', 'percentage_', 'proportion_')):
            d.loc[small_row, col] = np.nan
    for col in ('n_per_group', 'n_three_dates_per_group'):
        if col in d:
            if col == 'n_per_group':
                small_group = d[col].map(lambda value: any(v is None or 0 < v < 5 for v in json.loads(value).values()) if isinstance(value, str) else False)
                for total in ('n_patients', 'n_patients_analysis'):
                    if total in d:
                        d.loc[small_group, total] = np.nan
            d[col] = d[col].map(lambda value: json.dumps({k: v if v is not None and (v == 0 or v >= 5) else None for k, v in json.loads(value).items()}) if isinstance(value, str) else value)
    return d


def main(argv=None):
    try:
        result = run(parse_args(argv))
    except (ContractError, FileExistsError, FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(result, indent=2, default=str))


if __name__ == '__main__':
    main()
