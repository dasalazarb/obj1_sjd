"""Focused pre-Full reconstruction checks; no Mapper or reference selection."""
from copy import copy
from itertools import product
import subprocess

from .s02_reconstruction_data import child_seed, fingerprint, NotEstimable
from .s02_reconstruction_evaluation import artificial_mask, _score_panel


def reconstruction_attempt(study, bundle, rep, panel, method, seed, context, targets):
    """Score only eligible missing targets; leave failures in the denominator."""
    selected = study.selected(bundle, study.panels[rep])
    result = None
    reason = ''
    status = 'PASS'
    try:
        result = study.fit(bundle, method, 0, seed, rep, selected)
    except NotEstimable as exc:
        status, reason = 'NOT_ESTIMABLE', str(exc)
    except (ValueError, RuntimeError, ArithmeticError, subprocess.SubprocessError) as exc:
        status, reason = 'FAILED', type(exc).__name__
        if str(exc).startswith('NATIVE_FACTORIAL_RUNNER_FAILED'):
            reason = str(exc)
    total = int(targets.to_numpy().sum())
    imputed = int((targets & result.imputed_mask).to_numpy().sum()) if result is not None else 0
    if result is not None and imputed != total:
        status, reason = ('PARTIAL' if imputed else 'NOT_ESTIMABLE'), 'INCOMPLETE_TARGETS'
    identity = dict(representation=rep, panel=panel, method=method, draw=0,
                    seed=seed, feature_set_id=study.feature_id(bundle), **context)
    study.record(kind='factorial_diagnostic', status=status, reason=reason, **identity,
                 n_evaluable=total, n_imputed=imputed,
                 n_processed=len(bundle.values), n_features=len(bundle.values.columns))
    if result is not None:
        study.tables['diagnostics'].extend({**identity, **row} for row in result.diagnostics)
    for feature, meta in bundle.metadata.iterrows():
        n_target = int(targets[feature].sum())
        n_filled = int((targets[feature] & result.imputed_mask[feature]).sum()) if result is not None else 0
        n_abb = int((targets[feature] & result.provenance[feature].eq('MARGINAL_ABB')).sum()) if result is not None else 0
        study.tables['diagnostics'].append(dict(**identity, event='factorial_target_coverage',
            feature=feature, domain=meta.domain, type=meta.kind, n_evaluable=n_target,
            n_imputed=n_filled, n_primary=n_filled-n_abb, n_abb=n_abb,
            n_unresolved=n_target-n_filled, status=status, reason=reason))
    return result


def transductive_panel(study, rep, panel, *, scenarios=None, variant=None):
    """Use a fixed cohort-local panel and common artificial masks for I0 and I5."""
    bundle = study.bundle_for(study.completed, rep, panel)
    feature_id = study.feature_id(bundle)
    settings = study.settings
    print(f'Graph02 diagnostics I5 {rep}/{panel}: {len(bundle.values)} patients, '
          f'{len(bundle.values.columns)} features', flush=True)
    variant_context = {} if variant is None else {'diagnostic_variant':variant}
    targets = bundle.eligible(settings['allow_unknown']) & ~bundle.observed
    reconstruction_attempt(study, bundle, rep, panel, 'I5',
        child_seed(study.seed, 'factorial_unmasked', rep, feature_id),
        dict(design='COHORT_COMPLETION', scenario='UNMASKED', **variant_context), targets)
    if scenarios is None:
        scenarios = [('MCAR', x) for x in settings['mcar_rates']]
        scenarios += [(scenario, x) for scenario in ('MAR','BLOCK','MNAR') for x in settings['other_rates']]
    for scenario, fraction in scenarios:
        if scenario=='MAR' and not bundle.metadata.kind.eq('continuous').any():
            study.record(kind='factorial_diagnostic', design='TRANSDUCTIVE', representation=rep,
                panel=panel, method='I5', scenario=scenario, fraction=fraction,
                status='NOT_ESTIMABLE', reason='NO_OBSERVABLE_MAR_COVARIATE', **variant_context)
            continue
        for repeat in range(settings['mask_repeats']):
            mask_seed = child_seed(study.seed, 'transductive_hidden', feature_id, scenario, fraction, repeat)
            hidden = artificial_mask(bundle, scenario, fraction, mask_seed) & bundle.eligible(settings['allow_unknown'])
            context = dict(design='TRANSDUCTIVE', scenario=scenario, fraction=fraction, repeat=repeat,
                           mask_seed=mask_seed, mask_sha256=fingerprint(hidden.to_numpy().tolist()), **variant_context)
            if not hidden.to_numpy().any():
                for method in ('I0','I5'):
                    study.record(kind='factorial_diagnostic', status='NOT_ESTIMABLE',
                        reason='NO_EVALUABLE_HIDDEN_TARGETS', representation=rep, panel=panel,
                        method=method, **context, n_evaluable=0, n_imputed=0)
                continue
            visible = bundle.hide(hidden)
            reference = None
            for method in ('I0','I5'):
                seed = child_seed(study.seed, 'transductive_fit', rep, feature_id, scenario, fraction, repeat, method)
                # Only the masked matrix reaches the estimator and its rank tuning.
                result = reconstruction_attempt(study, visible, rep, panel, method, seed, context, hidden)
                predicted = result.values if result is not None else visible.values
                if method=='I0':
                    reference = predicted
                identity = dict(**context, representation=rep, panel=panel, method=method,
                                feature_set_id=feature_id, draw=0, seed=seed)
                for score in _score_panel(bundle, visible, hidden, predicted, identity, reference):
                    if not score['n_evaluable']:
                        continue
                    feature = score['feature']
                    n_abb = int(result.provenance.loc[hidden[feature], feature].eq('MARGINAL_ABB').sum()) if result is not None else 0
                    study.tables['benchmark'].append(dict(**score, strategy='FINAL', n_abb=n_abb,
                        n_primary=score['n_imputed']-n_abb))


def run_diagnostics(study):
    """Validate the corrections without repeating the completed budget sweep."""
    budget = study.settings.get('nmf_iterations', 300)
    for policy in ('ROW_ABSTAIN','EXCLUDE_INCOMPATIBLE'):
        print(f'Graph02 diagnostics NMF: {budget} iterations, projection={policy}', flush=True)
        settings = {**study.settings, 'nmf_iterations':budget, 'nmf_projection_policy':policy,
                    'nmf_diagnostic_audit':True}
        study.benchmark(settings=settings, methods=('I0','I2'),
                        context=dict(design='INDUCTIVE_EXPLORATORY', diagnostic_budget=budget,
                                     diagnostic_variant=policy))
    for rep in ('R0','R1','R4'):
        policies = ('NOMINAL_ONLY','NOMINAL_BINARY') if rep=='R4' else (None,)
        for policy in policies:
            worker = copy(study)
            if policy is not None:
                worker.settings = {**study.settings, 'famd_categorical_policy':policy}
            variant = policy or 'PCA_SUPPORT_RECHECK'
            # Revisit the original problematic PCA mask, while testing both
            # FAMD policies on every prescribed mask. Smoke keeps its own grid.
            scenarios = None if rep=='R4' or study.protocol.synthetic else [('MNAR', .20)]
            native = study.completed[rep]
            common = study.completed['COMMON']
            for panel in ('NATIVE','COMMON'):
                if (panel=='COMMON' and study.feature_id(native)==study.feature_id(common)
                    and native.values.equals(common.values) and native.metadata.equals(common.metadata)
                    and native.applicability.equals(common.applicability)
                    and native.opportunity.equals(common.opportunity)
                    and native.reasons.equals(common.reasons)
                    and study.selected(native,study.panels[rep])==study.selected(common,study.panels[rep])):
                    study.record(kind='factorial_diagnostic', design='PANEL_EQUIVALENCE',
                        representation=rep, panel=panel, method='I5', diagnostic_variant=variant,
                        status='SKIPPED_BY_GATE', reason='IDENTICAL_PANEL_TO_NATIVE')
                    continue
                transductive_panel(worker, rep, panel, scenarios=scenarios, variant=variant)
