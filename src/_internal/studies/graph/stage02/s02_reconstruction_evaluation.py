"""Shared held-out masks, typed scoring, and hierarchy-aware co-membership."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, wasserstein_distance
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import KFold

from .s02_reconstruction import COMMON_METHODS, REGRESSION_KINDS, STOCHASTIC_METHODS, TypedImputer, scales
from .s02_reconstruction_data import child_seed


def artificial_mask(bundle, mechanism, fraction, seed, groups=None):
    rng = np.random.default_rng(seed)
    raw = bundle.values
    valid = bundle.observed & bundle.eligible()
    hidden = pd.DataFrame(False, index=raw.index, columns=raw.columns)
    if mechanism=='BLOCK':
        groups = bundle.metadata.groupby('family').groups if groups is None else groups
        for names in groups.values():
            rows = np.flatnonzero(valid.loc[:, names].any(axis=1))
            picked = rng.choice(rows, size=int(np.round(fraction*len(rows))), replace=False)
            hidden.loc[raw.index[picked], names] = True
        return hidden & valid
    if mechanism not in {'MCAR','MAR','MNAR'}:
        raise ValueError('UNKNOWN_ARTIFICIAL_MASK')
    # Reserve one observed covariate for MAR so its realized values remain visible.
    candidates = bundle.metadata.index[bundle.metadata.kind.eq('continuous')]
    driver = max(candidates, key=lambda c: valid[c].sum()) if mechanism=='MAR' and len(candidates)>0 else None
    visible_rank = raw[driver].rank(pct=True).fillna(.5) if driver else None
    for name in raw:
        if name==driver:
            continue
        rows = np.flatnonzero(valid[name])
        count = int(np.round(fraction*len(rows)))
        if not count:
            continue
        probability = None
        if mechanism=='MNAR':
            ranks = raw[name].rank(pct=True).iloc[rows].to_numpy()
            probability = .15+ranks**2
        elif driver:
            probability = .15+visible_rank.iloc[rows].to_numpy()**2
        if probability is not None:
            probability /= probability.sum()
        chosen = rng.choice(rows, size=count, replace=False, p=probability)
        hidden.loc[raw.index[chosen], name] = True
    return hidden


def score_target(raw, prediction, train, kind, levels):
    valid = prediction.notna()
    actual, estimated = raw[valid], prediction[valid]
    support = len(actual)
    row = dict(n_evaluable=len(raw), n_imputed=support, n_unresolved=len(raw)-support,
               coverage=support/len(raw) if len(raw) else np.nan)
    if not support:
        return row
    if kind in REGRESSION_KINDS:
        diff = (estimated-actual).to_numpy(float)
        scale = scales(train.dropna())
        row.update(mae=np.mean(abs(diff)), rmse=np.sqrt(np.mean(diff**2)), train_scale=scale,
                   normalized_mae=np.mean(abs(diff))/scale if scale>0 else np.nan,
                   normalized_rmse=np.sqrt(np.mean(diff**2))/scale if scale>0 else np.nan,
                   wasserstein=wasserstein_distance(actual,estimated),
                   median_difference=estimated.median()-actual.median(),
                   q10_difference=estimated.quantile(.1)-actual.quantile(.1),
                   q90_difference=estimated.quantile(.9)-actual.quantile(.9),
                   sd_difference=estimated.std()-actual.std())
    else:
        row['accuracy'] = float((actual==estimated).mean())
        table = pd.crosstab(actual, estimated).reindex(index=levels, columns=levels, fill_value=0)
        row['confusion'] = json.dumps(table.to_numpy().tolist())
        row['confusion_levels'] = json.dumps(levels, default=str)
        if kind=='nominal':
            row['macro_f1'] = f1_score(actual.astype(str), estimated.astype(str), average='macro', zero_division=0)
        elif kind=='binary':
            negative, positive = levels
            row['sensitivity'] = (estimated[actual==positive]==positive).mean()
            row['specificity'] = (estimated[actual==negative]==negative).mean()
            row['balanced_accuracy'] = np.mean([row['sensitivity'],row['specificity']])
        else:
            order = {level: i for i,level in enumerate(levels)}
            a, b = actual.map(order), estimated.map(order)
            row['ordinal_mae'] = np.abs(a-b).mean()
            if pd.concat([a,b]).nunique()>1:
                row['weighted_kappa'] = cohen_kappa_score(a, b, labels=list(order.values()), weights='quadratic')
    return row


def benchmark(bundle, settings, seed, *, fold_panels=None, workers=1, methods=None):
    methods = tuple((*COMMON_METHODS, 'SVD_BENCHMARK') if methods is None else methods)
    if not methods or methods[0]!='I0' or len(set(methods))!=len(methods) or not set(methods)<=set((*COMMON_METHODS,'SVD_BENCHMARK')):
        raise ValueError('INVALID_BENCHMARK_METHOD_SELECTION')
    folds = min(settings['outer_folds'], len(bundle.values))
    if folds<2:
        return [], [], [], [], []
    metrics, diagnostics, attempts, masks, dependence = [], [], [], [], []
    scenarios = [('MCAR', x) for x in settings['mcar_rates']]
    scenarios += [(mechanism, x) for mechanism in ('MAR','BLOCK','MNAR') for x in settings['other_rates']]
    if not bundle.metadata.kind.eq('continuous').any():
        scenarios = [(mechanism, x) for mechanism, x in scenarios if mechanism!='MAR']
        attempts.append(dict(kind='benchmark', scenario='MAR', status='NOT_ESTIMABLE',
                             reason='NO_OBSERVABLE_MAR_COVARIATE'))
    from .s02_parallel import ordered_map

    # Prepare the training-only panel and artificial masks once per fold.
    # I0 is inexpensive and deterministic; each method task computes its
    # paired I0 prediction but only the I0 task publishes reference rows.
    prepared = []
    for fold,(a,b) in enumerate(KFold(folds,shuffle=True,random_state=seed).split(bundle.values)):
        ids_train,ids_test = bundle.values.index[a],bundle.values.index[b]
        train,test = (fold_panels(ids_train,ids_test) if fold_panels
                      else (bundle.slice(ids_train),bundle.slice(ids_test)))
        fold_masks = {}
        if train.values.shape[1]:
            for scenario,fraction in scenarios:
                if scenario=='MAR' and not test.metadata.kind.eq('continuous').any():
                    continue
                for repeat in range(settings['mask_repeats']):
                    mask_seed = child_seed(seed,'hidden',fold,scenario,fraction,repeat)
                    hidden = artificial_mask(test,scenario,fraction,mask_seed)
                    fold_masks[scenario,fraction,repeat] = (hidden,test.hide(hidden))
        prepared.append((fold,train,test,fold_masks))

    def evaluate_fold(item):
        (fold,train,test,fold_masks),task_methods = item
        metrics, diagnostics, attempts, masks, dependence = [], [], [], [], []
        emit_reference = task_methods[0]=='I0'
        fit_methods = task_methods if emit_reference else ('I0',*task_methods)
        if not train.values.shape[1]:
            attempts.append(dict(kind='benchmark_fit',fold=fold,status='NOT_ESTIMABLE',
                                 reason='NO_SUPPORTED_FEATURES_IN_TRAINING_FOLD'))
            return metrics, diagnostics, attempts, masks, dependence
        # The former fold loop retained every fitted chain/forest for all
        # draws. Evaluate all masks with one fitted model, then release it.
        # Only small held-out prediction frames survive for pooled scores.
        references = {}
        if emit_reference:
            for scenario,fraction in scenarios:
                for repeat in range(settings['mask_repeats']):
                    mask_seed = child_seed(seed,'hidden',fold,scenario,fraction,repeat)
                    key = (scenario,fraction,repeat)
                    if key not in fold_masks:
                        attempts.append(dict(kind='benchmark',fold=fold,scenario=scenario,
                            fraction=fraction,repeat=repeat,status='NOT_ESTIMABLE',
                            reason='NO_OBSERVABLE_MAR_COVARIATE_IN_FOLD'))
                        continue
                    hidden,_ = fold_masks[key]
                    context = dict(fold=fold,scenario=scenario,fraction=fraction,
                                   repeat=repeat,mask_seed=mask_seed)
                    for i,j in zip(*np.where(hidden)):
                        masks.append({**context,'patient_id':test.values.index[i],
                                      'feature':test.values.columns[j]})
        for method in fit_methods:
            predictions = {key:[] for key in fold_masks}
            for draw in range(settings['draws'] if method in STOCHASTIC_METHODS else 1):
                fitted_seed = child_seed(seed,'benchmark_fit',fold,method,draw)
                try:
                    fitted = TypedImputer(method,settings,fitted_seed).fit(train)
                except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                    if method!='I0' or emit_reference:
                        attempts.append(dict(kind='benchmark_fit',method=method,fold=fold,
                            draw=draw,status='FAILED',reason=type(exc).__name__,seed=fitted_seed))
                    continue
                for key,(hidden,visible) in fold_masks.items():
                    scenario,fraction,repeat = key
                    mask_seed = child_seed(seed,'hidden',fold,scenario,fraction,repeat)
                    context = dict(fold=fold,scenario=scenario,fraction=fraction,
                                   repeat=repeat,mask_seed=mask_seed)
                    identity = {**context,'method':method,'draw':draw,'seed':fitted.seed}
                    try:
                        result = fitted.transform(visible,draw=mask_seed)
                    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                        if method!='I0' or emit_reference:
                            attempts.append(dict(kind='benchmark',**identity,status='FAILED',
                                                 reason=type(exc).__name__))
                        continue
                    if method=='I0':
                        references[key] = result.values
                        if not emit_reference:
                            continue
                    reference = references.get(key)
                    if method in STOCHASTIC_METHODS:
                        predictions[key].append(result.values)
                    n_targets = int(hidden.to_numpy().sum())
                    n_imputed = int((hidden & result.imputed_mask).to_numpy().sum())
                    attempts.append(dict(kind='benchmark',**identity,
                        status='PASS' if n_targets and n_imputed==n_targets else 'PARTIAL' if n_imputed else 'NOT_ESTIMABLE',
                        reason='' if n_targets and n_imputed==n_targets else
                               'INCOMPLETE_HIDDEN_TARGETS' if n_targets else 'NO_EVALUABLE_HIDDEN_TARGETS',
                        n_evaluable=n_targets,n_imputed=n_imputed))
                    for prediction in _score_panel(test,train,hidden,result.values,identity,reference):
                        feature = prediction['feature']
                        target = hidden[feature]
                        codes = result.provenance.loc[target,feature]
                        abb = codes.eq('MARGINAL_ABB')
                        prediction['strategy'] = 'FINAL'
                        prediction['n_abb'] = int(abb.sum())
                        prediction['n_primary'] = prediction['n_imputed']-prediction['n_abb']
                        metrics.append(prediction)
                        for strategy,use in [('ABB',abb),('PRIMARY',~abb & result.imputed_mask.loc[target,feature])]:
                            if use.any():
                                score = score_target(test.values.loc[use.index[use],feature],
                                    result.values.loc[use.index[use],feature],train.values[feature].dropna(),
                                    test.metadata.at[feature,'kind'],test.metadata.at[feature,'levels'])
                                metrics.append({**identity,**score,'feature':feature,
                                    'domain':prediction['domain'],'family':prediction['family'],
                                    'type':prediction['type'],'strategy':strategy,
                                    'n_abb':int(use.sum()) if strategy=='ABB' else 0,
                                    'n_primary':int(use.sum()) if strategy=='PRIMARY' else 0})
                    if draw==0 and scenario=='MCAR' and repeat==0 and fraction==min(settings['mcar_rates'],key=lambda x:abs(x-.20)):
                        dependence.extend(association_deltas(test,hidden,result.values,identity))
                    diagnostics.extend({**identity,**row} for row in result.diagnostics
                        if row['event'] in ('transform','projection','clinical_bound') or
                           not (repeat or scenario!=scenarios[0][0] or fraction!=scenarios[0][1]))
                del fitted
            if method in STOCHASTIC_METHODS:
                for key,values in predictions.items():
                    if len(values)<=1:
                        continue
                    scenario,fraction,repeat = key
                    hidden,_ = fold_masks[key]
                    context = dict(fold=fold,scenario=scenario,fraction=fraction,repeat=repeat,
                                   mask_seed=child_seed(seed,'hidden',fold,scenario,fraction,repeat))
                    metrics.extend(_score_draws(test,train,hidden,values,
                        {**context,'method':method,'draw':'pooled'},references.get(key)))
        return metrics, diagnostics, attempts, masks, dependence

    # Serial and parallel execution preserve the same fold/method semantics.
    tasks = [(part,group) for part in prepared
             for group in ((methods,) if workers<=1 else
                           tuple((method,) for method in methods) if part[1].values.shape[1] else (('I0',),))]
    for result in ordered_map(evaluate_fold,tasks,workers,bounded=True):
        for target, rows in zip((metrics,diagnostics,attempts,masks,dependence),result):
            target.extend(rows)
    # Same deterministic fold/mask/method order as the former fold-only loop.
    # Stable sorting retains feature, draw, strategy and diagnostic order.
    scenario_order = {key:i for i,key in enumerate(scenarios)}
    method_order = {key:i for i,key in enumerate(methods)}
    def output_order(row):
        return (row.get('fold',-1),
                -1 if row.get('kind')=='benchmark_fit' else
                scenario_order.get((row.get('scenario'),row.get('fraction')),-1),
                row.get('repeat',-1),method_order.get(row.get('method'),-1))
    for target in (metrics,diagnostics,attempts,masks,dependence):
        target.sort(key=output_order)
    attempts.extend([dict(kind='benchmark',method='I5',status='SKIPPED_BY_GATE',reason='MISSMDA_TRANSDUCTIVE_NO_INDUCTIVE_PROJECTION'),
                     dict(kind='benchmark',scenario='TEMPORAL',status='NOT_ESTIMABLE',reason='NO_VERIFIED_PRE_AGGREGATION_LINEAGE')])
    return metrics, diagnostics, attempts, masks, dependence


def _score_panel(test, train, hidden, predicted, context, reference=None):
    rows = []
    for name, meta in test.metadata.iterrows():
        cells = hidden[name]
        score = score_target(test.values.loc[cells,name], predicted.loc[cells,name],
                             train.values[name], meta.kind, meta.levels)
        if reference is not None:
            common = cells & predicted[name].notna() & reference[name].notna()
            actual = test.values.loc[common,name]
            score['n_common_with_I0'] = int(common.sum())
            if len(actual):
                value, ref = predicted.loc[common,name], reference.loc[common,name]
                if meta.kind in REGRESSION_KINDS:
                    score['paired_mae_difference_vs_I0'] = float((value-actual).abs().mean()-(ref-actual).abs().mean())
                    if score['train_scale'] > 0:
                        score['paired_normalized_mae_difference_vs_I0'] = score['paired_mae_difference_vs_I0']/score['train_scale']
                else:
                    score['paired_accuracy_difference_vs_I0'] = float((value==actual).mean()-(ref==actual).mean())
        rows.append({**context, 'feature':name, 'family':meta.family, 'domain':meta.domain, 'type':meta.kind, **score})
    return rows


def _score_draws(test, train, hidden, predictions, context,reference):
    pooled = test.values.mask(hidden)
    intervals = {}
    for name, meta in test.metadata.iterrows():
        draws = pd.concat([x[name] for x in predictions], axis=1)
        if meta.kind in REGRESSION_KINDS:
            pooled[name] = draws.median(axis=1)
            lo, hi = draws.quantile(.025,axis=1), draws.quantile(.975,axis=1)
            ok = hidden[name] & draws.notna().sum(axis=1).ge(2)
            coverage = test.values[name].between(lo,hi)
            intervals[name] = dict(interval_n=int(ok.sum()), interval_coverage=coverage[ok].mean(),
                                   interval_width=(hi-lo)[ok].mean(), interval_draws=len(predictions))
        else:
            pooled[name] = draws.mode(axis=1, dropna=True).reindex(columns=[0])[0].astype(test.values[name].dtype)
    return [{**row, **intervals.get(row['feature'],{})} for row in _score_panel(test,train,hidden,pooled,context,reference)]



def association_deltas(bundle, hidden, result, context):
    """Compare pairwise dependence on rows with truth and at least one masked target."""
    rows = []
    actual = bundle.values
    masked = hidden.columns[hidden.any()]
    pairs = set(tuple(sorted((a,b))) for a in masked for b in actual if a!=b)
    for a,b in sorted(pairs):
        common = ((hidden[a] | hidden[b]) & actual[[a,b]].notna().all(axis=1)
                  & result[[a,b]].notna().all(axis=1))
        n = int(common.sum())
        if n<5:
            continue
        a_type,b_type = bundle.metadata.loc[[a,b],'kind']
        true = actual.loc[common,[a,b]]
        fitted = result.loc[common,[a,b]]
        if min(*true.nunique(),*fitted.nunique())<2:
            continue
        if a_type in {'nominal','binary'} and b_type in {'nominal','binary'}:
            def cramer_v(frame):
                table = pd.crosstab(frame[a],frame[b])
                chi_squared = chi2_contingency(table,correction=False)[0]
                return np.sqrt(chi_squared/(len(frame)*min(table.shape[0]-1,table.shape[1]-1)))
            metrics = [('cramers_v',cramer_v(true),cramer_v(fitted))]
        elif a_type!='nominal' and b_type!='nominal':
            metrics = [(kind,true[a].corr(true[b],method=kind),fitted[a].corr(fitted[b],method=kind))
                       for kind in ('pearson','spearman')]
        else:
            category, numeric = (a,b) if a_type=='nominal' else (b,a)
            def correlation_ratio(frame):
                mean = frame[numeric].mean()
                part = frame.groupby(category)[numeric]
                return np.sqrt((part.size()*(part.mean()-mean)**2).sum()/((frame[numeric]-mean)**2).sum())
            metrics = [('correlation_ratio',correlation_ratio(true),correlation_ratio(fitted))]
        rows.extend(dict(**context,feature_a=a,feature_b=b,metric=kind,n_pairs=n,
                         observed=target,reconstructed=estimate,difference=estimate-target)
                    for kind,target,estimate in metrics)
    return rows

def aggregate_metrics(metrics):
    frame = pd.DataFrame(metrics)
    if frame.empty:
        return []
    dimensions = ['fold','scenario','fraction','repeat','method','draw']
    if 'strategy' in frame:
        frame['strategy'] = frame.strategy.fillna('POOLED')
        dimensions.append('strategy')
    counts = [name for name in ('n_evaluable','n_imputed','n_unresolved','n_abb','n_primary') if name in frame]
    numeric = [x for x in ['mae','rmse','normalized_mae','normalized_rmse','accuracy','macro_f1',
                            'balanced_accuracy','weighted_kappa','ordinal_mae','paired_mae_difference_vs_I0',
                            'paired_accuracy_difference_vs_I0'] if x in frame]
    rows = []
    for field in ('type','domain','family'):
        for key, group in frame.groupby([*dimensions, field], sort=False, dropna=False):
            row = dict(zip([*dimensions,field],key))
            row.update(group[counts].sum().to_dict())
            row.update(group[numeric].mean().to_dict())
            row.update(aggregation='macro_feature', n_features=group.feature.nunique(), coverage=
                       row['n_imputed']/row['n_evaluable'] if row['n_evaluable'] else np.nan)
            rows.append(row)
    return rows


def valid_membership(mapped):
    hard = mapped['hard'].copy()
    for i in np.flatnonzero(np.isfinite(hard)):
        if not mapped['supported'][int(hard[i])]:
            hard[i] = np.nan
    p = mapped['probabilities'].copy()
    p[:, ~mapped['supported']] = 0.
    sums = p.sum(axis=1)
    supported_patients = np.zeros(len(hard),dtype=bool)
    for i in np.flatnonzero(mapped['supported']):
        supported_patients[list(mapped['community_sets'][i])] = True
    valid_soft = mapped['covered'] & supported_patients & (sums>0)
    p[valid_soft] /= sums[valid_soft,None]
    p[~valid_soft] = 0.
    return hard,p,valid_soft


def co_membership(items, n):
    # items is representation -> method -> list of completed draw mappings.
    hard_n, soft_n, hard_w, soft_w = [np.zeros((n,n)) for _ in range(4)]
    raw, method_count, rep_count = [np.zeros((n,n),dtype=int) for _ in range(3)]
    for methods in items.values():
        any_rep = np.zeros((n,n),dtype=bool)
        for draws in methods.values():
            any_method = np.zeros((n,n),dtype=bool)
            weight = 1/(len(items)*len(methods)*len(draws))
            for mapped in draws:
                hard,p,soft = valid_membership(mapped)
                hard_ok = np.isfinite(hard)
                usable = hard_ok[:, None] & hard_ok[None, :]
                hard_n += weight*(usable & (hard[:, None]==hard[None, :]))
                hard_w += weight*usable
                soft_n += weight*(p@p.T)
                soft_w += weight*(soft[:, None] & soft[None,:])
                raw += usable
                any_method |= usable
            method_count += any_method
            any_rep |= any_method
        rep_count += any_rep
    return dict(hard=np.divide(hard_n,hard_w,out=np.full_like(hard_w,np.nan),where=hard_w>0),
                soft=np.divide(soft_n,soft_w,out=np.full_like(soft_w,np.nan),where=soft_w>0),
                hard_n=hard_n, soft_n=soft_n, hard_w=hard_w, soft_w=soft_w,
                draw_count=raw, method_count=method_count, representation_count=rep_count)


def robust_cores(consensus, settings, *, min_representations):
    hard = consensus['hard']
    edges = ((hard>=settings['core_threshold']) & (consensus['hard_w']>=settings['min_pair_support'])
             & (consensus['representation_count']>=min_representations))
    np.fill_diagonal(edges, False)
    # Greedy complete-link clusters, ordered by affinity and then canonical row.
    remaining, groups = set(range(len(hard))), []
    while remaining:
        seed = min(remaining, key=lambda i: (-int(edges[i,sorted(remaining)].sum()),i))
        group = [seed]
        neighbors = sorted((j for j in remaining if edges[seed,j]), key=lambda j: (-hard[seed,j],j))
        for j in neighbors:
            if edges[j,group].all():
                group.append(j)
        if len(group)>=settings['min_core_size']:
            groups.append(group)
            remaining.difference_update(group)
        else:
            remaining.remove(seed)
    return groups
