"""Optional cohort-local missMDA completion, with no runtime installation."""
from functools import lru_cache
from pathlib import Path
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import s02_legacy as legacy
from .s02_reconstruction import finish_completion, project_to_support
from src.studies.graph._baseline_preparation import DISCRETE
from .s02_reconstruction_data import NotEstimable, encode_completed


def runner_error(stderr):
    """Publish only whitelisted error classes and stages, never R's raw data output."""
    stage = 'UNKNOWN'
    for line in stderr.splitlines():
        if line.startswith('GRAPH02_R_STAGE:'):
            candidate = line.split(':',1)[1].strip()
            if candidate in {'READ','TUNE','IMPUTE','DECODE','WRITE'}:
                stage = candidate
    message = stderr.lower()
    for tokens, reason in [
        (('graph02_factor_code_invalid',), 'FACTOR_CODE_INVALID'),
        (('fails to converge','stopped after','non-convergence'), 'NONCONVERGENCE'),
        (('ncp is too large','insufficient factorial support'), 'RANK_SUPPORT'),
        (('infinite or missing values','missing value where true/false needed','nan'), 'NONFINITE_INTERNAL_MATRIX'),
        (('contrasts can be applied','only one level','single level'), 'INACTIVE_FACTOR_LEVEL'),
        (('mixed data',), 'NO_MIXED_SUPPORT'),
        (('subscript out of bounds','incorrect number of dimensions'), 'DIMENSION_MISMATCH'),
    ]:
        if any(token in message for token in tokens):
            return f'NATIVE_FACTORIAL_RUNNER_FAILED:{stage}:{reason}'
    return f'NATIVE_FACTORIAL_RUNNER_FAILED:{stage}:UNCLASSIFIED_R_ERROR'


def active_columns(matrix):
    inactive = matrix.columns[matrix.nunique(dropna=True).lt(2)]
    if len(inactive):
        raise NotEstimable('INACTIVE_NATIVE_FACTORIAL_COLUMN:' + '|'.join(map(str, inactive)))


def inactive_sources(bundle, selected, representation):
    """Detect inactive whole source variables on visible cells only."""
    raw = bundle.values
    inactive = set(raw.columns[raw.nunique(dropna=True).lt(2)])
    if representation != 'R4':
        encoded = encode_completed(bundle, raw, selected)
        bad = set(encoded.columns[encoded.nunique(dropna=True).lt(2)])
        inactive.update(source for source, info in bundle.metadata.iterrows()
                        if bad.intersection(info.encoded))
    return tuple(source for source in raw if source in inactive)


@lru_cache(maxsize=8)
def missmda_available(rscript, runtime):
    """Check once per worker/runtime, never install or bypass a missing package."""
    check = subprocess.run([rscript,'--vanilla','-e',
        'quit(status=if(requireNamespace("missMDA", quietly=TRUE)) 0 else 2)'],
        capture_output=True,check=False,timeout=30)
    return check.returncode==0


def native_completion(bundle, representation, selected, family, lab_groups, feature_to_lab, settings, seed, *, weights=None):
    if representation=='R2':
        raise NotEstimable('NO_VALIDATED_HIERARCHICAL_MFA_COMPLETION')
    if representation=='R3':
        raise ValueError('GOWER_FACTORIAL_COMPLETION_NOT_APPLICABLE')
    rscript = shutil.which('Rscript')
    if rscript is None:
        raise NotEstimable('RSCRIPT_UNAVAILABLE')
    runtime = tuple(os.environ.get(name,'') for name in
                    ('PATH','R_HOME','R_LIBS','R_LIBS_USER','R_LIBS_SITE','LD_LIBRARY_PATH'))
    if not missmda_available(rscript,runtime):
        raise NotEstimable('MISSMDA_UNAVAILABLE')
    raw = bundle.values
    eligible = bundle.eligible(settings['allow_unknown'])
    if not eligible.all().all():
        raise NotEstimable('STRUCTURAL_GAPS_IN_FACTORIAL_PANEL')
    if not raw.notna().any(axis=1).all():
        raise NotEstimable('PATIENT_WITHOUT_FACTORIAL_SCORES')
    if not raw.isna().any().any():
        return finish_completion(bundle, raw.copy(), bundle, eligible, method='I5', seed=seed,
                                 diagnostics=[dict(event='native', reason='COMPLETE_INPUT')])
    inactive = inactive_sources(bundle, selected, representation)
    active = [source for source in raw if source not in inactive]
    audit = [dict(event='native_inactive_source', feature=source,
                  reason='INACTIVE_NATIVE_FACTORIAL_COLUMN',
                  n_observed=int(raw[source].notna().sum()),
                  n_visible_levels=int(raw[source].nunique()),
                  n_unresolved=int((eligible[source] & raw[source].isna()).sum()))
             for source in inactive]
    if len(active)<2:
        raise NotEstimable('INSUFFICIENT_ACTIVE_FACTORIAL_SOURCES')
    working = bundle.slice(columns=active)
    if not working.values.notna().any(axis=1).all():
        raise NotEstimable('PATIENT_WITHOUT_ACTIVE_FACTORIAL_SCORES')
    if not working.values.isna().any().any():
        return finish_completion(bundle, raw.copy(), bundle, eligible, method='I5', seed=seed,
                                 diagnostics=[*audit, dict(event='native', reason='COMPLETE_ACTIVE_INPUT')],
                                 abb_excluded=inactive)
    if representation=='R4':
        matrix = working.values.copy()
        nominal = []
        policy = settings.get('famd_categorical_policy','NOMINAL_ONLY')
        if policy not in {'NOMINAL_ONLY','NOMINAL_BINARY'}:
            raise ValueError('INVALID_FAMD_CATEGORICAL_POLICY')
        factor_kinds = {'nominal','binary'} if policy=='NOMINAL_BINARY' else {'nominal'}
        for i, (source, info) in enumerate(working.metadata.iterrows(), start=1):
            if info.kind in factor_kinds:
                nominal.append(i)
                matrix[source] = raw[source].map({level: k for k,level in enumerate(info.levels)}).astype(float)
        if not nominal:
            raise NotEstimable('FAMD_NO_NOMINAL_VARIABLE')
        if len(nominal)==matrix.shape[1]:
            raise NotEstimable('FAMD_NO_MIXED_VARIABLES')
        active_columns(matrix)
        method = 'FAMD'
    else:
        retained = {name for names in working.metadata.encoded for name in names}
        selected = [name for name in selected if name in retained]
        encoded = encode_completed(working, working.values, selected)
        active_columns(encoded)
        scenario = 'S3' if representation=='R0' else 'S4'
        # Use the historical scaler and first-singular-value balance, and
        # recover its diagonal affine transform from observed cells only.
        transformed, order, _ = legacy.prepare_matrix(encoded, family, True, representation=='R1',
                                                   lab_groups, feature_to_lab, scenario, weights=weights)
        transformed = pd.DataFrame(transformed, index=encoded.index, columns=order).loc[:,encoded.columns].to_numpy()
        center = encoded.median()
        slope = {}
        for j, name in enumerate(encoded):
            ok = encoded[name].notna().to_numpy()
            x = encoded.loc[ok,name].to_numpy()-center[name]
            slope[name] = float(x @ transformed[ok,j] / (x @ x))
        if not all(np.isfinite(v) and v>0 for v in slope.values()):
            raise NotEstimable('INVALID_NATIVE_FACTORIAL_SCALING')
        matrix = (encoded-center)*pd.Series(slope)
        nominal = []
        method = 'PCA'
    with TemporaryDirectory(prefix='graph02-factorial-') as tmp:
        directory = Path(tmp)
        matrix.to_csv(directory/'input.csv', index=False)
        (directory/'nominal.txt').write_text(' '.join(map(str,nominal)))
        process = subprocess.run([rscript, '--vanilla', str(Path(__file__).with_name('s02_native_completion_runner.R')),
            str(directory/'input.csv'), str(directory/'completed.csv'), method,
            str(1+seed%(2**31-2)), str(directory/'nominal.txt')], capture_output=True, text=True, timeout=3600)
        if process.returncode or not (directory/'completed.csv').is_file():
            raise RuntimeError(runner_error(process.stderr))
        rebuilt = pd.read_csv(directory/'completed.csv')
    if rebuilt.shape!=matrix.shape or tuple(rebuilt)!=tuple(matrix):
        raise ValueError('MISSMDA_COMPLETED_MATRIX_SCHEMA_MISMATCH')
    rebuilt.index = raw.index
    if method=='PCA':
        rebuilt = rebuilt/pd.Series(slope)+center
    completed = raw.copy()
    for source, info in working.metadata.iterrows():
        missing = eligible[source] & raw[source].isna()
        if not missing.any():
            continue
        if method=='FAMD':
            estimate = rebuilt.loc[missing,source].to_numpy()
            if info.kind in factor_kinds:
                codes = {i: level for i,level in enumerate(info.levels) if level in set(raw[source].dropna())}
                if not all(pd.notna(code) and code in codes for code in estimate):
                    raise RuntimeError('NATIVE_FACTORIAL_RUNNER_FAILED:DECODE:FACTOR_CODE_INVALID')
                completed.loc[missing,source] = [codes[code] for code in estimate]
                continue
        elif info.kind=='nominal':
            encoded_levels = list(info.encoding)
            prototypes = np.asarray([[level==known for known in encoded_levels] for level in info.levels])
            d = ((rebuilt.loc[missing,list(info.encoded)].to_numpy()[:,None,:]-prototypes[None,:,:])**2).sum(axis=2)
            good = np.isfinite(d).all(axis=1)
            completed.loc[missing.index[missing][good],source] = np.asarray(info.levels)[d[good].argmin(axis=1)]
            continue
        else:
            estimate = rebuilt.loc[missing,info.encoded[0]].to_numpy()
        if info.kind in {'binary'} | DISCRETE:
            estimate = project_to_support(estimate, raw[source].dropna().unique())
        completed.loc[missing,source] = estimate
    last = process.stdout.strip().splitlines()[-1].split() if process.stdout.strip() else []
    return finish_completion(bundle, completed, bundle, eligible, method='I5', seed=seed,
        diagnostics=[*audit, dict(event='native', native_method=method, inference='TRANSDUCTIVE',
            n_active_sources=len(active), n_inactive_sources=len(inactive),
            rank=last[0] if len(last)>=2 else None, missmda_version=last[1] if len(last)>=2 else None,
            famd_categorical_policy=policy if method=='FAMD' else None,
            n_factor_variables=len(nominal),
            tuning_rank_max=int(last[2]) if len(last)==4 else None,
            rank_retries=int(last[3]) if len(last)==4 else None)], abb_excluded=inactive)
