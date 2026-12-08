"""Optional cohort-local missMDA completion, with no runtime installation."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import s02_legacy as legacy
from .s02_reconstruction import finish_completion, project_to_support
from src.studies.graph._baseline_preparation import DISCRETE
from .s02_reconstruction_data import NotEstimable, encode_completed


def native_completion(bundle, representation, selected, family, lab_groups, feature_to_lab, settings, seed, *, weights=None):
    if representation=='R2':
        raise NotEstimable('NO_VALIDATED_HIERARCHICAL_MFA_COMPLETION')
    if representation=='R3':
        raise ValueError('GOWER_FACTORIAL_COMPLETION_NOT_APPLICABLE')
    rscript = shutil.which('Rscript')
    if rscript is None:
        raise NotEstimable('RSCRIPT_UNAVAILABLE')
    check = subprocess.run([rscript, '--vanilla', '-e',
        'quit(status=if(requireNamespace("missMDA", quietly=TRUE)) 0 else 2)'],
        capture_output=True, check=False, timeout=30)
    if check.returncode:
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
    if representation=='R4':
        matrix = raw.copy()
        nominal = []
        for i, (source, info) in enumerate(bundle.metadata.iterrows(), start=1):
            if info.kind=='nominal':
                nominal.append(i)
                matrix[source] = raw[source].map({level: k for k,level in enumerate(info.levels)}).astype(float)
        if not nominal:
            raise NotEstimable('FAMD_NO_NOMINAL_VARIABLE')
        method = 'FAMD'
    else:
        encoded = encode_completed(bundle, raw, selected)
        if encoded.nunique().lt(2).any():
            raise NotEstimable('INACTIVE_NATIVE_FACTORIAL_COLUMN')
        scenario = 'S3' if representation=='R0' else 'S4'
        # Use the historical scaler and first-singular-value balance, and
        # recover its diagonal affine transform from observed cells only.
        transformed, _, _ = legacy.prepare_matrix(encoded, family, True, representation=='R1',
                                                   lab_groups, feature_to_lab, scenario, weights=weights)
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
            raise RuntimeError('NATIVE_FACTORIAL_RUNNER_FAILED')
        rebuilt = pd.read_csv(directory/'completed.csv')
    if rebuilt.shape!=matrix.shape or tuple(rebuilt)!=tuple(matrix):
        raise ValueError('MISSMDA_COMPLETED_MATRIX_SCHEMA_MISMATCH')
    rebuilt.index = raw.index
    if method=='PCA':
        rebuilt = rebuilt/pd.Series(slope)+center
    completed = raw.copy()
    for source, info in bundle.metadata.iterrows():
        missing = eligible[source] & raw[source].isna()
        if not missing.any():
            continue
        if method=='FAMD':
            estimate = rebuilt.loc[missing,source].to_numpy()
            if info.kind=='nominal':
                codes = {i: level for i,level in enumerate(info.levels)}
                completed.loc[missing,source] = [codes.get(code, pd.NA) for code in estimate]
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
        diagnostics=[dict(event='native', native_method=method, inference='TRANSDUCTIVE',
            rank=last[0] if len(last)==2 else None, missmda_version=last[1] if len(last)==2 else None)])
