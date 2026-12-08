"""Immutable phase handoff and investigator decision verification."""
from datetime import date
import hashlib
from pathlib import Path

import yaml

from src.studies.graph._pipeline import digest
from ..s03_n3_decisions import verify_detached_signature
from .d03_reference import focused

FAMILIES = ('R2_MFA', 'R3_OBS')
GATE1 = ('CONTINUE_EXPLORATORY', 'RESTRICT_REPRESENTATION', 'SUSPEND_INTERPRETATION',
         'INSUFFICIENT_EVIDENCE')
GATE3 = ('STABLE_SUBSPACE_CANDIDATE', 'STABLE_NEIGHBORHOOD_CANDIDATE',
         'IMPUTATION_SENSITIVE', 'OBSERVATION_SENSITIVE', 'INSUFFICIENT_EVIDENCE')
CANDIDATES = {'STRUCTURAL_CANDIDATE', 'DESIGN_SENSITIVE', 'CLINICAL_QC_REVIEW'}


def parent_manifest(directory, profile, scientific_identity):
    manifest_file = directory / 'run_manifest.json'
    before = digest(manifest_file)
    manifest = focused.verified_manifest(directory)
    if (before != digest(manifest_file) or manifest['profile'] != profile
            or manifest['scientific_identity'] != scientific_identity
            or manifest['outcome_access'] is not False or manifest['graph03_defining'] is not False):
        raise ValueError('PARENT_IDENTITY_MISMATCH')
    return manifest, before


def review_document(path, key, expected_key_sha, gate, parent, manifest):
    """A detached signature binds the exact document to a separately pinned reviewer key."""
    if not key or not expected_key_sha or digest(key) != expected_key_sha:
        raise ValueError('REVIEW_TRUST_KEY_NOT_VERIFIED')
    sig = Path(str(path) + '.sig')
    key_bytes, sig_bytes = key.read_bytes(), sig.read_bytes()
    payload = path.read_bytes()
    before = {path: hashlib.sha256(payload).hexdigest(), key: hashlib.sha256(key_bytes).hexdigest(),
              sig: hashlib.sha256(sig_bytes).hexdigest()}
    if before[key] != expected_key_sha or not verify_detached_signature(payload, sig, key):
        raise ValueError('REVIEW_SIGNATURE_INVALID')
    if any(digest(file) != sha for file, sha in before.items()):
        raise ValueError('REVIEW_CHANGED_DURING_VERIFICATION')
    review = yaml.safe_load(payload)
    if not isinstance(review, dict):
        raise ValueError('REVIEW_NOT_A_DOCUMENT')
    expected = dict(schema_version='graph03a.review.v1', gate=gate, parent_manifest_sha256=parent,
                    config_sha256=manifest['config_sha256'], evidence_sha256=manifest['evidence_sha256'])
    if any(review.get(key) != value for key, value in expected.items()):
        raise ValueError('REVIEW_SCOPE_OR_EVIDENCE_MISMATCH')
    for field in ('author', 'justification', 'review_id'):
        if not isinstance(review.get(field), str) or not review[field].strip():
            raise ValueError('REVIEW_MISSING_ATTESTATION')
    signed_date = date.fromisoformat(str(review['date']))
    if signed_date < date.fromisoformat(manifest['written_date']):
        raise ValueError('REVIEW_PREDATES_EVIDENCE')
    scope = review['scope']
    if not isinstance(scope, list) or not scope or len(scope) != len(set(scope)) or set(scope) - set(FAMILIES):
        raise ValueError('REVIEW_INVALID_REPRESENTATION_SCOPE')
    if gate == 'gate1' and review.get('decision') not in GATE1:
        raise ValueError('INVALID_GATE1_DECISION')
    if gate == 'gate3':
        result = review.get('decisions')
        if not isinstance(result, dict) or set(result) != set(scope) or set(result.values()) - set(GATE3):
            raise ValueError('INVALID_GATE3_DECISIONS')
        if result.get('R2_MFA') == 'STABLE_NEIGHBORHOOD_CANDIDATE' or result.get('R3_OBS') == 'STABLE_SUBSPACE_CANDIDATE':
            raise ValueError('GATE3_APPROVAL_FAMILY_MISMATCH')
        cleared = review.get('clinical_qc_reviewed', [])
        if not isinstance(cleared, list) or set(cleared) - set(scope):
            raise ValueError('INVALID_CLINICAL_QC_REVIEW_SCOPE')
    return review, before


def gate3_status(gate2, fits, minimum, scope, comparisons=(), primary_k=10):
    result = {}
    for rep in scope:
        if gate2[rep]['status'] not in CANDIDATES:
            result[rep] = dict(status='NOT_RUN_GATE_BLOCKED', experiments=[])
            continue
        rate = {}
        for row in fits:
            if row['representation'] not in ({'R2_MFA'} if rep == 'R2_MFA' else {'R3_OBS', 'R3_IMPUTED'}):
                continue
            eligible = row['status'] == 'COMPLETE'
            if eligible and row['representation'] == 'R2_MFA':
                eligible = any(c['experiment'] == row['experiment'] and c['method'] == row['method']
                               and c['subset'] == row['subset'] and c['draw'] == row['draw']
                               and c['comparator'] == 'ANCHOR_RESTRICTED' and c['status'] == 'COMPLETE'
                               for c in comparisons)
            if eligible and row['representation'] in ('R3_OBS', 'R3_IMPUTED'):
                eligible = any(c['experiment'] == row['experiment'] and c['method'] == row['method']
                               and c['representation'] == row['representation'] and c['subset'] == row['subset']
                               and c['draw'] == row['draw'] and c['comparator'] == 'ANCHOR_RESTRICTED'
                               and c.get('k') == primary_k and c.get('candidate_policy') == 'COMMON'
                               and c['status'] == 'COMPLETE' for c in comparisons)
            rate.setdefault((row['experiment'], row['method'], row['representation']), []).append(eligible)
        sets = [dict(experiment=key[0], method=key[1], representation=key[2],
                     n_success=sum(values), n_expected=len(values), fraction=sum(values) / len(values))
                for key, values in sorted(rate.items())]
        complete = bool(sets) and all(s['fraction'] >= minimum for s in sets)
        result[rep] = dict(status='AWAITING_ROBUSTNESS_REVIEW' if complete else 'INSUFFICIENT_EVIDENCE',
                           experiments=sets)
    return result
