"""Outcome-blind preregistered gates and negative controls."""
from dataclasses import replace
from itertools import combinations
import numpy as np
from .s02_resampling import match_sets, wilson


def permute_observed(bundle, seed):
    if not bundle.metadata.construct.is_unique or not bundle.metadata.encoded.map(len).eq(1).all():
        raise ValueError('NULL_REQUIRES_ONE_SOURCE_PER_CONSTRUCT')
    rng = np.random.default_rng(seed)
    values = bundle.values.copy()
    for source in values:
        mask = bundle.observed[source]
        values.loc[mask, source] = rng.permutation(values.loc[mask, source].to_numpy())
    return replace(bundle, values=values)


def summarize(reference, attempts, requested):
    success = sum(a['status'] == 'PASS' for a in attempts)
    hits = np.zeros(len(reference), int)
    evaluable = np.zeros(len(reference), int)
    for a in attempts:
        if a['status'] != 'PASS':
            continue
        sampled = set(a['positions'])
        refs = [r & sampled for r in reference]
        eligible = [i for i,r in enumerate(refs) if len(r) >= 3]
        evaluable[eligible] += 1
        matches, _ = match_sets([refs[i] for i in eligible], [set(s) for s in a['regions']])
        for m in matches:
            hits[eligible[m['reference']]] += int(m['jaccard'] >= .50)
    rows = []
    for c, r in enumerate(reference):
        n, h = int(evaluable[c]), int(hits[c])
        lo, hi = wilson(h,n)
        score = h/n if n else None
        valid = success/requested >= .95 and n/requested >= .80
        rows.append(dict(community_id=c, n_patients=len(r), n_requested=requested, n_success=success,
                         n_evaluable=n, matched_successes=h, availability=n/requested,
                         success_fraction=success/requested, stability=score,
                         stability_conservative=h/requested, ci_low=float(lo) if n else None,
                         ci_high=float(hi) if n else None, evaluable=valid,
                         S=bool(valid and score is not None and score >= .80)))
    return rows


def null_maximum(results, expected):
    """All prespecified eligible representations must contribute."""
    if set(results) != set(expected) or any(not result['valid'] for result in results.values()):
        return dict(valid=False, maximum=1., reason='NULL_INCOMPLETE_OR_INVALID')
    values = [row['stability'] for result in results.values() for row in result['stability']
              if row['evaluable'] and row['stability'] is not None]
    return dict(valid=True, maximum=max(values, default=0.), reason='')


def null_gate(score, maxima):
    valid = len(maxima) == 20 and all(m['valid'] for m in maxima)
    if not valid:
        return False, None
    return bool(score > max(m['maximum'] for m in maxima)), (1+sum(m['maximum'] >= score for m in maxima))/21


def i3_matching(reference, candidates):
    pairs, _ = match_sets(reference, candidates)
    matched = {m['reference']: m for m in pairs}
    return [dict(community_id=i, jaccard=matched.get(i, {}).get('jaccard', 0.),
                 candidate_id=matched.get(i, {}).get('candidate')) for i in range(len(reference))]


def cross_match(passed, regions):
    rows = []
    for ra, rb in combinations(sorted(passed), 2):
        a,b = passed[ra],passed[rb]
        if not a or not b:
            continue
        pairs, scores = match_sets([regions[ra][c] for c in a], [regions[rb][c] for c in b])
        paired = {(p['reference'],p['candidate']) for p in pairs}
        for i, ca in enumerate(a):
            for j, cb in enumerate(b):
                score = float(scores[i,j])
                rows.append(dict(rep_a=ra, community_a=ca, rep_b=rb, community_b=cb,
                                 jaccard=score, one_to_one=(i,j) in paired,
                                 concordant=bool((i,j) in paired and score >= .50)))
    return rows


def selection(rows, cross, complete):
    passed = [r for r in rows if r['REGION_PASS']]
    robust = any(r['concordant'] for r in cross)
    status = ('INCONCLUSIVE' if not complete else
              'ROBUST_CROSS_REPRESENTATION_SCREEN' if robust else
              'REPRESENTATION_DEPENDENT_EXPLORATORY' if passed else
              'NO_REGION_MEETING_CRITERIA')
    return dict(status=status, local_positive=bool(passed), robust_pair=robust,
                full_required=bool(passed and complete),
                next_stage=('RESOLVE_INCOMPLETE' if not complete else 'FULL_REQUIRED' if passed else 'GRAPH03_DIMENSIONAL_PROPOSAL'),
                graph03_defining=False, outcome_access=False,
                interpretation='Absence of reproducible discrete regions is not proof of a continuous manifold.')
