"""Patient-set recovery on the retained Mapper nerve, independent of communities."""
from collections import Counter, defaultdict
import numpy as np

from .s02_resampling import match_sets, wilson

METHODS = ('repeated_subsampling', 'classic_bootstrap')


def ratio(x, n):
    return x/n if n else np.nan


def canonical(edges):
    return {tuple(sorted(edge)) for edge in edges}


def graph_sets(mapped, ids):
    return {name: {str(ids[i]) for i in members} for name, members in mapped['nodes'].items()}


def match_nodes(reference, candidates, sampled, settings):
    """Keep independent maxima and a secondary one-to-one assignment."""
    minimum = settings.get('minimum_match_patients', 3)
    restricted = {a: group & sampled for a, group in reference.items()}
    eligible = sorted(a for a in restricted if len(restricted[a]) >= minimum)
    names = sorted(candidates)
    matched, matrix = match_sets([restricted[a] for a in eligible], [candidates[b] for b in names])
    hungarian = {eligible[r['reference']]: names[r['candidate']] for r in matched if r['jaccard'] > 0}
    passed = (matrix >= settings['match_jaccard']) & (matrix > 0)
    rows, choices = {}, {}
    for i, a in enumerate(eligible):
        b = names[matrix[i].argmax()] if names and matrix[i].max() > 0 else None
        score = float(matrix[i].max()) if b else 0.
        choices[a] = [(names[j], matrix[i,j]) for j in np.flatnonzero(passed[i])]
        target = candidates[b] if b else set()
        rows[a] = dict(candidate=b, jaccard=score, hungarian=hungarian.get(a),
                       ambiguous=bool(b and np.sum(matrix[i] == score)>1),
                       recovered=bool(choices[a]), n_alternatives=len(choices[a]),
                       split=len(choices[a])>1, merge=bool(b and passed[:, names.index(b)].sum()>1),
                       retention=len(target & restricted[a])/len(restricted[a]),
                       n_new=len(target - restricted[a]))
    return rows, choices


def match_edge(a, b, shared, candidates, edges, nodes, choices):
    """Choose endpoints before looking at the candidate nerve."""
    pairs = sorted((-(x+y), u, v) for u,x in choices[a] for v,y in choices[b] if u!=v)
    individual = nodes[a]['candidate'], nodes[b]['candidate']
    merged = bool(choices[a] and choices[b] and individual[0]==individual[1])
    pair = pairs[0][1:] if pairs else None
    recovered = bool(pair and tuple(sorted(pair)) in edges)
    support = candidates[pair[0]] & candidates[pair[1]] if pair else set()
    comparable = bool(shared and pair)
    reason = ('lost_endpoint' if not choices[a] or not choices[b] else 'merged' if not pair
              else 'edge_absent' if not recovered else 'support_replaced' if shared and not shared & support
              else 'recovered')
    row = dict(recovered=recovered, reason=reason, distinct_endpoints=bool(pair),
               individual_merge=merged, pair_changed=bool(pair and pair!=individual),
               ambiguous=len(pairs)>1 and pairs[0][0]==pairs[1][0],
               candidate=pair[0] if pair else None, candidate_b=pair[1] if pair else None,
               support_status=('not_evaluable_original_support' if not shared else
                               'comparable' if pair else 'endpoints_unavailable'),
               support_jaccard=len(shared & support)/len(shared | support) if comparable else np.nan,
               retention=len(shared & support)/len(shared) if comparable else np.nan,
               n_new=len(support-shared) if comparable else np.nan)
    return row, support if recovered else set()


def summarize(rows, requested, valid, settings, preliminary):
    n = len(rows)
    successes = sum(r['recovered'] for r in rows)
    freq = ratio(successes, n)
    low, high = wilson(successes, n)
    if valid / requested < settings['minimum_success_fraction']:
        status = 'QC_FAILED'
    elif preliminary or n < settings.get('minimum_evaluable_replicates', 20):
        status = 'insufficient_support'
    else:
        status = 'stable' if freq >= settings['stable_threshold'] else 'unstable'
    summary = dict(n_requested=requested, n_valid=valid, n_failed=requested-valid, n_evaluable=n,
                   n_not_evaluable=valid-n, n_recovered=successes, evaluable_fraction=n/requested,
                   recovery=freq, conservative=successes/requested, wilson_low=low, wilson_high=high,
                   status=status, preliminary=preliminary)
    for key in ('jaccard','split','merge','ambiguous','retention','n_new','support_jaccard',
                'individual_merge','pair_changed'):
        values = [r[key] for r in rows if key in r and np.isfinite(r[key])]
        summary[key+'_mean'] = np.mean(values) if values else np.nan
        if key=='jaccard' and values:
            summary.update(zip(('q05','q25','median','q75','q95'), np.quantile(values,[.05,.25,.5,.75,.95])))
    summary['status_reason'] = ('SCREENING_ONLY' if preliminary else 'LOW_SUCCESS_FRACTION'
        if status=='QC_FAILED' else 'TOO_FEW_EVALUABLE_REPLICATES' if status=='insufficient_support'
        else 'RECOVERY_THRESHOLD_MET' if status=='stable' else 'BELOW_RECOVERY_THRESHOLD')
    return summary


class Recovery:
    def __init__(self, reference, edges, settings):
        self.reference, self.edges, self.settings = reference, canonical(edges), settings
        self.audit = []
        self.node = defaultdict(list)
        self.edge = defaultdict(list)
        self.patient = defaultdict(Counter)
        self.support = defaultdict(Counter)

    def observe(self, attempt, sampled, candidates, edges):
        edges = canonical(edges)
        nodes, choices = match_nodes(self.reference, candidates, sampled, self.settings)
        connected = {a for edge in edges for a in edge}
        covered, isolated, together = set(), set(), set()
        for name, group in candidates.items():
            covered.update(group)
            if name not in connected:
                isolated.update(group)
            if len(group)>1:
                together.update(group)
        evaluable, recovered = set(), set()
        common = {k:attempt[k] for k in ('replicate_id','sample_sha256','seed')}
        for name, group in self.reference.items():
            row = nodes.get(name, {})
            if row:
                self.node[name].append(row)
                evaluable.update(group)
                if row['recovered']:
                    recovered.update(group & candidates[row['candidate']])
            self.audit.append(dict(**common, node_id=name, evaluable=bool(row), **row))
        for patient in sampled:
            self.patient[patient].update(sampled=1, covered=int(patient in covered),
                isolated=int(patient in isolated), co_member=int(patient in together),
                evaluable=int(patient in evaluable), recovered=int(patient in recovered))
        for a,b in sorted(self.edges):
            shared = self.reference[a] & self.reference[b] & sampled
            row, support = {}, set()
            if a in nodes and b in nodes:
                row, support = match_edge(a,b,shared,candidates,edges,nodes,choices)
                self.edge[a,b].append(row)
            self.audit.append(dict(**common,node_id=a,node_b=b,evaluable=bool(row),**row))
            for patient in shared:
                self.support[a,b,patient].update(sampled=1, evaluable=int(bool(row)), recovered=int(patient in support))

    def finish(self, requested, valid, preliminary):
        def summary(rows):
            return summarize(rows, requested, valid, self.settings, preliminary)
        nodes = {a:summary(self.node[a]) for a in self.reference}
        edges = {}
        for pair in self.edges:
            rows = self.edge[pair]
            comparable = sum(r['distinct_endpoints'] for r in rows)
            counts = Counter(r['reason'] for r in rows)
            edges[pair] = dict(**summary(rows), n_distinct_endpoints=comparable,
                connectivity=ratio(sum(r['recovered'] for r in rows), comparable),
                n_support_evaluable=sum(r['support_status']=='comparable' for r in rows),
                n_support_unsampled=sum(r['support_status']=='not_evaluable_original_support' for r in rows),
                **{'n_'+key:counts[key] for key in ('merged','lost_endpoint','edge_absent','support_replaced')})
        return dict(nodes=nodes, edges=edges, audit=self.audit, patients=self.patient, support=self.support)
