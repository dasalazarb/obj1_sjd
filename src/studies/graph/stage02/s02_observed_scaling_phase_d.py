"""Restricted, prespecified Phase D. No outcome access and no Screen expansion."""
import numpy as np
import pandas as pd

from .s02_mapper_engine import analyze, frozen_membership
from .s02_observed_scaling import APPROVED_POLICY, representation_qc
from .s02_reconstruction_data import child_seed, NotEstimable
from .s02_resampling import match_sets, resample
from .s02_missingness_registry import NotEstimable as ResampleNotEstimable


def execute_phase_d(model, reference_space, domains, run_id):
    if model.scaler.policy != APPROVED_POLICY:
        raise ValueError('PHASE_D_REQUIRES_APPROVED_POLICY')
    panel = model.panel
    settings = model.settings
    config = panel.config
    ids = panel.bundle.values.index
    seed = child_seed(panel.protocol.seed, APPROVED_POLICY, 'sampling', run_id)
    mapper_attempts = 0

    def map_checked(space):
        nonlocal mapper_attempts
        mapper_attempts += 1
        return analyze(space, config)

    reference = map_checked(reference_space)
    refs = reference['community_sets']

    def refit(positions):
        try:
            trained = model.training_subset(ids[positions])
            imp = trained.fit_imputer('I0', child_seed(seed, tuple(positions.tolist())))
            space, completed = trained.space(imp)
            qc, _ = representation_qc(trained, space, completed, domains, domain_minimum=.01)
            if qc['status'] != 'PASS':
                raise ResampleNotEstimable('QC_BLOCKED: ' + '; '.join(qc['reasons']))
            return space
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            raise ResampleNotEstimable(str(exc)) from exc

    sampled = resample(refs, len(ids), refit, map_checked, settings, seed=seed,
                       identifier=run_id, replicates=25)
    stability = pd.DataFrame(sampled['stability'])
    if not stability.empty:
        stability['availability'] = stability.n_evaluable / stability.n_requested
        stability['stable'] &= stability.availability.ge(settings['min_availability'])
        stability['stable'] &= stability.community_id.map(lambda c: bool(reference['supported'][c]))
    stable = dict(zip(stability.get('community_id', []),
                      ['stable' if x else 'provisional' for x in stability.get('stable', [])]))
    matching, i3_attempts = [], []
    for draw in range(3):
        draw_seed = child_seed(panel.protocol.seed, APPROVED_POLICY, 'I3', draw)
        row = dict(draw=draw, seed=draw_seed, status='FAILED', reason='')
        try:
            imp = model.fit_imputer('I3', draw_seed)
            space, completion = model.space(imp, draw=draw)
            qc, _ = representation_qc(model, space, completion, domains, domain_minimum=.01)
            if qc['status'] != 'PASS':
                row.update(status='QC_BLOCKED', reason='; '.join(qc['reasons']))
            else:
                mapped = map_checked(space)
                ref_ids = [i for i, group in enumerate(refs) if reference['supported'][i]]
                candidates = [i for i, group in enumerate(mapped['community_sets']) if mapped['supported'][i]]
                pairs, _ = match_sets([refs[i] for i in ref_ids],
                                      [mapped['community_sets'][i] for i in candidates])
                matched = {ref_ids[p['reference']]: p for p in pairs}
                for i in ref_ids:
                    pair = matched.get(i)
                    matching.append(dict(draw=draw, reference_community=i,
                                         candidate_community=candidates[pair['candidate']] if pair else None,
                                         jaccard=pair['jaccard'] if pair else 0.,
                                         status='MATCHED' if pair else 'UNMATCHED'))
                row.update(status='PASS', n_covered=int(mapped['covered'].sum()),
                           n_communities=len(mapped['community_sets']))
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            row['reason'] = type(exc).__name__ + ': ' + str(exc).split(':')[0]
        i3_attempts.append(row)
    n_i3 = sum(row['status'] == 'PASS' for row in i3_attempts)
    status = dict(status='COMPLETE' if sampled['qc_pass'] and n_i3 == 3 else 'COMPLETE_WITH_LIMITATIONS',
                  n_mapper_attempts=mapper_attempts, n_resampling_requested=25,
                  n_resampling_success=sampled['n_success'], n_i3_requested=3, n_i3_success=n_i3,
                  n_patients=len(ids), n_covered=int(reference['covered'].sum()),
                  n_supported=int(reference['supported'].sum()), graph03_defining=False,
                  visibility='INTERNAL_RESTRICTED')
    baseline = pd.DataFrame({'patient_id': ids})
    membership = frozen_membership(run_id, baseline, reference, stable)
    nodes = [dict(node_id=node, patient_id=ids[i], community_id=c)
             for c, group in enumerate(reference['communities'])
             for node in group for i in sorted(reference['nodes'][node])]
    edges = [dict(source_node=a, target_node=b, weight=data.get('weight'))
             for a, b, data in reference['nerve'].edges(data=True)]
    dictionary = [dict(community_id=c, n_patients=len(group), supported=bool(reference['supported'][c]),
                       stability=stable.get(c, 'not_evaluated')) for c, group in enumerate(refs)]
    return status, {
        'phase_d_qc.json': status,
        'region_selection.json': dict(status='AWAITING_STRUCTURAL_RULE_APPROVAL',
                                      graph03_defining=False, outcome_access=False),
        'community_stability.csv': stability,
        'resampling_attempts.csv': pd.DataFrame(sampled['attempts']),
        'resampling_matching.csv': pd.DataFrame(sampled['alignments']),
        'i3_matching.csv': pd.DataFrame(matching, columns=['draw', 'reference_community', 'candidate_community', 'jaccard', 'status']),
        'i3_attempts.csv': pd.DataFrame(i3_attempts),
        'community_membership_internal.csv': pd.DataFrame(membership),
        'mapper_nodes_internal.csv': pd.DataFrame(nodes),
        'mapper_edges.csv': pd.DataFrame(edges),
        'community_dictionary.csv': pd.DataFrame(dictionary),
        'reference_coverage.csv': pd.DataFrame([dict(n_patients=len(ids), n_covered=status['n_covered'],
                                                    n_supported=status['n_supported'])]),
    }
