"""Refit and match the fixed clinical panel from the frozen Screen."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib import import_module
import re

import numpy as np
import pandas as pd

from .s02_feature_registry import construct_weights
from .s02_mapper_engine import analyze
from .s02_reconstruction_data import supported_columns
from .s02_reconstruction_evaluation import valid_membership
from .s02_reconstruction_run import ReconstructionStudy
from .s02_visualization_data import validate_topology

audit = import_module('src.studies.graph.02_graph_information_support')

# Look only at direct lineage and descriptive registry fields. Clinical
# constructs that merely correlate with age are part of the fixed panel.
DEMOGRAPHIC_LINEAGE = re.compile(
    r'(?i)(?:^|[^a-z0-9])(?:demo(?:graphy|graphic[s]?)?|age_at_(?:baseline|visit)|'
    r'age_(?:band|group|years)|(?:baseline|visit)_age|(?:date_of_)?birth|dob|sex|gender|'
    r'race|racial|ethnic(?:ity)?|hispanic|latino)(?:$|[^a-z0-9])'
)


def exclude_demography(frozen, plan, *, require_supported=True):
    meta = frozen.bundle.metadata
    excluded = meta.index[meta.domain.eq(plan['exclude_domain'])]
    audit.require(set(excluded) == set(plan['exclude_sources']), 'UNEXPECTED_DEMOGRAPHIC_SOURCES')
    retained = meta.index[~meta.index.isin(excluded)]
    audit.require(len(retained) == plan['retained_source_constructs'], 'UNEXPECTED_RETAINED_SOURCE_COUNT')
    registry = frozen.registry.set_index('feature', drop=False).loc[frozen.encoded]
    demography = registry.source_column.isin(excluded)
    audit.require(registry.clinical_domain.eq(plan['exclude_domain']).equals(demography)
                  and set(registry.loc[demography, 'feature']) == {x for enc in meta.loc[excluded, 'encoded'] for x in enc},
                  'UNEXPECTED_DEMOGRAPHIC_ENCODING')
    all_registry = frozen.registry
    lineage = all_registry.loc[all_registry.source_column.isin(excluded), 'derivation_group'].dropna()
    candidate = registry.loc[~demography]
    fields = ['feature', 'source_column', 'derivation_group', 'family', 'technical_family', 'subdomain', 'role']
    markers = candidate[fields].fillna('').astype(str).agg(' '.join, axis=1)
    audit.require(not candidate.derivation_group.isin(lineage).any() and not markers.str.contains(DEMOGRAPHIC_LINEAGE).any(),
                  'POSSIBLE_DIRECT_DEMOGRAPHIC_PROXY_IN_FIXED_PANEL')
    bundle = frozen.bundle.slice(columns=retained)
    encoded = candidate.feature.tolist()
    audit.require(set(encoded) == {x for enc in bundle.metadata.encoded for x in enc}
                  and bundle.values.index.equals(frozen.bundle.values.index)
                  and (not require_supported or list(supported_columns(bundle, frozen.protocol.settings)) == list(retained)),
                  'ABLATION_INPUT_SUPPORT_OR_IDENTITY_MISMATCH')
    families = {name: audit.legacy.family_name(candidate.at[name, 'family']) for name in encoded}
    audit.require(all(families[name] == frozen.families[name] for name in encoded), 'RETAINED_FAMILY_MISMATCH')
    return audit.FrozenPanel(bundle, encoded, candidate.reset_index(drop=True), families, frozen.config, frozen.protocol)


@dataclass
class Topology:
    communities: dict
    nodes: dict
    covered: set
    hard: dict
    counts: dict
    edges: Counter


def mapper_topology(space, frozen):
    audit.require(space.raw.index.equals(frozen.bundle.values.index), 'MAPPER_PATIENT_ORDER_MISMATCH')
    audit.require(np.isfinite(space.lens).all() and np.ptp(space.lens, axis=0).max() > 0,
                  'DEGENERATE_MAPPER_LENS')
    ids = space.raw.index
    settings = frozen.config['mapper']
    epsilon = audit.legacy.CANON.eps_kdist(space.cluster, settings['eps_k_neighbors'], settings['eps_percentile'])
    mapped = analyze(space, frozen.config)
    groups = {key: set(ids[sorted(part)]) for key, part in enumerate(mapped['community_sets'])}
    nodes = {key: [frozenset(ids[sorted(mapped['nodes'][node])]) for node in part]
             for key, part in enumerate(mapped['communities'])}
    covered = set(ids[mapped['covered']])
    hard = valid_membership(mapped)[0] if groups else mapped['hard']
    assigned = {key: set(ids[hard == key]) for key in groups}
    audit.require(set().union(*groups.values()) == covered
                  and all(assigned[key] <= group for key, group in groups.items())
                  and all(bool(mapped['supported'][key]) == (len(group) >= audit.MIN_CANDIDATE)
                          for key, group in groups.items()), 'INCONSISTENT_REPLAYED_MAPPER_MEMBERSHIP')
    counts = dict(n_processed=len(ids), n_covered=len(covered), n_hard=int(np.isfinite(hard).sum()),
                  n_communities=len(groups), n_supported=int(mapped['supported'].sum()),
                  n_nodes=len(mapped['nodes']), n_edges=mapped['nerve'].number_of_edges(),
                  n_components=len(mapped['components']), modularity=mapped['modularity'],
                  n_encoded=len(space.features), n_constant_encoded=int(space.raw.nunique().le(1).sum()),
                  pca_dimension=space.cluster.shape[1],
                  pca_explained_variance=space.legacy_rep.pca.explained_variance_ratio_.sum(),
                  dbscan_epsilon=epsilon)
    edges = edge_signatures(mapped['nerve'], {
        node: frozenset(ids[sorted(members)]) for node, members in mapped['nodes'].items()
    })
    return Topology(groups, nodes, covered, assigned, counts, edges)


def edge_signatures(nerve, members):
    return Counter(frozenset((members[left], members[right])) for left, right in nerve.edges)


def verify_reference_mapper(space, frozen, ref, release, log):
    # Validate and reconcile the frozen nerve and supported hard assignments
    # against the same attempt before comparing replayed memberships.
    def rows(kind):
        frame = release.read(audit.PARQUETS[kind])
        return frame.loc[frame.experiment_id.eq(ref.row.experiment_id)]

    expected = validate_topology(ref.row, rows('lens'), rows('nodes'), rows('edges'), rows('membership'))
    actual = mapper_topology(space, frozen)
    expected_nodes = defaultdict(list)
    for key, members in ref.nodes.values():
        expected_nodes[key].append(frozenset(members))

    def signatures(communities, nodes, hard_groups):
        return Counter((frozenset(members), frozenset(Counter(nodes[key]).items()),
                        frozenset(hard_groups[key])) for key, members in communities.items())

    hard = {key: set(expected.hard.index[expected.hard.eq(key)]) for key in ref.communities}
    agrees = (actual.covered == ref.covered
              and actual.edges == edge_signatures(expected.nerve, {node: frozenset(group) for node, (_, group) in ref.nodes.items()})
              and actual.counts['n_components'] == ref.row.n_components
              and signatures(actual.communities, actual.nodes, actual.hard) ==
              signatures(ref.communities, expected_nodes, hard))
    log.add('reference', 'Mapper replay', status='PASS' if agrees else 'NOT_ESTIMABLE', **actual.counts)
    audit.require(agrees, 'FROZEN_MAPPER_REPLAY_MISMATCH')
    return actual


def weighting_audit(panel, space, label):
    representation = space.legacy_rep
    registry = panel.registry.set_index('feature').loc[panel.encoded]
    weights = construct_weights(panel.registry, panel.encoded)
    block_rows = representation.balance_audit.set_index('block')
    loadings = pd.DataFrame(representation.pca.components_[:2].T ** 2, index=representation.transformed_features,
                            columns=['pc1_squared_loading', 'pc2_squared_loading'])
    rows = []
    for block in representation.fitted_blocks:
        names = block.medians.index
        family = panel.families[names[0]]
        audit.require(all(panel.families[name] == family for name in names), 'UNEXPECTED_SCALING_BLOCK')
        scale = block_rows.loc[family]
        transformed = block.transform(representation.raw)
        for name, weight, divisor in zip(names, block.weights, block.scaler.scale_):
            meta = registry.loc[name]
            audit.require(np.isclose(weight, weights[name]) and np.isclose(block.sigma, scale.sigma1_before_weighting),
                          'INCONSISTENT_SCALING_AUDIT')
            rows.append(dict(fit=label, source=meta.source_column, encoded=name, clinical_domain=meta.clinical_domain,
                             technical_family=meta.technical_family, scaling_block=family, role=meta.role,
                             derivation_group=meta.derivation_group, subdomain=meta.subdomain, encoding=meta.encoding,
                             retained=meta.clinical_domain != 'DEMOGRAPHY',
                             exclusion_reason='DEMOGRAPHY' if meta.clinical_domain == 'DEMOGRAPHY' else '',
                             sigma1=block.sigma, block_weight=scale.weight_applied, construct_weight=weight,
                             robust_scale=divisor, effective_squared_weight=(weight / block.sigma) ** 2,
                             weighted_variance=transformed[name].var(), **loadings.loc[name].to_dict()))
    frame = pd.DataFrame(rows)
    audit.require(set(frame.encoded) == set(panel.encoded) and frame.encoded.is_unique, 'INCOMPLETE_SCALING_AUDIT')
    groups = ['fit', 'scaling_block', 'technical_family', 'clinical_domain']
    totals = []
    for scope, columns in [('block', groups[:2]), ('technical_family', groups[:1] + groups[2:3]),
                           ('clinical_domain', groups[:1] + groups[3:]),
                           ('block_by_family_and_domain', groups)]:
        for key, part in frame.groupby(columns):
            # A domain can span blocks. Its block-scale parameters remain in the
            # intersection rows when no single scale applies.
            one_block = part.scaling_block.nunique() == 1
            totals.append(dict(zip(columns, key), scope=scope, n_sources=part.source.nunique(), n_encoded=len(part),
                               sigma1=part.sigma1.iloc[0] if one_block else None,
                               block_weight=part.block_weight.iloc[0] if one_block else None,
                               **part[['effective_squared_weight', 'weighted_variance',
                                       'pc1_squared_loading', 'pc2_squared_loading']].sum().to_dict()))
    return frame, pd.DataFrame(totals)


def match_communities(reference, candidates, patients, plan):
    """Score every candidate on the full cohort, with a separate global match."""
    eligible = {key: group for key, group in candidates.items() if len(group) >= plan['minimum_candidate_size']}
    audit.require(all(group <= patients for group in [*reference.values(), *candidates.values()]),
                  'COMMUNITY_OUTSIDE_COMPARISON_UNIVERSE')
    global_match, _ = audit.align_communities(reference, candidates)
    rows, decisions = [], {}
    for key, left in sorted(reference.items()):
        local = (min(eligible, key=lambda c: (-audit.jaccard(left, eligible[c]), -len(left & eligible[c]), c))
                 if eligible else None)
        maximum = audit.jaccard(left, eligible[local]) if local is not None else None
        state = 'RECOVERED' if maximum is not None and maximum >= plan['jaccard_threshold'] else 'NOT_RECOVERED'
        reason = 'NO_ELIGIBLE_CANDIDATE' if local is None else ''
        chosen = eligible.get(local, set())
        decisions[key] = dict(decision=state, reason=reason, maximum_jaccard=maximum, local_candidate=local,
                              global_candidate=global_match.get(key), local_global_disagree=local != global_match.get(key),
                              n_eligible_candidates=len(eligible), n_reference=len(left),
                              n_candidate=len(chosen) if local is not None else None,
                              n_intersection=len(left & chosen) if local is not None else None,
                              n_union=len(left | chosen) if local is not None else None,
                              recall=len(left & chosen) / len(left) if local is not None else None,
                              precision=len(left & chosen) / len(chosen) if local is not None else None)
        for candidate, right in sorted(candidates.items()) or [(None, set())]:
            intersection, union = len(left & right), len(left | right)
            rows.append(dict(reference_id=key, candidate_id=candidate, n_universe=len(patients), n_reference=len(left),
                             n_candidate=len(right), n_intersection=intersection if candidate is not None else None,
                             n_union=union if candidate is not None else None,
                             jaccard=intersection / union if candidate is not None else None,
                             recall=intersection / len(left) if candidate is not None else None,
                             precision=intersection / len(right) if right else None, eligible=candidate in eligible,
                             local_maximum=candidate is not None and candidate == local,
                             global_match=candidate is not None and candidate == global_match.get(key),
                             local_global_disagree=decisions[key]['local_global_disagree'],
                             reference_overlap_candidates=sum(bool(left & group) for group in eligible.values()),
                             candidate_overlap_references=sum(bool(right & group) for group in reference.values()),
                             n_eligible_candidates=len(eligible), decision=state, reason=reason))
    return decisions, rows


def overlap_rows(ref, fitted, patients):
    def groups(topology):
        for key, members in sorted(topology.communities.items()):
            yield 'node_union', key, members
        for key, members in sorted(topology.hard.items()):
            yield 'hard', key, members
        yield 'covered', None, topology.covered
        yield 'covered_without_hard', None, topology.covered - set().union(*topology.hard.values())
        yield 'uncovered', None, patients - topology.covered

    return [dict(reference_membership=left_type, reference_id=left_key, n_reference=len(left),
                 candidate_membership=right_type, candidate_id=right_key, n_candidate=len(right),
                 n_overlap=len(left & right), n_universe=len(patients),
                 nonexclusive_node_unions=left_type == 'node_union' or right_type == 'node_union')
            for left_type, left_key, left in groups(ref) for right_type, right_key, right in groups(fitted)]


def fit_ablation(panel, seed):
    try:
        _, space = audit.fit_r0(panel, panel.bundle, seed, retain_transform=True)
        return space, mapper_topology(space, panel)
    except np.linalg.LinAlgError as exc:
        raise audit.NotEstimable('ABLATION_NUMERICAL_PREPROCESSING_FAILURE') from exc
    except ValueError as exc:
        if str(exc).startswith('S3 PCA could not reach'):
            raise audit.NotEstimable('ABLATION_PCA_VARIANCE_TARGET_NOT_REACHED') from exc
        if str(exc).startswith('DBSCAN epsilon is zero'):
            raise audit.NotEstimable('ABLATION_DEGENERATE_MAPPER_DISTANCE') from exc
        raise


def feature_qc(panel):
    return dict(n_source=len(panel.bundle.values.columns), n_encoded=len(panel.encoded),
                n_patients=len(panel.bundle.values),
                feature_set_id=ReconstructionStudy.feature_id(panel.bundle))
