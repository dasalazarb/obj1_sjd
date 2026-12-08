"""Fit and compare longitudinal Mapper scenarios."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from src._internal.studies.longitudinal_graph import validation as qc
from ..validation import KEYS
from .geometry import eps_kdist, feature_family, fit_visit_embedding, run_mapper
from .membership import (
    build_macrostates,
    coverage_summary,
    node_support_table,
    normalized_memberships,
)


def sensitivity_features(features, excluded_feature):
    """Drop only the nominated feature from the fixed post-pruning feature set."""
    return [f for f in features if f != excluded_feature]


def run_mapper_scenario(state, features, config, *, family_balance, scenario_name, patient_weighted=False, feature_weights=None, indicator_columns=()):
    """Run the complete time-blind pipeline; lens is always (PC1, PC2)."""
    qc.validate_keys(state, "visit state")
    counts=pd.Series([feature_family(f) for f in features]).value_counts()
    weights=[1/math.sqrt(counts[feature_family(f)]) for f in features] if family_balance else None
    if feature_weights is not None:
        weights = [feature_weights[f] for f in features]
        if not np.isfinite(weights).all() or np.any(np.asarray(weights) <= 0): raise ValueError("Invalid feature weights")
    if patient_weighted and indicator_columns: raise ValueError("Patient weighted OHE is not prespecified")
    if patient_weighted:
        # Candidate bootstrap copies keep ORIGINAL patient IDs for support, but
        # every sampled patient draw contributes one unit of fitting mass.
        embedding,pca=qc.weighted_embedding(state[features],config,weights,state.get("fit_patient_id", state.patient_id))
    else:
        embedding,pca=fit_visit_embedding(state[features],config,weights,indicator_columns)
    eps=eps_kdist(embedding,config["mapper"]["eps_k_neighbors"],config["mapper"]["eps_percentile"])
    try:
        graph=run_mapper(embedding[:,:2],embedding,config,eps)
    except ValueError as exc:
        if str(exc) != "Mapper produced no nodes": raise
        graph={"nodes":{},"links":{}}
    nodes=node_support_table(graph,state,int(config["mapper"]["minimum_node_patients"]))
    supported=nodes.loc[nodes.supported,"node_id"].tolist() if len(nodes) else []
    if nodes.empty:
        nodes=pd.DataFrame(columns=["node_id","n_member_visits","n_unique_patients","max_visits_from_single_patient","max_patient_fraction","supported"])
    mapping,macros,edges,nerve=build_macrostates(graph,state,supported,int(config["mapper"]["minimum_macrostate_patients"]))
    membership=normalized_memberships(graph,state,mapping,macros)
    variance=float(pca.explained_variance_ratio_.sum())
    summary={"scenario":scenario_name,"status":"completed" if membership.mapper_covered.any() else "no_supported_coverage",
             "family_balance":family_balance,"n_features":len(features),"n_pcs":int(pca.n_components_),
             "cumulative_variance":variance,"pca_variance_target_reached":bool(variance>=float(config["pca"]["variance_target"])),
             "eps":eps,"n_nodes":len(nodes),"n_supported_nodes":len(supported),
             "n_macrostates":len(macros),"n_supported_macrostates":int(macros.macrostate_supported.sum()),
             **coverage_summary(membership)}
    summary["execution_status"]="completed"
    summary["weight_rule"]="equal_patient_mass" if patient_weighted else "equal_visit_mass"
    summary["weight_method"]="equal_weight_per_supported_node"
    _,cover,noise=qc.audited_mapper(embedding[:,:2],embedding,config,eps,eps_kdist,state.patient_id)
    # Use the actual returned graph for support counts (including test-injected zero-node runs).
    for row in cover.index:
        prefix=f"cube{cover.loc[row,'cube_x']}_{cover.loc[row,'cube_y']}_cluster"
        cover.loc[row,"n_supported_nodes"]=sum(n.startswith(prefix) for n in supported)
    result={"features":list(features),"embedding":embedding,"pca":pca,"eps":eps,"graph":graph,
            "node_table":nodes,"macrostate_table":macros,"visit_membership":membership,
            "topological_edges":edges,"node_to_macrostate":mapping,"nerve":nerve,"summary":summary,
            "cover_qc":cover,"noise_qc":pd.concat([state[KEYS].reset_index(drop=True),noise],axis=1)}
    return qc.topology_identity(result)


def macrostate_sets(scenario):
    """Use all visits in the macrostate's nodes, including ambiguous memberships."""
    membership=scenario["visit_membership"]
    sets={}
    for macro in scenario["macrostate_table"].macrostate_id:
        indices=set().union(*(members for node,members in scenario["graph"]["nodes"].items()
                             if scenario["node_to_macrostate"].get(node)==macro))
        visits=membership.iloc[sorted(indices)]
        sets[macro]=(set(map(tuple,visits[KEYS].to_numpy())),set(visits.patient_id))
    return sets


def jaccard(left,right):
    return len(left & right)/len(left | right) if left | right else 0.0


def compare_mapper_scenarios(primary, sensitivity):
    """Match each primary macrostate independently by patient, then visit Jaccard.

    Many-to-one matches are allowed and exposed so mergers are not hidden.
    ARI uses only non-tied supported hard assignments on common visit keys.
    """
    left_sets,right_sets=macrostate_sets(primary),macrostate_sets(sensitivity)
    rows=[]
    for left,(lv,lp) in left_sets.items():
        matches=[(jaccard(lp,rp),jaccard(lv,rv),right) for right,(rv,rp) in right_sets.items()]
        match=max(matches,key=lambda x:(x[0],x[1],-int(x[2]))) if matches else None
        if match is None or match[0]==0:
            right=None; rv,rp=set(),set(); pj=vj=0.0
        else:
            pj,vj,right=match; rv,rp=right_sets[right]
        rows.append({"s3_macrostate_id":left,"matched_s2_macrostate_id":right,
                     "s3_n_visits":len(lv),"s2_n_visits":len(rv),"s3_n_patients":len(lp),"s2_n_patients":len(rp),
                     "visit_jaccard":vj,"patient_jaccard":pj})
    columns=["s3_macrostate_id","matched_s2_macrostate_id","s3_n_visits","s2_n_visits","s3_n_patients","s2_n_patients","visit_jaccard","patient_jaccard"]
    matching=pd.DataFrame(rows,columns=columns)
    def hard(scenario):
        frame=scenario["visit_membership"]
        return frame.loc[frame.hard_macrostate.notna() & ~frame.macrostate_membership_tie,KEYS+["hard_macrostate"]]
    common_visits=hard(primary).merge(hard(sensitivity),on=KEYS,validate="one_to_one",suffixes=("_primary","_sensitivity"))
    enough=len(common_visits)>=2
    ari=float(adjusted_rand_score(common_visits.hard_macrostate_primary.astype(int),common_visits.hard_macrostate_sensitivity.astype(int))) if enough else None
    supported_ids=set(primary["macrostate_table"].loc[primary["macrostate_table"].macrostate_supported,"macrostate_id"])
    supported_matches=matching.loc[matching.s3_macrostate_id.isin(supported_ids)]
    ps=primary["summary"]; ss=sensitivity["summary"]
    summary={"ari":ari,"ari_status":"requires_sample_size_review" if enough else "insufficient_comparable_visits",
             "n_visits_compared":len(common_visits),"n_patients_compared":int(common_visits.patient_id.nunique()),
             "pct_primary_visits_compared":100*len(common_visits)/max(ps["n_visits"],1),
             "n_primary_labels_compared":int(common_visits.hard_macrostate_primary.nunique()),
             "n_sensitivity_labels_compared":int(common_visits.hard_macrostate_sensitivity.nunique()),
             "matching_method":"independent_max_patient_jaccard_then_visit_jaccard; many_to_one_allowed",
             "patient_jaccard_summary":{"mean":float(supported_matches.patient_jaccard.mean()) if len(supported_matches) else None,
                                         "min":float(supported_matches.patient_jaccard.min()) if len(supported_matches) else None,
                                         "n_supported_primary_macrostates":len(supported_matches)},
             "patient_jaccard_vs_primary":float(supported_matches.patient_jaccard.mean()) if len(supported_matches) else None,
             "visit_jaccard_vs_primary":float(supported_matches.visit_jaccard.mean()) if len(supported_matches) else None}
    if enough and min(summary["n_primary_labels_compared"],summary["n_sensitivity_labels_compared"])<2:
        summary["ari_status"]="degenerate_single_label_not_stability_evidence"
    summary["n_common_visits"]=len(common_visits)
    summary["n_common_patients"]=int(common_visits.patient_id.nunique())
    for metric in ("patient_jaccard","visit_jaccard"):
        values=supported_matches[metric]
        summary[metric+"_distribution"]={name:float(getattr(values,name)()) if len(values) else None for name in ("min","median","max")}
    positive=matching.loc[matching.patient_jaccard.gt(0)]
    summary["many_to_one_matches"]=int(positive.matched_s2_macrostate_id.duplicated(keep=False).sum())
    summary["unmatched_primary_macrostates"]=int(matching.patient_jaccard.eq(0).sum())
    pair_rows=[]
    for left,(lv,lp) in left_sets.items():
        for right,(rv,rp) in right_sets.items():
            if lp & rp: pair_rows.append({"primary":left,"sensitivity":right,"patient_jaccard":jaccard(lp,rp),"visit_jaccard":jaccard(lv,rv)})
    summary["all_nonzero_correspondences"]=pair_rows
    summary["primary_split_candidates"]=int(sum(sum(row["primary"]==left for row in pair_rows)>1 for left in left_sets))
    summary["sensitivity_merge_candidates"]=int(sum(sum(row["sensitivity"]==right for row in pair_rows)>1 for right in right_sets))
    for prefix,source in (("s3",ps),("s2",ss)):
        for field in ("n_nodes","n_supported_nodes","n_macrostates","n_supported_macrostates"):
            summary[f"{prefix}_{field}"]=source[field]
    return matching,summary
