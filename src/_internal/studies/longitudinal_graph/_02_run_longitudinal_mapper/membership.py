"""Mapper branches, communities and patient membership."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def node_support_table(graph, visits, minimum_patients):
    rows=[]
    for node,members in sorted(graph["nodes"].items()):
        patients=visits.iloc[sorted(members)].patient_id.astype(str); counts=patients.value_counts()
        rows.append({"node_id":node,"n_member_visits":len(members),"n_unique_patients":patients.nunique(),
          "max_visits_from_single_patient":int(counts.max()),"max_patient_fraction":float(counts.max()/len(members)),
          "supported":bool(patients.nunique()>=minimum_patients)})
    return pd.DataFrame(rows)


def build_macrostates(graph, visits, supported_nodes, minimum_macrostate_patients):
    retained={n:graph["nodes"][n] for n in supported_nodes}; nerve=nx.Graph(); nerve.add_nodes_from(retained); edge_rows=[]
    for left in sorted(retained):
      for right in sorted(retained):
        if left>=right or right not in graph["links"].get(left,[]): continue
        lv,rv=retained[left],retained[right]; lp=set(visits.iloc[list(lv)].patient_id); rp=set(visits.iloc[list(rv)].patient_id)
        sv=len(lv&rv); sp=len(lp&rp); vj=sv/len(lv|rv); pj=sp/len(lp|rp)
        nerve.add_edge(left,right,weight=pj); edge_rows.append({"from_node":left,"to_node":right,"n_shared_visits":sv,"n_shared_patients":sp,"visit_jaccard":vj,"patient_jaccard":pj})
    communities=list(nx.community.greedy_modularity_communities(nerve,weight="weight")) if nerve.number_of_edges() else [{n} for n in nerve]
    communities.sort(key=lambda c:(-len(set().union(*(set(visits.iloc[list(retained[n])].patient_id) for n in c))),min(c)))
    mapping={node:i for i,c in enumerate(communities) for node in c}; summaries=[]
    for i,c in enumerate(communities):
        members=set().union(*(retained[n] for n in c)); patients=set(visits.iloc[list(members)].patient_id)
        summaries.append({"macrostate_id":i,"n_nodes":len(c),"n_visits":len(members),"n_unique_patients":len(patients),"macrostate_supported":len(patients)>=minimum_macrostate_patients})
    return (mapping,pd.DataFrame(summaries,columns=["macrostate_id","n_nodes","n_visits","n_unique_patients","macrostate_supported"]),
            pd.DataFrame(edge_rows,columns=["from_node","to_node","n_shared_visits","n_shared_patients","visit_jaccard","patient_jaccard"]),nerve)


def normalized_memberships(graph, visits, node_to_macrostate, macro_summary):
    supported=set(macro_summary.loc[macro_summary.macrostate_supported,"macrostate_id"]); rows=[]
    for i,visit in visits.reset_index(drop=True).iterrows():
        all_nodes=sorted(n for n,m in graph["nodes"].items() if i in m)
        nodes=sorted(n for n,m in graph["nodes"].items() if i in m and node_to_macrostate.get(n) in supported)
        coverage={"mapper_graph_covered":bool(all_nodes),
                  "in_unsupported_macrostate":any(n in node_to_macrostate and node_to_macrostate[n] not in supported for n in all_nodes)}
        if not nodes: rows.append({"patient_id":visit.patient_id,"clinical_episode_id":visit.clinical_episode_id,"mapper_covered":False,"hard_macrostate":pd.NA,"macrostate_membership_tie":False,**coverage}); continue
        node_weight=1/len(nodes); macro={}
        for node in nodes: macro[node_to_macrostate[node]]=macro.get(node_to_macrostate[node],0)+node_weight
        maximum=max(macro.values()); winners=[g for g,w in macro.items() if np.isclose(w,maximum,atol=1e-12,rtol=0)]
        base={"patient_id":visit.patient_id,"clinical_episode_id":visit.clinical_episode_id,"mapper_covered":True,
              "hard_macrostate":winners[0] if len(winners)==1 else pd.NA,"macrostate_membership_tie":len(winners)>1,**coverage}
        for node in nodes: base[f"node_weight__{node}"]=node_weight
        for group,weight in macro.items(): base[f"macrostate_weight__{group}"]=weight
        rows.append(base)
    return pd.DataFrame(rows)


def coverage_summary(membership):
    """Graph coverage and supported assignments have separate, explicit denominators.

    Percentages are on the 0--100 scale, relative to all input visits/patients.
    ``mapper_covered`` retains its supported-macrostate meaning for Script 03.
    """
    covered=membership.mapper_graph_covered.astype(bool)
    hard=membership.hard_macrostate.notna()
    ties=membership.macrostate_membership_tie.astype(bool)
    other=covered & ~hard & ~ties
    if not ((hard | ties) <= covered).all() or (hard & ties).any():
        raise AssertionError("Assignments must partition covered visits")
    result={"n_visits":len(membership),"n_patients":int(membership.patient_id.nunique())}
    for stem,mask in (("mapper_covered",covered),("hard_assigned",hard)):
        result[f"n_{stem}_visits"]=int(mask.sum())
        result[f"pct_{stem}_visits"]=100*mask.mean() if len(mask) else 0.0
        result[f"n_{stem}_patients"]=int(membership.loc[mask,"patient_id"].nunique())
        result[f"pct_{stem}_patients"]=100*result[f"n_{stem}_patients"]/max(result["n_patients"],1)
    for stem,mask in (("membership_ties",ties),("uncovered_visits",~covered),
                      ("covered_without_supported_hard_assignment",other)):
        result[f"n_{stem}"]=int(mask.sum())
        result[f"pct_{stem}"]=100*mask.mean() if len(mask) else 0.0
    supported=membership.mapper_covered.astype(bool)
    result["n_supported_macrostate_covered_visits"]=int(supported.sum())
    unsupported=membership.in_unsupported_macrostate.astype(bool)
    result["n_visits_in_unsupported_macrostates"]=int(unsupported.sum())
    result["n_patients_in_unsupported_macrostates"]=int(membership.loc[unsupported,"patient_id"].nunique())
    assert result["n_mapper_covered_visits"]+result["n_uncovered_visits"]==len(membership)
    assert result["n_hard_assigned_visits"]+result["n_membership_ties"]+int(other.sum())==int(covered.sum())
    return result
