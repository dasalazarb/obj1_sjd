"""Baseline embedding, Mapper construction and optional homology."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
from src._internal.studies.longitudinal_graph import validation as qc


def fit_visit_embedding(matrix, config, weights=None, indicator_columns=()):
    scaled=RobustScaler().fit_transform(matrix)
    for column in indicator_columns:
        scaled[:, matrix.columns.get_loc(column)] = matrix[column].to_numpy(dtype=float)
    if weights is not None: scaled=scaled*np.asarray(weights,dtype=float)
    cap=config["pca"]["max_components"]
    limit=min(*scaled.shape) if cap is None else min(int(cap),*scaled.shape)
    if limit<2: raise ValueError("PCA requires at least two visits and two features")
    solver="full" if cap is None else "auto"
    probe=PCA(n_components=limit,svd_solver=solver,random_state=config["random_seed"]).fit(scaled)
    hits=np.flatnonzero(np.cumsum(probe.explained_variance_ratio_)>=float(config["pca"]["variance_target"]))
    dimensions=max(2,min(limit,int(hits[0]+1) if len(hits) else limit))
    pca=PCA(n_components=dimensions,svd_solver=solver,random_state=config["random_seed"]); return pca.fit_transform(scaled),pca


def eps_kdist(data,k=4,percentile=65):
    k=max(2,min(int(k),len(data))); distances=NearestNeighbors(n_neighbors=k).fit(data).kneighbors(data)[0][:,-1]
    eps=float(np.percentile(distances,percentile)); return eps if eps>0 else float(np.nextafter(0,1))


def run_mapper(lens, space, config, eps):
    return qc.audited_mapper(lens, space, config, eps, eps_kdist)[0]


def feature_family(feature):
    low=feature.lower()
    if low.startswith("lab__"): return "LAB"
    if low.startswith("pro__"): return "PRO"
    if low.startswith(("sero__", "sero_ohe__")): return "SEROLOGY_CURRENT"
    if low.startswith("ovl__"): return "OVERLAP"
    if low.startswith("ext__"): return "CLINICAL"
    return "OTHER"


def reduce_redundancy(matrix, threshold=.95):
    """Deterministic high-correlation pruning, preferring coverage then simple names."""
    remaining=list(matrix.columns); rows=[]
    coverage=matrix.notna().mean()
    priority=lambda x:(-coverage[x], int(any(t in x.lower() for t in ("percent","estimated"))),x)
    for left in sorted(remaining,key=priority):
        if left not in remaining: continue
        for right in sorted(remaining,key=priority):
            if right==left or right not in remaining or priority(right)<=priority(left): continue
            if left.startswith("sero_ohe__") or right.startswith("sero_ohe__"):
                # Full categorical blocks are dependent by design; never prune against them.
                continue
            pair=matrix[[left,right]].dropna()
            if len(pair)<2: continue
            rho=float(pair.corr(method="spearman").iloc[0,1])
            if np.isfinite(rho) and abs(rho)>=threshold:
                kept,removed=sorted((left,right),key=priority)
                remaining.remove(removed)
                rows.append({"feature_a":left,"feature_b":right,"relationship_type":"high_spearman",
                  "correlation":rho,"action":"remove_redundant","retained_feature":kept,
                  "removed_feature":removed,"reason":f"abs_spearman>={threshold:.2f}; coverage_then_clinical_primacy"})
                if removed==left: break
    columns=["feature_a","feature_b","relationship_type","correlation","action","retained_feature","removed_feature","reason"]
    return remaining,pd.DataFrame(rows,columns=columns)
