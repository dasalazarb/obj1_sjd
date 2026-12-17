#!/usr/bin/env python3
"""Run the outcome-blind Mapper complete-case analysis on the canonical Full release."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from dataclasses import replace
import numpy as np
import kmapper as km
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from src._internal.studies.graph.stage02.s02_pilot_audit import (
    FullRelease, TABLES, PARQUETS, CANDIDATE, fingerprint, require, support,
    clinical_pilot_panel, verify_cohort, FORBIDDEN, _flag, describe,
)
from src._internal.studies.graph.stage02.s02_resampling import draw_indices
from src._internal.studies.graph.stage02.s02_node_matching import match_nodes
from src._internal.studies.graph.stage02.s02_topology import node_size_stratum
from src._internal.studies.graph.stage02.s02_observed_scaling import training_log_decision
from src.studies.graph._pipeline import monitor_graph, stage_outputs, write_json

NAME = Path(__file__).stem
RELEASE = ROOT / "outputs/tables/studies/graph/02_graph_representation_sensitivity/reconstruction/clinical/full/release"
A = [
    "ext__ocular_schirmer_min",
    "ext__ocular_tbut_min",
    "ext__ocular_oxford_max",
    "ext__ocular_van_bijsterveld_max",
    "ext__salivary_flow_unstimulated",
    "ext__salivary_total_stimulated_flow",
    "lab__igg__value",
    "lab__iga__value",
    "lab__igm__value",
    "lab__complement_c3__value",
    "lab__complement_c4__value",
    "lab__wbc__value",
    "lab__lymphocyte_count__value",
    "lab__anc__value",
    "lab__platelet_count__value",
    "lab__hemoglobin__value",
    "lab__esr__value"
]
BUDGET = {"repeated_subsampling": 200, "classic_bootstrap": 100}
GRID = [(c, o) for c in (6, 8, 10) for o in (.3, .4, .5)]
CENTER = (8, .4)
REVIEW = json.loads(Path(__file__).with_name("configs").joinpath("observed_scaling_review.json").read_text())["sources"]


def inputs(path):
    release = FullRelease(path)
    m = release.manifest
    attempts = release.read(TABLES["attempts"])
    candidate = attempts.loc[attempts.experiment_id.eq(CANDIDATE)]
    require(
        len(candidate) == 1 and CANDIDATE in release.compatibility["node_release"]["scenario_ids"],
        "MISSING_OR_AMBIGUOUS_FULL_CANDIDATE",
    )
    row = candidate.iloc[0]
    require(
        (row.kind, row.representation, row.method, row.panel, row.draw, row.status)
        == ("values", "R0", "I0", "COMMON", 0, "PASS")
        and row.feature_set_id == m["feature_set_id"],
        "FULL_CANDIDATE_CONTRACT_MISMATCH",
    )
    require(
        fingerprint(
            m["run_id"],
            m["cohort_id"],
            "values",
            {"representation": "R0", "method": "I0", "panel": "COMMON", "draw": 0},
            row.feature_set_id,
        )[:24]
        == CANDIDATE,
        "CANDIDATE_FINGERPRINT_MISMATCH",
    )
    features = release.read(TABLES["features"], dtype={"levels": "string", "encoded": "string"})
    panel = features.loc[features.panel.eq("COMMON")].set_index("feature")
    panel = panel.loc[_flag(panel.eligible, "COMMON eligible")].sort_index()
    encoded = [name for entry in panel.encoded for name in entry.split("|")]
    require(
        panel.index.is_unique
        and panel.feature_set_id.eq(row.feature_set_id).all()
        and len(set(encoded)) == len(encoded)
        and len(panel) > 1
        and not any(FORBIDDEN.search(k) for k in [*panel.index, *encoded]),
        "INVALID_COMMON_PANEL",
    )
    mask = release.read(PARQUETS["observed"])
    mask = mask.loc[mask.feature.isin(panel.index)]
    matrices = [
        mask.pivot(index="patient_id", columns="feature", values=k)
        for k in ("observed", "applicability", "collection_opportunity", "missing_reason")
    ]
    obs = support.Observation(features, {}, *matrices)
    require(
        obs.observed.shape == (m["n_patients"], len(panel)) and obs.observed.notna().all().all(),
        "INCOMPLETE_COMMON_MASK",
    )
    _, selection = support.baseline_reassignment(release, obs.observed.index)
    ref = SimpleNamespace(row=row)
    log = support.Results()
    frozen = support.frozen_panel(release, obs, ref, panel, encoded, selection, log)
    # Preserve source metadata for the clinical panel.
    metadata = frozen.bundle.metadata.copy()
    for key in ("valid_lower", "valid_upper"):
        if key in panel:
            metadata[key] = panel[key]
    require(metadata.construct.notna().all(), "MISSING_CONSTRUCT_LINEAGE")
    frozen = replace(frozen, bundle=replace(frozen.bundle, metadata=metadata))
    ids = frozen.bundle.values.index
    verify_cohort(ids, m, row)
    return release, clinical_pilot_panel(frozen)[0]


def geometry(x, logs):
    x = x.copy()
    for j in logs:
        v = x[:, j]
        if pd.Series(v).skew() > 2:
            _, u, _ = training_log_decision("continuous", v, True, logs[j])
            if u is not None:
                x[:, j] = np.log1p(v / u)
    lo, mid, hi = np.percentile(x, [25, 50, 75], axis=0)
    scale = hi - lo
    scale = np.where(scale > 0, scale, x.std(axis=0))
    z = PCA(5, svd_solver="full").fit_transform((x-mid)/np.where(scale > 0, scale, 1))
    if np.linalg.matrix_rank(z) < 5:
        raise ValueError("Insufficient PCA rank")
    return z


def mapper(z, ids, grid):
    d = squareform(pdist(z))
    eps = np.percentile(np.partition(d, 4, axis=1)[:, 4], 65)
    if eps <= 0:
        raise ValueError("Degenerate fourth-neighbor distance")
    maps = {}
    for c, o in grid:
        graph = km.KeplerMapper(verbose=0).map(
            z[:, :2], d, precomputed=True, cover=km.Cover(n_cubes=c, perc_overlap=o),
            clusterer=DBSCAN(eps=eps, min_samples=3, metric="precomputed"))
        maps[c, o] = {k: set(ids[v]) for k, v in graph["nodes"].items() if len(v) >= 3}
    return maps, eps


def evaluate(x, logs, seed, perm):
    rng = np.random.default_rng(seed)
    ids = np.arange(len(x))
    maps, eps = mapper(geometry(x, logs), ids, [CENTER] if perm else GRID)
    ref = maps[CENTER]
    settings = dict(match_jaccard=.5, minimum_match_patients=3)
    grid = {key: match_nodes(ref, m, set(ids), settings)[0] for key, m in maps.items()}
    rows = []
    for method, count in BUDGET.items():
        scores = {k: [] for k in ref}
        for _ in range(count if ref else 0):
            draw = draw_indices(len(x), .8, int(rng.integers(2**31)), method)
            unique, first = np.unique(draw, return_index=True)
            z = geometry(x[draw], logs)[first]
            candidates = mapper(z, unique, [CENTER])[0][CENTER]
            matches = match_nodes(ref, candidates, set(unique), settings)[0]
            for k, r in matches.items():
                scores[k].append(r["jaccard"])
        for k, s in scores.items():
            size = len(ref[k])
            row = dict(node=k, size=size, stratum=node_size_stratum(size), method=method,
                       permutation=perm, requested=count, evaluable=len(s), epsilon=eps,
                       recovery=np.mean(np.array(s)>=.5) if s else np.nan,
                       mean_j=np.mean(s) if s else np.nan)
            if not perm:
                vals = {f"J_{c}_{o}": m[k]["jaccard"] for (c,o), m in grid.items()}
                row.update(vals, appearances=sum(v>=.5 for v in vals.values()))
            rows.append(row)
    return rows, ref


def decide(real, nulls):
    for r in real:
        maxima = [max((q["mean_j"] for q in nulls if q["method"] == r["method"]
                       and q["stratum"] == r["stratum"] and q["permutation"] == p
                       and q["evaluable"] >= 20), default=np.nan) for p in range(1, 6)]
        r["null_max"] = np.max(maxima)
        if r["size"] < 10 or r["appearances"] < 7:
            status = "STOP"
        elif r["evaluable"] < 20:
            status = "INCONCLUSIVE"
        elif r["recovery"] < .8:
            status = "STOP"
        elif not np.isfinite(r["null_max"]):
            status = "INCONCLUSIVE"
        else:
            status = "GO" if r["mean_j"] > r["null_max"] else "STOP"
        r["compatible"] = status
        r["strict"] = "STOP" if r["evaluable"] >= 20 and r["mean_j"] < .75 else status
    for r in real:
        for key in ("compatible", "strict"):
            states = {q[key] for q in real if q["node"] == r["node"]}
            r["node_"+key] = "STOP" if "STOP" in states else "INCONCLUSIVE" if "INCONCLUSIVE" in states else "GO"
    states = {r["node_compatible"] for r in real}
    return "GO" if "GO" in states else "INCONCLUSIVE" if "INCONCLUSIVE" in states else "STOP"


def matrix(frame, meta):
    blocks, logs = [], {}
    for name, series in frame.items():
        if meta.loc[name, "kind"] == "nominal":
            blocks.extend(pd.get_dummies(pd.Categorical(series, categories=meta.loc[name, "encoding"]), dtype=float).to_numpy().T)
        else:
            if REVIEW.get(name, {}).get("decision") == "OBSERVED_LOG_APPROVED" and meta.loc[name, "kind"] in {"continuous", "quantized"}:
                logs[len(blocks)] = REVIEW[name]
            blocks.append(pd.to_numeric(series, errors="raise").to_numpy(dtype=float))
    x = np.column_stack(blocks)
    require(np.isfinite(x).all(), "INVALID_OBSERVED_VALUES")
    return x, logs


def controls(release, panel):
    from src.studies.graph._pipeline import load_pipeline
    from src._internal.studies.graph.stage03.s03_topology import clinical_snapshot
    import pyarrow.parquet as pq
    validation = dict(load_pipeline()["validation"], compare_populations=True)
    raw = release.read("02_graph_baseline_raw.csv", dtype={"clinical_episode_id": "string"})
    keys = ["patient_id", "clinical_episode_id"]
    fields = ["essdai__total", "esspri__total", validation["pop_column"]]
    names = pq.read_schema(release.effective).names
    wanted = keys + ["clinical_anchor_date", "clinical_visit", "is_clinical_baseline"]
    wanted += [s for s in names if any(s.startswith(f) for f in fields) or "protocol" in s.lower()]
    master = pd.read_parquet(release.effective, columns=list(dict.fromkeys(s for s in wanted if s in names)))
    master[keys] = master[keys].astype("string")
    raw[keys] = raw[keys].astype("string")
    base = raw[keys + ["clinical_anchor_date"]]
    snap = clinical_snapshot(master, base, validation).reindex(columns=fields)
    stats = raw.set_index("patient_id")[["demo__age_at_baseline", "demo__sex"]].join(snap)
    stats["baseline_year"] = pd.to_datetime(base.set_index("patient_id").clinical_anchor_date, utc=True).dt.year
    for s in master:
        if "protocol" in s.lower() and master[s].astype(str).isin(["ONCE","QUINCE"]).any():
            stats["protocol"] = base.merge(master[keys+[s]], how="left", on=keys, validate="1:1").set_index("patient_id")[s]
            break
    immune = panel.bundle.metadata.query("domain == 'IMMUNOLOGY'").index
    if len(immune):
        stats["immune_gap"] = panel.bundle.observed[immune].mean(axis=1).lt(.5).astype(int)
    return stats.reindex(panel.bundle.values.index)


def summarize(stats, label, group, selected):
    out = []
    for k, s in stats.loc[selected].items():
        row = dict(panel=label, group=group, variable=k, n=len(s), observed=s.count())
        if k.startswith("ess") or k in ("demo__age_at_baseline", "baseline_year"):
            row["median"] = pd.to_numeric(s, errors="coerce").median()
        else:
            row["counts"] = str(s.dropna().value_counts().to_dict())
        out.append(row)
    return out


@monitor_graph("02")
def run(cfg):
    release, panel = inputs(RELEASE)
    b = panel.bundle
    observed = b.observed.reindex_like(b.values)
    require(observed.notna().all().all(), "INCOMPLETE_MASK")
    stats = controls(release, panel)
    summaries, nodes, nulls, contrasts, members, groups = [], [], [], [], [], {}
    sources = {"A": A.copy(), "B": list(observed.columns[observed.mean() >= .95])}
    for label, cols in sources.items():
        if label == "A" and not set(cols).issubset(b.values.columns):
            raise ValueError(f"Verify panel A sources before analysis: {sorted(set(cols)-set(b.values))}")
        require(len(cols) >= 5, "Insufficient panel sources")
        keep = observed[cols].all(axis=1)
        frame = b.values.loc[keep, cols]
        require(frame.notna().all().all(), "VALUE_MASK_MISMATCH")
        print(label, len(frame), "patients", len(cols), "sources", flush=True)
        for group, sel in [("included", keep), ("excluded", ~keep)]:
            contrasts.extend(summarize(stats, label, group, sel))
        seed = int(panel.protocol.seed)
        real, ref = evaluate(*matrix(frame, b.metadata), seed, 0)
        null = []
        for p in range(1, 6):
            print(label, "null", p, "/ 5", flush=True)
            rng = np.random.default_rng(seed+p)
            shuffled = pd.DataFrame({k: rng.permutation(frame[k].to_numpy()) for k in cols})
            rows, _ = evaluate(*matrix(shuffled, b.metadata), seed+100+p, p)
            null.extend(rows)
        verdict = decide(real, null)
        positions = np.flatnonzero(keep)
        for k, idx in ref.items():
            selected = np.zeros(len(stats), dtype=bool)
            selected[positions[sorted(idx)]] = True
            members.extend(dict(panel=label, node=k, patient_id=i) for i in stats.index[selected])
            for r in real:
                if r["node"] != k:
                    continue
                for field in ("demo__sex", "demo__age_at_baseline"):
                    v = stats.loc[keep, field].dropna()
                    y = v.index.isin(stats.index[selected])
                    if field == "demo__sex":
                        if v.nunique() != 2:
                            continue
                        v = pd.factorize(v)[0]
                    if 0 < y.sum() < len(y):
                        auc = roc_auc_score(y, np.asarray(v, float))
                        r[field+"_auc_oriented"] = max(auc, 1-auc)
                if r["node_compatible"] == "GO":
                    groups.setdefault((label, "central"), {})[k] = set(np.flatnonzero(selected))
        summaries.append(dict(panel=label, patients=len(frame), excluded=len(stats)-len(frame),
                              sources=len(cols), nodes=len(ref), decision=verdict))
        nodes.extend(dict(panel=label, **r) for r in real)
        nulls.extend(dict(panel=label, **r) for r in null)
    profiles, temporal = describe(release, panel, groups) if groups else ([], [])
    tables = dict(summary=summaries, nodes=nodes, nulls=nulls, selection=contrasts,
                  membership=members, clinical=profiles, temporal=temporal)
    dirs = {k: ROOT/"outputs"/k/"studies/graph"/NAME for k in ("tables","qc","reports")}
    with stage_outputs(dirs, lambda k,n: n in {f"{s}.csv" for s in tables} | {"index.html","summary.json","failure.json"},
                       failure=("qc","failure.json"), completion=dirs["qc"]/"summary.json") as stage:
        html = ["<meta charset=utf-8><style>body{font:15px system-ui;margin:3%}td,th{padding:6px}th{background:#ddeeee}</style>",
                "<h1>Complete-case Mapper</h1><p>A primary · B secondary · 0 imputed cells. GO indicates reproducibility only. Clinical profiles compare to the full cohort outside each node.</p>"]
        for key, rows in tables.items():
            df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["status"])
            df.to_csv(stage["tables"]/f"{key}.csv", index=False)
            if key not in ("membership","nulls") and rows:
                html.append(f"<details open><summary>{key}</summary>"+df.round(4).to_html(index=False)+"</details>")
        (stage["reports"]/"index.html").write_text("".join(html))
        write_json(stage["qc"]/"summary.json", dict(sources=sources, seed=seed, budget=BUDGET,
                   results=summaries, cohort=release.manifest["cohort_id"], imputed_cells=0))
    print(pd.DataFrame(summaries).to_string(index=False))
    print("7 tables, 1 report, 1 QC", dirs)
    return {"execution_status": "COMPLETE_WITH_LIMITATIONS" if any(s["decision"]=="INCONCLUSIVE" for s in summaries) else "COMPLETE"}


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run({"_reconstruction": SimpleNamespace(profile="complete_case")})
