"""Paired Mapper pilot. All matching is on patient sets, never communities."""

import re
from collections import defaultdict
from dataclasses import replace

import numpy as np
from sklearn.metrics import roc_auc_score

from .s02_focused_decision import permute_observed
from .s02_mapper_engine import analyze
from .s02_node_matching import METHODS, canonical, match_edge, match_nodes
from .s02_observed_scaling import ObservedScaler
from .s02_reconstruction import TypedImputer
from .s02_reconstruction_data import NotEstimable, child_seed, encode_completed
from .s02_representations import build_space
from .s02_resampling import collapse_bootstrap, draw_indices
from .s02_topology import node_size_stratum

CONFIGS = ("central", "overlap", "resolution")
ERRORS = (
    ValueError,
    RuntimeError,
    ArithmeticError,
    np.linalg.LinAlgError,
    KeyError,
    ImportError,
    OSError,
    TypeError,
    AttributeError,
)


def reason(exc):
    code = str(exc).split(":")[0]
    return code if re.fullmatch("[A-Z][A-Z_0-9]+", code) else type(exc).__name__


def availability_auc(fractions, members):
    target = np.isin(np.arange(len(fractions)), list(members))
    score = None
    if 0 < target.sum() < len(target) and np.isfinite(fractions).all():
        raw = roc_auc_score(target, fractions)
        score = max(raw, 1 - raw)
    return {"auc": score, "n_in": int(target.sum()), "n_out": int((~target).sum())}


def permute(bundle, seed):
    meta = bundle.metadata
    if meta.construct.is_unique and meta.encoded.map(len).eq(1).all():
        return permute_observed(bundle, seed)
    # Move the raw typed source before one-hot expansion. For a multi-source
    # construct move entire rows within each identical observation pattern.
    values = bundle.values.copy()
    rng = np.random.default_rng(seed)
    for _, block in meta.groupby("construct", sort=False):
        columns = block.index
        mask = bundle.observed[columns]
        for pattern in mask.drop_duplicates().to_numpy():
            rows = mask.index[(mask == pattern).all(axis=1)]
            order = rng.permutation(rows)
            for name in columns[pattern]:
                values.loc[rows, name] = bundle.values.loc[order, name].array
    return replace(bundle, values=values)


def plan(n, seed):
    for method in METHODS:
        for i in range(5):
            key = child_seed(seed, method, i)
            yield method, i, key, draw_indices(n, 0.8, key, method)


def training_bundle(bundle, draw):
    # Keep original group IDs separately for the imputer's inner validation.
    return replace(
        bundle,
        **{
            k: getattr(bundle, k).iloc[draw].reset_index(drop=True)
            for k in ("values", "applicability", "opportunity", "reasons")
        },
    )


def fit_space(panel, rep, seed, groups, reviews, epochs):
    bundle = panel.bundle
    if rep == "E2":
        from .s02_pilot_encoder import embedding_space

        return embedding_space(bundle, seed, epochs)
    settings = panel.protocol.settings
    scaler = None
    if reviews is not None:
        scaler = ObservedScaler.fit(bundle, settings, reviews)
        if scaler.pending or set(scaler.columns) != set(panel.encoded):
            raise NotEstimable("INCOMPATIBLE_OBSERVED_SCALER")
    # ReconstructionStudy.fit uses TypedImputer with patient groups. Keep
    # I2's native categorical ABB and forbid fallback on failed continuous fits.
    method = {"E0": "I0", "E1": "I2"}[rep]
    imputer = TypedImputer(method, settings, seed, groups).fit(bundle)
    if method == "I2" and imputer.low_rank is None:
        raise NotEstimable("LOW_RANK_NOT_ESTIMABLE")
    result = imputer.transform(bundle)
    encoded = encode_completed(bundle, result.values, panel.encoded)
    if not np.isfinite(encoded.to_numpy()).all():
        raise NotEstimable("INCOMPLETE_COMMON_RECONSTRUCTION")
    return build_space(
        "R0",
        encoded,
        panel.families,
        dict(panel.config, random_seed=seed),
        panel.registry,
        panel.registry,
        result.values,
        {},
        {},
        observed_scaler=scaler,
    )


def hausdorff(distance, seed):
    # Directed sample -> subset. Heuristic inspired by Carrière et al. (2018).
    return [
        float(distance[:, draw].min(axis=1).max())
        for method, _, _, draw in plan(len(distance), seed)
        if method == METHODS[0]
    ]


def map_draw(space, positions, config, seed):
    if not np.isfinite(space.lens).all() or np.any(np.ptp(space.lens, axis=0) == 0):
        raise NotEstimable("DEGENERATE_LENS")
    radii = hausdorff(space.distance, seed)
    delta = float(np.median(radii))
    maps = {}
    for name in CONFIGS:
        mapper = dict(
            config["mapper"],
            perc_overlap=0.35 if name == "overlap" else 0.40,
            n_cubes=config["mapper"]["n_cubes"] + int(name == "resolution"),
        )
        params = dict(config, mapper=mapper)

        def run(eps, params=params):
            return analyze(space, params, lens=space.lens, audit=True, epsilon=eps)

        mapped = run(delta) if delta > 0 else None
        collapsed = (
            not mapped
            or not mapped["nodes"]
            or max(map(len, mapped["nodes"].values())) > 0.8 * len(positions)
        )
        if collapsed:
            # Original k-distance rule in the current, refitted coordinate units.
            mapped = run(None)
        nodes = {k: set(positions[list(s)]) for k, s in mapped["nodes"].items()}
        occupied = [len(c["indices"]) for c in mapped["cubes"].values()]
        info = {
            "configuration": name,
            "n_cubes": mapper["n_cubes"],
            "overlap": mapper["perc_overlap"],
            "n": len(positions),
            "nodes": len(nodes),
            "edges": mapped["nerve"].number_of_edges(),
            "coverage": len(set().union(*nodes.values())) / len(positions),
            "fragmentation": len(mapped["components"]) / len(nodes) if nodes else 1.0,
            "delta": delta,
            "hausdorff": radii,
            "fallback_original_rule": collapsed,
            "epsilon": mapped["epsilon"],
            "occupied": occupied,
            "empty_cubes": mapper["n_cubes"] ** 2 - len(occupied),
            "lens_ties": len(positions) - len(np.unique(space.lens, axis=0)),
            "assignment_ties": int(mapped["ties"].sum()),
        }
        maps[name] = (nodes, canonical(mapped["nerve"].edges()), info)
    return maps


def matches(reference, candidate, sampled, settings):
    nodes, edges, _ = reference
    other, links, _ = candidate
    scores, choices = match_nodes(nodes, other, sampled, settings)
    for name, row in scores.items():
        yield name, row["jaccard"]
    for a, b in sorted(edges):
        shared = nodes[a] & nodes[b] & sampled
        if shared and a in scores and b in scores:
            row, _ = match_edge(a, b, shared, other, links, scores, choices)
            # Lost or merged endpoints count as zero. A new intersection
            # alone cannot recover the original edge support.
            yield (a, b), row["support_jaccard"] if row["recovered"] else 0.0


def summarize(scores, success):
    return {
        "requested": 5,
        "success": success,
        "evaluable": len(scores),
        "recovery": sum(x >= 0.50 for x in scores) / len(scores) if scores else None,
        "mean": float(np.mean(scores)) if scores else None,
    }


def pilot_gate(stats, maximum):
    if stats["success"] != 5 or stats["evaluable"] < 4 or maximum is None:
        return "INCONCLUSIVE"
    if stats["recovery"] < 0.8 or stats["mean"] < 0.75 or stats["mean"] <= maximum:
        return "FAIL"
    return "PASS"


def experiment(panel, rep, reviews, epochs, permutation, audit):
    seed = panel.protocol.seed
    n = len(panel.bundle.values)
    if permutation:
        panel = replace(panel, bundle=permute(panel.bundle, child_seed(seed, "null", permutation)))

    def compute(method, i, key, draw):
        context = {"rep": rep, "permutation": permutation, "method": method, "replicate": i, "seed": key}
        try:
            train = training_bundle(panel.bundle, draw)
            space = fit_space(replace(panel, bundle=train), rep, key, draw, reviews, epochs)
            if method == "classic_bootstrap":
                space, draw = collapse_bootstrap(space, draw)
            result = map_draw(space, draw, panel.config, child_seed(key, "delta"))
            audit.extend(dict(context, **data, status="PASS") for _, _, data in result.values())
            return result
        except ERRORS as exc:
            audit.append(dict(context, status="NOT_ESTIMABLE", reason=reason(exc)))
            return None

    reference = compute("reference", 0, seed, np.arange(n))
    if reference is None:
        return {}, [], set(METHODS)
    scores, success = defaultdict(list), defaultdict(int)
    for method, i, key, draw in plan(n, seed):
        candidate = compute(method, i, key, draw)
        if candidate is None:
            continue
        success[method] += 1
        for config, base in reference.items():
            for item, score in matches(base, candidate[config], set(draw), panel.protocol.settings):
                scores[config, item, method].append(score)
    rows = []
    for config, (nodes, edges, _) in reference.items():
        for item in [*nodes, *sorted(edges)]:
            edge = isinstance(item, tuple)
            size = len(nodes[item[0]] & nodes[item[1]]) if edge else len(nodes[item])
            for method in METHODS:
                rows.append(
                    dict(
                        rep=rep,
                        configuration=config,
                        permutation=permutation,
                        method=method,
                        kind="edge" if edge else "node",
                        item="|".join(item) if edge else item,
                        size=size,
                        stratum=node_size_stratum(size),
                        **summarize(scores[config, item, method], success[method]),
                    )
                )
    return reference, rows, {m for m in METHODS if success[m] != 5}


def null_maxima(rows, failures):
    by_stratum = defaultdict(dict)
    for r in rows:
        if r["method"] in failures or r["evaluable"] < 4 or r["success"] != 5:
            continue
        values = by_stratum[r["kind"], r["method"], r["stratum"]]
        p = r["permutation"]
        values[p] = max(r["mean"], values.get(p, 0.0))
    return {k: max(v.values()) for k, v in by_stratum.items() if set(v) == set(range(1, 6))}


def evaluate(panel, rep, reviews, epochs, audit, comparisons, baseline):
    reference, real, _ = experiment(panel, rep, reviews, epochs, 0, audit)
    if not reference:
        raise NotEstimable(audit[-1]["reason"])
    null, failed = [], set()
    for p in range(1, 6):
        _, rows, failures = experiment(panel, rep, reviews, epochs, p, audit)
        null.extend(rows)
        failed.update(failures)
    maxima = null_maxima(null, failed)
    fractions = panel.bundle.observed.mean(axis=1).to_numpy()
    summaries, selected = [], {}
    for config, (nodes, edges, info) in reference.items():
        statuses = defaultdict(list)
        neighbors = [v[0] for k, v in reference.items() if k != config and "central" in (k, config)]
        passing = {}
        for row in real:
            if row["configuration"] != config:
                continue
            name = row["item"]
            maximum = maxima.get((row["kind"], row["method"], row["stratum"]))
            status = pilot_gate(row, maximum)
            row.update(null_max=maximum, gate=status)
            statuses[name].append(status)
        for name, group in nodes.items():
            auc = availability_auc(fractions, group)
            best = max(
                (len(group & g) / len(group | g) for other in neighbors for g in other.values()), default=0.0
            )
            if len(group) < 5 or len(group) > 0.8 * len(fractions):
                label = "EXPLORATORY_SIZE"
            elif auc["auc"] is None or "INCONCLUSIVE" in statuses[name]:
                label = "INCONCLUSIVE"
            elif auc["auc"] >= 0.70 or best < 0.50 or "FAIL" in statuses[name]:
                label = "FAIL"
            else:
                label = "PILOT_NODE"
                passing[name] = group
            for row in real:
                if row["configuration"] == config and row["item"] == name:
                    row.update(**auc, neighbor_jaccard=best, label=label)
        robust = []
        for a, b in sorted(edges):
            name = a + "|" + b
            ok = (
                a in passing
                and b in passing
                and passing[a] != passing[b]
                and len(passing[a] & passing[b]) > 1
                and statuses[name] == ["PASS", "PASS"]
            )
            if ok:
                robust.append(name)
            for row in real:
                if row["configuration"] == config and row["item"] == name:
                    row["label"] = (
                        "PILOT_EDGE" if ok else "INCONCLUSIVE" if "INCONCLUSIVE" in statuses[name] else "FAIL"
                    )
        coverage = len(set().union(*passing.values())) / len(fractions)
        distinct = len(set(map(frozenset, passing.values())))
        missing = any(
            r.get("label") == "INCONCLUSIVE" and r["kind"] == "node" and r["configuration"] == config
            for r in real
        )
        reasons = [
            why
            for why, reject in (
                ("LOW_COVERAGE", info["coverage"] < 0.5),
                ("FRAGMENTED", info["fragmentation"] > 0.5),
                ("FEWER_THAN_TWO_NODES", distinct < 2),
                ("LOW_PILOT_COVERAGE", coverage < 0.434),
            )
            if reject
        ]
        if not reasons:
            status = "GO_TOPOLOGY" if robust else "GO_LOCAL"
        elif missing and info["coverage"] >= 0.5 and info["fragmentation"] <= 0.5:
            status = "INCONCLUSIVE"
            reasons.append("INCOMPLETE_NODE_EVIDENCE")
        else:
            status = "FAIL"
        if rep == "E0" and baseline != "BASELINE_NO_ARTIFACT_DETECTED":
            status = "CONTROL_ONLY" if baseline == "ARTIFACT_SUSPECTED" else "INCONCLUSIVE"
            reasons.append(baseline)
        if status.startswith("GO"):
            selected[rep, config] = passing
        summaries.append(
            dict(
                rep=rep,
                **info,
                pilot_coverage=coverage,
                pilot_nodes=distinct,
                failed_refits=sum(r["rep"] == rep and r["status"] != "PASS" for r in audit),
                pilot_edges=len(robust),
                status=status,
                reason=" | ".join(reasons),
            )
        )
    comparisons.extend(real + null)
    return summaries, selected
