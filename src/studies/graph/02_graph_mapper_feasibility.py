#!/usr/bin/env python3
"""Run the outcome-blind Mapper feasibility pilot on the canonical Full release."""

import json
import sys
from html import escape
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src._internal.studies.graph.stage02.s02_pilot_audit import describe, preflight
from src._internal.studies.graph.stage02.s02_pilot_topology import (
    CONFIGS,
    ERRORS,
    evaluate,
    reason,
)
from src._internal.studies.graph.stage02.s02_reconstruction_data import fingerprint
from src.studies.graph._pipeline import (
    digest,
    json_safe,
    monitor_graph,
    stage_outputs,
    write_json,
)

NAME = Path(__file__).stem
OUTPUT = ROOT / "outputs"
RELEASE = (
    OUTPUT / "tables/studies/graph/02_graph_representation_sensitivity/reconstruction/clinical/full/release"
)
FILES = {
    "tables": {"summary.csv", "comparison.csv", "clinical.csv", "temporal.csv"},
    "qc": {"pilot.json", "refits.json", "structure.json", "failure.json"},
    "reports": {"index.html"},
}


def decision(rows):
    statuses = {r["status"] for r in rows}
    for value in ("GO_TOPOLOGY", "GO_LOCAL"):
        if value in statuses:
            return value
    if statuses & {"INCONCLUSIVE", "NOT_ESTIMABLE"}:
        return "INCONCLUSIVE"
    return "STOP_MAPPER_FOR_NOW"


def blocked(rep, status, why):
    return [{"rep": rep, "configuration": name, "status": status, "reason": why} for name in CONFIGS]


def screen(panel, historical, reviews, log, audit, comparisons):
    try:
        from src._internal.studies.graph.stage02.s02_pilot_encoder import gate

        encoder = gate(panel.bundle, panel.protocol.settings, panel.protocol.seed)
    except ERRORS as exc:
        encoder = {
            "status": "NOT_ESTIMABLE",
            "reasons": [
                "PYTORCH_UNAVAILABLE" if isinstance(exc, ImportError) and exc.name == "torch" else reason(exc)
            ],
        }
    log["encoder"] = encoder
    rows, selected = [], {}
    for rep in ("E0", "E1", "E2"):
        if rep == "E2" and encoder["status"] != "PASS":
            rows.extend(blocked(rep, encoder["status"], " | ".join(encoder["reasons"])))
            continue
        try:
            results, groups = evaluate(
                panel, rep, reviews, encoder.get("epochs"), audit, comparisons, historical["baseline"]
            )
            rows.extend(results)
            selected.update(groups)
        except ERRORS as exc:
            rows.extend(blocked(rep, "NOT_ESTIMABLE", reason(exc)))
    return rows, selected


def print_encoder_metrics(encoder):
    """Expose the paired benchmark and gates without changing their decisions."""
    print("\nSELF-ATTENTION GATES")
    if not encoder or not encoder.get("seeds"):
        print("NOT_ESTIMABLE: " + " | ".join((encoder or {}).get("reasons", ["NO_ENCODER_RESULT"])))
        return
    means = pd.DataFrame(encoder["seeds"]).mean(numeric_only=True)
    metrics = [
        ("MAE I0", means.get("mae_i0"), "paired baseline"),
        ("MAE E2", means.get("mae_e2"), "paired candidate"),
        ("MAE relative gain", encoder["mean_gain"], ">= 0.02"),
        ("Accuracy I0", means.get("accuracy_i0"), "paired baseline"),
        ("Accuracy E2", means.get("accuracy_e2"), "paired candidate"),
        ("Accuracy drop", encoder["mean_accuracy_drop"], "<= 0.05"),
        ("Prediction coverage", encoder["mean_coverage"], ">= 0.80"),
        ("K5 Jaccard", encoder["k5_jaccard"], ">= 0.50"),
        ("Availability R2", encoder["mean_r2"], "< 0.25"),
    ]
    for label, value, threshold in metrics:
        number = "N/A" if pd.isna(value) else f"{value:.4f}"
        print(f"{label:<24} {number:>10}   {threshold}")
    print("Encoder:", encoder["status"])


def report(path, log, rows, comparisons, profiles, temporal):
    def table(records, columns=None):
        if not records:
            return "<p>N/A</p>"
        frame = pd.DataFrame(records)
        if columns:
            frame = frame.reindex(columns=columns)
        return frame.to_html(index=False, na_rep="N/A", border=0, float_format=lambda x: f"{x:.4g}")

    measured = [r for r in comparisons if not r["permutation"] and r.get("label") != "EXPLORATORY_SIZE"]
    # Suppress small clinical cells and avoid displaying individual trajectories.
    scores = [
        r
        for r in profiles
        if r["source"] in ("essdai__total", "esspri__total", "pop__status")
        and r["n_observed"] >= 5
        and (r["n_level"] is None or min(r["n_level"], r["n_observed"] - r["n_level"]) >= 5)
    ]
    details = json.dumps(json_safe(log), indent=2, ensure_ascii=False)
    path.write_text(
        f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Mapper feasibility pilot</title>
<style>body{{font:15px system-ui;margin:3%;color:#163446}}table{{border-collapse:collapse;font-size:.9em}}
td,th{{padding:.4em;border-bottom:1px solid #ccd}}th{{text-align:left;background:#dcf1f2}}
pre{{white-space:pre-wrap}}div{{overflow:auto;max-height:60vh}}h2{{margin-top:2em}}</style>
<h1>Mapper feasibility pilot · {escape(log["decision"])}</h1>
<p>Exploratory only. No reference approval, external projection or automatic Full confirmation.</p>
<div>{table(rows, ["rep", "configuration", "status", "reason", "coverage", "fragmentation", "pilot_coverage", "pilot_nodes", "pilot_edges", "epsilon", "delta", "fallback_original_rule"])}</div>
<p>All pilot representations use the same clinical COMMON panel after the approved demographic exclusion.
E0 and E1 share observed scaling when at least one source has a collapsed IQR or material
compression (ratio below 0.90). Historical I0 is audited separately.
I2 uses the installed regularized NMF and categorical residual bootstrap contract.
AUC ≥ 0.70 is an availability warning without causal interpretation.
Contraction requires lower median pair distance and greater mass at observed medians.</p>
<h2>Node and edge support against the permutation maximum</h2>
<p>Five refits per method, at least four evaluable, recovery ≥ 0.80 at Jaccard ≥ 0.50.
Mean Jaccard ≥ 0.75 must exceed the maximum of five comparable nulls.
Edge scores use shared support after distinct endpoint matching.
A topology decision requires more than one shared patient.
Node size must be at least five and at most 80% of patients, with availability AUC below 0.70
and neighboring Jaccard ≥ 0.50. Require two distinct nodes, ≥ 50% coverage,
≤ 50% fragmentation and ≥ 43.4% pilot coverage. Hennig’s threshold is descriptive.
Minimum Monte Carlo resolution is 1/6. No significance or final stability claims.</p>
<div>{table(measured, ["rep", "configuration", "kind", "item", "size", "method", "success", "evaluable", "recovery", "mean", "null_max", "auc", "neighbor_jaccard", "label"])}</div>
<p>Uniform cover. Median directed Hausdorff distance to five 80% subsets is a heuristic inspired by
Carrière et al. (2018). It carries no DBSCAN equivalence or theoretical guarantee.
Empty or giant-node collapse restores the original k-distance rule.</p>
<h2>Clinical description after structural freeze</h2>
<p>{escape(log.get("clinical_status", "N/A"))}. Small cells withheld. Node groups can overlap.
No independent validation. Temporal support uses one record per patient for each event or last observation.
Irregular observation times limit interpretation. No new models fitted.</p>
<div>{table(scores, ["group", "source", "role", "level", "n_observed", "statistic", "estimate", "q25", "q75"])}</div>
<p>Temporal assessments: {len(temporal)}. See the aggregate temporal table for support and authorization.</p>
<h2>Audit and encoder gates</h2><pre>{escape(details)}</pre></html>""",
        encoding="utf-8",
    )


@monitor_graph("02")
def run(cfg, *, release_path=RELEASE, output=OUTPUT):
    dirs = {k: output / k / "studies/graph" / NAME for k in FILES}
    for directory in dirs.values():
        if (
            directory.resolve().is_relative_to(release_path.resolve())
            or release_path.resolve().is_relative_to(directory.resolve())
            or directory.is_symlink()
        ):
            raise ValueError("PILOT_OUTPUT_OVERLAPS_RELEASE")
    log = {
        "execution_status": "COMPLETE_WITH_LIMITATIONS",
        "approved_reference": None,
        "projection_authorized": False,
    }
    audit, comparisons, profiles, temporal = [], [], [], []
    with (
        threadpool_limits(limits=1),
        stage_outputs(
            dirs,
            lambda k, n: n in FILES[k],
            failure=("qc", "failure.json"),
            completion=dirs["qc"] / "pilot.json",
        ) as staging,
    ):
        try:
            release, panel, historical, reviews = preflight(release_path)
        except ERRORS as exc:
            log["preflight"] = reason(exc)
            rows = [r for rep in ("E0", "E1", "E2") for r in blocked(rep, "NOT_ESTIMABLE", reason(exc))]
            release = None
            groups = {}
        else:
            log.update(preflight="PASS", historical=historical)
            rows, groups = screen(panel, historical, reviews, log, audit, comparisons)
        log["decision"] = decision(rows)
        if (
            release is not None
            and digest(release_path / "02_release_manifest.json") != historical["manifest_sha256"]
        ):
            raise ValueError("FULL_MANIFEST_CHANGED")
        freeze = staging["qc"] / "structure.json"
        write_json(
            freeze,
            {
                "decision": log["decision"],
                "rows": rows,
                "membership_digest": fingerprint(
                    [(k, {name: sorted(v) for name, v in nodes.items()}) for k, nodes in groups.items()]
                ),
                "comparison_digest": fingerprint(json_safe(comparisons)),
            },
        )
        log["structure_sha256"] = digest(freeze)
        if release is not None:
            try:
                profiles, temporal = describe(release, panel, groups)
                deltas = [
                    v for r in temporal for k, v in r.items() if k.endswith("_median_delta") and v is not None
                ]
                log["clinical_status"] = (
                    "No qualifying candidate for a temporal hypothesis"
                    if not groups
                    else "Insufficient paired group summaries for a descriptive hypothesis"
                    if not deltas
                    else "ESSDAI or ESSPRI medians differ descriptively. A future hypothesis requires review of lineage and follow-up"
                    if any(deltas)
                    else "No difference in evaluable ESSDAI or ESSPRI medians"
                )
            except ERRORS as exc:
                log["clinical_status"] = "NOT_ESTIMABLE " + reason(exc)
        for name, data in [
            ("summary", rows),
            ("comparison", comparisons),
            ("clinical", profiles),
            ("temporal", temporal),
        ]:
            frame = pd.DataFrame(data) if data else pd.DataFrame(columns=["status", "reason"])
            if name == "summary":
                frame["pilot_decision"] = log["decision"]
            frame.to_csv(staging["tables"] / (name + ".csv"), index=False)
        write_json(staging["qc"] / "refits.json", audit)
        report(staging["reports"] / "index.html", log, rows, comparisons, profiles, temporal)
        write_json(staging["qc"] / "pilot.json", log)
    panel_info = log.get("historical", {}).get("pilot_panel")
    if panel_info:
        print("COMMON clinical panel:", panel_info["n_source_before"], "->", panel_info["n_source_after"],
              "sources; excluded:", ", ".join(panel_info["excluded_sources"]) or "none")
    print_encoder_metrics(log.get("encoder"))
    print(pd.DataFrame(rows)[["rep", "configuration", "status", "reason"]].to_string(index=False))
    print(log["decision"], dirs["reports"] / "index.html")
    return log


if __name__ == "__main__":
    run({"_reconstruction": SimpleNamespace(profile="mapper_pilot")})
