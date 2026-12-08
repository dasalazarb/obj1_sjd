"""Local-only interactive companion to the protected Step 13 v2 results."""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import pandas as pd

from .observed_patterns_v2_figures import LABELS, COLORS
from .observed_patterns_v2 import validate_pattern_inputs
from src._internal.block_A._15_secondary_trajectories_by_essdai_pattern.secondary_trajectory_analysis import (
    attach_context, fixed_groups, observations, read_table, sha256,
)
from src._internal.block_A._15_secondary_trajectories_by_essdai_pattern.secondary_trajectory_catalog import build_catalog

HTML_NAME = "13_essdai_interactive_trajectories_v2.html"
DATA_NAME = "13_essdai_interactive_data_v2.js"


def make_payload(df, audit, sequence, *, context=None, registry=None, origin="canonical", cutoff=None):
    """Use existing v2 labels and Step 15 observation contracts, never classify."""
    cutoff = cutoff or date.today().isoformat()
    df = df.copy()
    for key in ("patient_id", "clinical_episode_id", "clinical_baseline_episode_id"):
        df[key] = df[key].astype("string")
    eligible = audit.loc[audit.n_distinct_essdai_dates.ge(2)]
    if eligible.empty:
        return dict(origin=origin, threshold=3, cutoff=cutoff, labels=LABELS, colors=COLORS, patients={}, variables={})
    groups = fixed_groups(eligible, 3)
    x = attach_context(df, context)
    specs, catalog = build_catalog(df, registry)
    patients = {}
    for row in groups.itertuples(index=False):
        pid = str(row.patient_id)
        patients[pid] = dict(pattern=row.observed_pattern, n=int(row.n_distinct_essdai_dates),
                             index_source=row.essdai_index_source, pop=row.baseline_pop_official,
                             essdai=[])
    for pid, visits in sequence.groupby("patient_id", sort=False):
        pid = str(pid)
        if pid not in patients:
            continue
        visits = visits.sort_values("time_since_essdai_index_years")
        initial = float(visits["essdai__total"].iloc[0])
        patients[pid]["essdai"] = [
            [float(t), float(v)-initial, float(v)]
            for t, v in zip(visits.time_since_essdai_index_years, visits["essdai__total"])
        ]
        if len(patients[pid]["essdai"]) != patients[pid]["n"]:
            raise ValueError("Report sequence disagrees with protected v2 patient support")
    if any(not p["essdai"] for p in patients.values()):
        raise ValueError("Missing protected ESSDAI sequence")
    variables = {}
    candidate_cols = set(catalog.loc[catalog.status.eq("candidate"), "canonical_column"])
    for col, spec in sorted(specs.items(), key=lambda item: (item[1].domain, item[1].label)):
        if col not in candidate_cols:
            continue
        # Do not display cumulative histories as newly measured trajectories.
        if spec.observation_semantics in ("cumulative_through_episode", "historical_ever"):
            continue
        if spec.type not in ("numeric", "ordinal", "binary"):
            continue
        frame, status, qc, unit = observations(x, groups, spec, cutoff, "essdai_index")
        meta = dict(label=spec.label, domain=spec.domain, unit=unit or "", type=spec.type,
                    status=status, limitation=spec.limitation, date_basis=spec.measurement_date_column,
                    derived=bool(spec.is_essdai_derived), points={}, excluded=sum(
                        int(q["n"]) for q in qc if q["check"].endswith("_excluded")))
        if not frame.empty:
            if status != "plot_ready":
                frame = frame.groupby("patient_id", sort=False).head(1)
            for pid, rows in frame.groupby("patient_id", sort=False):
                rows = rows.sort_values("time")
                meta["points"][str(pid)] = [[float(r.time), float(r.value)] for r in rows.itertuples()]
        variables[spec.variable_id] = meta
    return dict(origin=origin, threshold=3, cutoff=cutoff, labels=LABELS, colors=COLORS,
                patients=patients, variables=variables)


def write_interactive_report(df, audit, sequence, directory, *, input_paths=None, origin="canonical"):
    """Generate only protected local products; no network, no new data export."""
    import common
    inputs = input_paths or {}
    context = registry = None
    sources = {}
    if "step10" in inputs:
        base = common.step10_sidecar_base(Path(inputs["step10"]))
        for role, name in (("context", "10_integrated_longitudinal_context.parquet"),
                           ("registry", "10_variable_registry.csv")):
            path = base.with_name(name)
            if path.is_file():
                before = sha256(path)
                table = read_table(path)
                if sha256(path) != before:
                    raise ValueError("Report sidecar changed during read")
                sources[role] = dict(path=str(path), sha256=before)
                if role == "context":
                    context = table
                else:
                    registry = table
    if "step10" in inputs and "step11" in inputs:
        df, _ = validate_pattern_inputs(read_table(inputs["step10"]), read_table(inputs["step11"]))
    payload = make_payload(df, audit, sequence, context=context, registry=registry, origin=origin)
    directory = Path(directory)
    # Separate compact visualization data from the HTML. No calendar dates, episode
    # identifiers, raw notes or complete source dataset are exported.
    raw = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", r"\u003c")
    data_path = directory / DATA_NAME
    html_path = directory / HTML_NAME
    data_path.write_text("window.SJD_REPORT = "+raw+";\n", encoding="utf-8")
    html_path.write_text(Path(__file__).with_name("interactive_report_template.html").read_text(encoding="utf-8"), encoding="utf-8")
    for path in (data_path, html_path):
        path.chmod(0o600)
    return sources
