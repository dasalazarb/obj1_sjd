#!/usr/bin/env python3
"""Read-only, local ESSDAI v2 trajectory explorer with episode-level POP colors."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import common
from config import ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS, PALETTE_POP
from src._internal.block_A._13_disease_activity_progression.observed_patterns_v2_figures import LABELS
from src._internal.block_A._15_secondary_trajectories_by_essdai_pattern.secondary_trajectory_analysis import (
    ContractError, KEYS, read_table, validate_inputs, verified_manifest,
)

STEM = "13_essdai_pop_explorer"
STEP13 = "13_disease_activity_progression"
TEMPLATE = ROOT / "src/_internal/block_A/_13_essdai_pop_explorer/explorer.html"
COLORS = {**{f"Pop{k}": v for k, v in PALETTE_POP.items() if k in (1, 2, 3)},
          "Unclassifiable": "#808995"}
POP = "pop__status"
ESSDAI = "essdai__total"
ESSPRI = "esspri__total"


def make_payload(integrated, patterns, eligibility, sequence):
    """Consume already validated v2 data; never assign a new pattern or POP."""
    required = KEYS + [POP, ESSPRI]
    if set(required) - set(integrated):
        raise ContractError("Effective input lacks canonical POP or ESSPRI columns")
    if sequence.duplicated(KEYS).any() or integrated.duplicated(KEYS).any():
        raise ContractError("duplicate patient/episode key")
    joined = sequence.merge(integrated[required], on=KEYS, how="left",
                            validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ContractError("selected dates missing exact Effective episode")
    missing_pop = int(joined.loc[joined.patient_id.isin(patterns.patient_id), POP].isna().sum())
    joined[POP] = joined[POP].astype("string").fillna("Unclassifiable")
    if not joined[POP].isin(COLORS).all():
        raise ContractError("unexpected canonical POP label; inspect Effective contract")
    patients = []
    lookup = patterns.set_index(["patient_id", "threshold_abs"])
    thresholds = list(ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS)
    for pid, rows in joined.loc[joined.patient_id.isin(patterns.patient_id)].groupby("patient_id", sort=True):
        rows = rows.sort_values("clinical_anchor_date")
        index = float(rows[ESSDAI].iloc[0])
        if not math.isfinite(index):
            raise ContractError("invalid selected ESSDAI index")
        labels = {}
        for k in thresholds:
            record = lookup.loc[(pid, k)]
            if int(record.n_distinct_essdai_dates) != len(rows):
                raise ContractError("v2 sequence count mismatch")
            if float(record.essdai_index_score) != index:
                raise ContractError("v2 index score mismatch")
            labels[str(k)] = record.observed_pattern
        visits = []
        last_t = -1.0
        for _, row in rows.iterrows():
            t = float(row.time_since_essdai_index_years)
            score = float(row[ESSDAI])
            pri = None if pd.isna(row[ESSPRI]) else float(row[ESSPRI])
            if not math.isfinite(t) or not math.isfinite(score) or (pri is not None and not math.isfinite(pri)):
                raise ContractError("invalid selected date measurement")
            if t <= last_t or (not visits and t != 0):
                raise ContractError("selected time is not strictly increasing from index")
            last_t = t
            visits.append(dict(t=t, delta=score-index, essdai=score, esspri=pri,
                               pop=str(row[POP]), episode=str(row.clinical_episode_id),
                               date=pd.Timestamp(row.clinical_anchor_date).date().isoformat()))
        patients.append(dict(id=str(pid), patterns=labels, visits=visits,
                             index_source=str(lookup.loc[(pid, thresholds[0])].essdai_index_source)))
    if len(patients) != patterns.patient_id.nunique():
        raise ContractError("missing eligible trajectory")
    total = int(eligibility.patient_id.nunique())
    return dict(patients=patients, labels=LABELS, colors=COLORS, thresholds=thresholds,
                total=total, insufficient=total-len(patients), missing_pop=missing_pop)


def render_html(payload):
    # Escape '<' to prevent a patient identifier from terminating the JSON script tag.
    raw = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", r"\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__EXPLORER_PAYLOAD__", raw, 1)


def summary(payload):
    rows = []
    for k in payload["thresholds"]:
        for pattern in payload["labels"]:
            group = [p for p in payload["patients"] if p["patterns"][str(k)] == pattern]
            for pop in ("All", *payload["colors"]):
                selected = [p for p in group if pop == "All" or any(v["pop"] == pop for v in p["visits"])]
                rows.append(dict(threshold_abs=k, observed_pattern=pattern, ever_pop=pop,
                                 patients=len(selected), selected_dates=sum(len(p["visits"]) for p in selected),
                                 dates_in_pop=sum(v["pop"] == pop or pop == "All" for p in selected for v in p["visits"]),
                                 two_date_patients=sum(len(p["visits"]) == 2 for p in selected)))
    return pd.DataFrame(rows)


def publish(payload, root):
    paths = {
        "tables": root / "outputs/tables/block_A" / STEM / "13_essdai_pop_summary.csv",
        "qc": root / "outputs/qc/block_A" / STEM / "13_essdai_pop_qc.csv",
        "reports": root / "outputs/reports/block_A" / STEM / f"{STEM}.html",
    }
    qc = pd.DataFrame([dict(check="manifest_and_protected_contract", status="PASS", n=0),
                       dict(check="missing_published_pop_selected_dates", status="WARN" if payload["missing_pop"] else "PASS",
                            n=payload["missing_pop"]),
                       dict(check="insufficient_essdai_observations", status="INFO", n=payload["insufficient"])])
    contents = {"tables": summary(payload).to_csv(index=False), "qc": qc.to_csv(index=False),
                "reports": render_html(payload)}
    # Prepare all files privately before replacing any previous valid outputs.
    staged = {}
    backups = {}
    installed = []
    try:
        for area, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
                staged[area] = Path(f.name)
                f.write(contents[area])
        # Preserve the previous bundle if any replacement fails.
        for area, path in paths.items():
            if path.exists():
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    backups[area] = Path(f.name)
                    f.write(path.read_bytes())
        for area, path in paths.items():
            staged[area].replace(path)
            installed.append(area)
    except Exception:
        for area in reversed(installed):
            if area in backups:
                backups[area].replace(paths[area])
            else:
                paths[area].unlink(missing_ok=True)
        raise
    finally:
        for p in [*staged.values(), *backups.values()]:
            p.unlink(missing_ok=True)
    return paths


def main():
    start = time.monotonic()
    cpu = time.process_time()
    print(f"{STEM} | mode=local | start={datetime.now(timezone.utc).isoformat()}")
    print(f"CPU logical={os.cpu_count()} | allocation=N/A | GPU=N/A")
    status = "FAILED"
    try:
        effective = common.EFFECTIVE_LONGITUDINAL_PARQUET
        baseline = common.INTEGRATED_BASELINE_PARQUET
        patterns = common.DISEASE_ACTIVITY_PROGRESSION_DIR / "13_essdai_patient_observed_patterns_v2.parquet"
        manifest = common.BLOCKA_QC_DIR / STEP13 / "13_essdai_observed_pattern_manifest_v2.json"
        _, protected = verified_manifest(manifest, patterns, effective, baseline, "canonical")
        eligibility = read_table(protected["eligibility"])
        sequence = read_table(protected["selected_dates"])
        x, _, groups = validate_inputs(read_table(effective), read_table(baseline), read_table(patterns),
                                       eligibility, sequence, datetime.now(timezone.utc).date().isoformat())
        payload = make_payload(x, groups, eligibility, sequence)
        # Refuse a report if an upstream product changed during the read.
        verified_manifest(manifest, patterns, effective, baseline, "canonical")
        paths = publish(payload, ROOT)
        print(f"Patients={payload['total']} | eligible={len(payload['patients'])} | insufficient={payload['insufficient']}")
        print(f"Displayed selected dates={sum(len(p['visits']) for p in payload['patients'])} | variables=ESSDAI, ESSPRI, POP")
        print("Tables=1 | Figures=0 | Reports=1 | QC=1")
        for area, path in paths.items():
            print(f"{area}: {path}")
        print("Restricted local outputs only; do not publish or commit.")
        status = "WARNING" if payload["missing_pop"] else "SUCCESS"
        if payload["missing_pop"]:
            print("WARNING: missing published POP shown as Unclassifiable; no imputation.")
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}; verify canonical inputs and Step 13 v2 manifest.", file=sys.stderr)
        # Do not print potential patient identifiers in terminal diagnostics.
        raise SystemExit(1) from None
    finally:
        print(f"{STEM} | {status} | finish={datetime.now(timezone.utc).isoformat()} | "
              f"elapsed={time.monotonic()-start:.2f}s | CPU={time.process_time()-cpu:.2f}s | "
              f"peak RAM (Linux)={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f} MiB | GPU=N/A")


if __name__ == "__main__":
    main()
