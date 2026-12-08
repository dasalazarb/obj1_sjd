"""Review, sharing and atomic publication of active Effective artifacts."""

from __future__ import annotations

from collections import Counter, defaultdict
import fcntl
import os
from pathlib import Path
import tempfile
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import common
from src._internal.semantic_harmonization.active_report import (
    build_stage_tables,
    render as render_active_report,
)
from src._internal.semantic_harmonization.application import recalculate_serology
from src._internal.semantic_harmonization.effective_values import (
    EFFECTIVE,
    EffectiveText,
    update_effective,
)
from src._internal.semantic_harmonization.inference import force_offline, LocalModel
from src._internal.semantic_harmonization.rag import documents, KnowledgeIndex
from src._internal.semantic_harmonization.resources import verify, vocabularies
from src._internal.semantic_harmonization.settings import write_json
from .active_cache import _active_cache_identity, _read_active_cache, _write_active_cache


def _active_review(original, wide, cfg, manual_audit=None):
    """Summarize the final episode table against its immutable source, not prior runs."""
    from src._internal.semantic_harmonization.effective_values import encode_value
    from src._internal.semantic_harmonization.inventory import protected, route

    audit, variables = [], []
    manual = set()
    if manual_audit is not None and len(manual_audit):
        from .manual_corrections import _json
        positions = {(str(row["patient_id"]), str(row["clinical_episode_id"])): i
                     for i, row in enumerate(wide.select(["patient_id", "clinical_episode_id"]).to_pylist())}
        for row in manual_audit.to_pylist():
            i = positions.get((row["patient_id"], row["clinical_episode_id"]))
            name = row["variable_to_fix"]
            if i is not None and name in wide.column_names and _json(wide[name][i].as_py()) == row["after_json"]:
                manual.add((i, name))
    families = defaultdict(Counter)
    measures = ("cells", "source_null", "source_nonnull", "effective_cells",
                "effective_null", "effective_nonnull", "effective_empty",
                "changed_cells", "retained_exact_cells", "removed_cells",
                "new_nulls", "newly_empty_cells")
    for field in original.schema:
        name = field.name
        if protected(name, cfg):
            continue
        _, family = route(name, cfg)
        source_col = original[name]
        retained = name in wide.column_names
        final_col = wide[name] if retained else None
        counts = Counter(cells=len(source_col), source_null=source_col.null_count,
                         source_nonnull=len(source_col) - source_col.null_count)
        pairs = Counter()
        for i, raw in enumerate(source_col):
            raw_json = encode_value(raw, field.type)
            if not retained:
                counts["removed_cells"] += 1
                pairs[(raw_json, None, "dropped_column")] += 1
                continue
            effective = final_col[i]
            effective_json = encode_value(effective, final_col.type)
            counts["effective_cells"] += 1
            counts["effective_null"] += not effective.is_valid
            counts["effective_nonnull"] += effective.is_valid
            counts["effective_empty"] += effective_json == '""'
            counts["new_nulls"] += raw.is_valid and not effective.is_valid
            counts["newly_empty_cells"] += effective_json == '""' and raw_json != '""'
            same = raw_json == effective_json
            counts["retained_exact_cells" if same else "changed_cells"] += 1
            decision = ("original_null" if not raw.is_valid else "original_unchanged") if same else (
                "derived_recomputed" if name.startswith("sero__") else "text_harmonized")
            if (i, name) in manual:
                decision = "manual_correction"
            pairs[(raw_json, effective_json, decision)] += 1
        for (raw_json, effective_json, decision), n in pairs.items():
            audit.append(dict(variable=name, family=family, source_grain="episode_variable",
                              raw_type=str(field.type), raw_json=raw_json,
                              effective_type=str(final_col.type) if retained else None,
                              effective_json=effective_json, effective_origin=decision, occurrences=n))
        variables.append(dict(variable=name, family=family, source_grain="episode_variable",
                              **{key: counts[key] for key in measures}))
        families[family].update(counts)
        families[family]["variables"] += 1
        families[family]["retained_variables"] += retained
    family_rows = [dict(family=family, source_grain="episode_variable",
                        variables=counts["variables"], retained_variables=counts["retained_variables"],
                        **{key: counts[key] for key in measures})
                   for family, counts in sorted(families.items())]
    strings = ("variable", "family", "source_grain", "raw_type", "raw_json",
               "effective_type", "effective_json", "effective_origin")
    audit_schema = pa.schema([(key, pa.string()) for key in strings] + [("occurrences", pa.int64())])
    summary_schema = pa.schema([(key, pa.string()) for key in ("variable", "family", "source_grain")]
                               + [(key, pa.int64()) for key in measures])
    family_schema = pa.schema([(key, pa.string()) for key in ("family", "source_grain")]
                              + [(key, pa.int64()) for key in ("variables", "retained_variables", *measures)])
    tables = {
        "effective_value_audit": pa.Table.from_pylist(audit, schema=audit_schema),
        "effective_variable_summary": pa.Table.from_pylist(variables, schema=summary_schema),
        "effective_family_summary": pa.Table.from_pylist(family_rows, schema=family_schema),
    }
    tables.update(build_stage_tables(tables["effective_value_audit"], cfg))
    from src._internal.semantic_harmonization.derived_recovery_report import build_derived_tables
    tables.update(build_derived_tables(original, wide, cfg))
    return tables


def _write_active_csv(table, path):
    """Write the current CSV without the legacy sealed-export hash machinery."""
    import csv
    from src._internal.semantic_harmonization.table_exports import cell, CSV_ENCODING

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(table.column_names)
        for batch in table.to_batches(max_chunksize=2048):
            writer.writerows([cell(row[name]) for name in table.column_names] for row in batch.to_pylist())
    write_json(path.with_suffix(".csv.schema.json"), {
        "columns": [{"name": f.name, "type": str(f.type), "nullable": f.nullable} for f in table.schema],
        "rows": table.num_rows, "encoding": CSV_ENCODING,
    })


def _write_active_html(path, original, wide, tables):
    """Render the ordered offline audit of the canonical dataset."""
    render_active_report(path, original, wide, tables)


def report_active(cfg: dict) -> Path:
    """Regenerate only the active report/QC from the existing canonical parquet."""
    from src._internal.semantic_harmonization.inventory import check_keys
    from src._internal.semantic_harmonization.settings import KEYS

    paths = cfg["paths"]
    target = Path(paths["analytic"]) / EFFECTIVE
    qc = Path(paths["output"])
    report = Path(paths.get("report", qc))
    if not target.is_file() or target.is_symlink():
        raise FileNotFoundError("Canonical Effective is required; promote the explicit historical run first")
    qc.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        original, wide = pq.read_table(paths["integrated"]), pq.read_table(target)
        if not check_keys(original.select(KEYS).to_pandas(), "Step 10").equals(
                check_keys(wide.select(KEYS).to_pandas(), "Effective")):
            raise ValueError("Effective episode keys or order differ from Step 10")
        audit_path = qc / "manual_corrections_audit.parquet"
        manual_audit = pq.read_table(audit_path) if audit_path.is_file() else None
        tables = _active_review(original, wide, cfg, manual_audit)
        report.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=qc, prefix=".report-") as temp, \
             tempfile.TemporaryDirectory(dir=report, prefix=".html-") as report_tmp:
            stage = Path(temp)
            for name, table in tables.items():
                pq.write_table(table, stage / f"{name}.parquet")
                _write_active_csv(table, stage / f"{name}.csv")
            html = Path(report_tmp) / "semantic_harmonization_final.html"
            _write_active_html(html, original, wide, tables)
            for artifact in sorted(stage.iterdir(), key=lambda p: (p.suffix == ".html", p.name)):
                artifact.chmod(0o600)
                artifact.replace(qc / artifact.name)
            html.chmod(0o600)
            html.replace(report / html.name)
    finally:
        os.close(directory)
    return report / "semantic_harmonization_final.html"


def _refresh_active_outputs(original, wide, cfg, target, *, reference_counts=None, manual_audit=None, normalize=True):
    """Stage the canonical Effective, share candidate and current QC before replacement."""
    from src._internal.semantic_harmonization.effective_values import lowercase_lab_results

    if normalize:
        wide = lowercase_lab_results(wide)
    if manual_audit is None:
        from .manual_corrections import apply_corrections, corrections_path, load_corrections
        wide, manual_audit = apply_corrections(wide, load_corrections(corrections_path(cfg)))
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    paths = cfg["paths"]
    qc = Path(paths["output"])
    report = Path(paths.get("report", qc))
    report.mkdir(mode=0o700, parents=True, exist_ok=True)
    qc.mkdir(mode=0o700, parents=True, exist_ok=True)
    tables = _active_review(original, wide, cfg, manual_audit)
    tables["manual_corrections_audit"] = manual_audit
    from src._internal.semantic_harmonization.share_ids import build_semantic_share

    share, share_qc = build_semantic_share(wide.to_pandas(), cfg)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".effective-") as analytic_tmp, \
         tempfile.TemporaryDirectory(dir=qc, prefix=".review-") as qc_tmp, \
         tempfile.TemporaryDirectory(dir=report, prefix=".html-") as report_tmp:
        analytic = Path(analytic_tmp)
        review = Path(qc_tmp)
        pq.write_table(wide, analytic / target.name)
        _write_active_csv(wide, (analytic / target.name).with_suffix(".csv"))
        share.to_csv(analytic / "to_share.csv", index=False)
        write_json(review / "10_to_share_privacy_audit.json", share_qc)
        if reference_counts is not None:
            audit_rows = [dict(variable=key[0], source_status=key[1], final_status=key[2], occurrences=n)
                          for key, n in sorted(reference_counts.items())]
            tables["effective_note_recovery_audit"] = pa.Table.from_pylist(
                audit_rows, schema=pa.schema([("variable", pa.string()), ("source_status", pa.string()),
                                             ("final_status", pa.string()), ("occurrences", pa.int64())]))
        for name, table in tables.items():
            pq.write_table(table, review / f"{name}.parquet")
            _write_active_csv(table, review / f"{name}.csv")
        html = Path(report_tmp) / "semantic_harmonization_final.html"
        _write_active_html(html, original, wide, tables)

        # All artifacts are prepared before the active parquet is replaced.
        for folder, destination in ((analytic, target.parent), (review, qc), (Path(report_tmp), report)):
            for staged in sorted(folder.iterdir()):
                if staged.name == target.name:
                    continue
                staged.chmod(0o600)
                staged.replace(destination / staged.name)
        staged = analytic / target.name
        staged.chmod(0o600)
        staged.replace(target)
    print(f"Effective CSV: {target.with_suffix('.csv')}", flush=True)
    print(f"Pseudonymized review-only CSV: {target.parent / 'to_share.csv'}", flush=True)
    print(f"Effective QC: {qc}", flush=True)
    print(f"Effective HTML: {report / 'semantic_harmonization_final.html'}", flush=True)
    print(f"Manual corrections audit: {qc / 'manual_corrections_audit.csv'} | rows={len(manual_audit)}", flush=True)


def apply_manual_active(cfg: dict) -> Path:
    """Patch the current canonical table and reuse its locked publication path."""
    from .manual_corrections import apply_corrections, corrections_path, load_corrections
    from .settings import KEYS

    paths = cfg["paths"]
    target = Path(paths["analytic"]) / EFFECTIVE
    if not target.is_file() or target.is_symlink():
        raise FileNotFoundError("Canonical Effective is required")
    directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        corrections = load_corrections(corrections_path(cfg), required=True)
        original, current = pq.read_table(paths["integrated"]), pq.read_table(target)
        if not original.select(KEYS).equals(current.select(KEYS), check_metadata=False):
            raise ValueError("Effective episode keys/order differ from Step 10")
        wide, audit = apply_corrections(current, corrections)
        statuses = Counter(audit["status"].to_pylist())
        print(f"Patients={len(set(current['patient_id'].to_pylist()))} | episodes={len(current)}"
              f" | variables={current.num_columns} | requested={len(corrections)}"
              f" | applied={statuses['APPLIED']} | recomputed={statuses['RECOMPUTED']}"
              f" | unchanged={statuses['UNCHANGED']}", flush=True)
        if statuses["APPLIED"] or statuses["RECOMPUTED"]:
            _refresh_active_outputs(original, wide, cfg, target, manual_audit=audit, normalize=False)
            print("WARNING: regenerate downstream artifacts that depend on Effective; "
                  "review other derived variables against their clinical sources.", flush=True)
        else:
            print("No value changes; existing outputs and audit retained.", flush=True)
    finally:
        os.close(directory)
    return target


def share_active(cfg: dict) -> Path:
    """Regenerate only the share candidate and privacy QC, without inference."""
    from src._internal.semantic_harmonization.share_ids import build_semantic_share

    paths = cfg["paths"]
    target = Path(paths["analytic"]) / EFFECTIVE
    qc = Path(paths["output"])
    if not target.is_file() or target.is_symlink():
        raise FileNotFoundError("Canonical Effective is required before share-only export")
    qc.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        share, audit = build_semantic_share(pq.read_table(target).to_pandas(), cfg)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".share-") as temp, \
             tempfile.TemporaryDirectory(dir=qc, prefix=".share-qc-") as review:
            csv = Path(temp) / "to_share.csv"
            privacy = Path(review) / "10_to_share_privacy_audit.json"
            share.to_csv(csv, index=False)
            csv.chmod(0o600)
            write_json(privacy, audit)
            privacy.replace(qc / privacy.name)
            csv.replace(target.parent / csv.name)
    finally:
        os.close(directory)
    return target.parent / "to_share.csv"


def promote_existing(cfg: dict, run_id: str) -> Path:
    """Explicit one-time migration of the chosen Effective; no model or latest-run lookup."""
    import re

    if not re.fullmatch(r"[a-f0-9]{64}", run_id):
        raise ValueError("Promotion requires one full hexadecimal run_id")
    paths = cfg["paths"]
    root = Path(paths["analytic"])
    target = root / EFFECTIVE
    source = root / run_id / EFFECTIVE
    if not source.is_file() or source.is_symlink() or source.parent.is_symlink():
        raise FileNotFoundError("Selected historical Effective is missing or indirect")
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        if target.exists() or target.is_symlink():
            raise FileExistsError("Canonical Effective already exists; use the normal refresh command")
        original = pq.read_table(paths["integrated"])
        wide = pq.read_table(source)
        keys = ["patient_id", "clinical_episode_id"]
        if not set(keys) <= set(original.column_names) or not set(keys) <= set(wide.column_names):
            raise ValueError("Effective promotion requires both episode keys")
        original_keys, effective_keys = original.select(keys), wide.select(keys)
        if not original_keys.equals(effective_keys, check_metadata=False):
            raise ValueError("Historical Effective does not match current Step 10 episode keys and order")
        frame = effective_keys.to_pandas()
        if frame.isna().any().any() or frame.duplicated().any():
            raise ValueError("Effective promotion found missing or duplicate episode keys")
        _refresh_active_outputs(original, wide, cfg, target)
    finally:
        os.close(directory)
    return target


def refresh_active(cfg: dict) -> Path:
    """Refresh only the canonical parquet used by downstream consumers."""
    paths = cfg["paths"]
    root = Path(paths["obj1_root"])
    target = Path(paths["analytic"]) / EFFECTIVE
    if target.is_symlink():
        raise ValueError("Canonical Effective cannot be a symlink")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    force_offline()
    model = index = ipd = None

    def extract(rows):
        nonlocal model, index, ipd
        if model is None:
            resources = verify(cfg)
            ipd = vocabularies(resources)["ipd"]
            corpus = documents(cfg, resources)
            index = KnowledgeIndex(cfg, resources, corpus, Path(paths["knowledge_dir"]) / "knowledge_index")
            model = LocalModel(cfg)
        return model.extract_compact(rows, index, ipd)

    directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        original = pq.read_table(paths["integrated"])
        context_path = paths.get("context")
        context = pd.read_parquet(context_path) if context_path and Path(context_path).is_file() else None
        from src._internal.semantic_harmonization.note_recovery import load_selected_notes

        source_path = (Path(paths["source_events"]) if paths.get("source_events") else
                       common.EDA_SJD_ROOT / "data_analytic" / "BTRIS" / "20_btris_lab_records_long.parquet")
        notes = load_selected_notes(source_path)
        reference_audit = []
        # Cache identity is verified before accepting any previous inference.
        resources = verify(cfg, require_inference=False)
        identity = _active_cache_identity(cfg, resources)
        cache_path = Path(paths.get("historical_output", paths["output"])) / "effective_inference_cache.private.json"
        cache_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        cache = _read_active_cache(cache_path, identity)
        text = EffectiveText(cfg, extract, inference_cache=cache)
        wide = update_effective(original, None, context, text,
                                selected_notes=notes, reference_audit=reference_audit)
        reference_counts = Counter(
            (name, status, "no_result" if text.values[request] in (None, "") else "nonempty_result")
            for name, status, request in reference_audit
        )
        wide = recalculate_serology(
            wide, text, eda_root=common.EDA_SJD_ROOT,
            eda_spine_path=common.EDA_SJD_CLINICAL_EPISODE_SPINE,
            all_spine_path=root / common.EPISODE_SPINE_PARQUET.relative_to(common.PROJECT_ROOT),
        )
        _refresh_active_outputs(original, wide, cfg, target, reference_counts=reference_counts)
        _write_active_cache(cache_path, identity, text.inference_cache)
        print(f"Exact semantic inference cache: reused={text.cache_hits}, new={text.cache_new}", flush=True)
    finally:
        os.close(directory)
    return target
