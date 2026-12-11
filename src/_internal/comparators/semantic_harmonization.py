"""Calculate and stage a comparator Effective using the canonical semantic rules."""

from __future__ import annotations

from importlib.metadata import DistributionFinder, MetadataPathFinder
from pathlib import Path
import re
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src._internal.block_A._10_build_integrated_longitudinal_dataset.step10_share import build_share_dataset
from src._internal.semantic_harmonization.active_cache import _write_active_cache
from src._internal.semantic_harmonization.run_identity import build_identity
from src._internal.semantic_harmonization.active_publication import _active_review, calculate_active
from src._internal.semantic_harmonization.effective_values import EFFECTIVE, lowercase_lab_results
from src._internal.semantic_harmonization.inference import InferenceUnavailable
from src._internal.semantic_harmonization.resources import verify
from src._internal.semantic_harmonization.settings import digest, load_config
from src._internal.semantic_harmonization.share_ids import make_subject_map
from .artifacts import CONTEXT, INTEGRATION, KEYS, MASTER, MEMBERS, QC, SEMANTIC, Blocked, PhaseContext, write_json
from .clinical_features import FEATURE_FILES, MRN, SUBJECT
from .integration import compare_schema
from .reporting import COVERAGE_COLUMNS, coverage_rows
from .validation import validate_effective, validate_share

SEMANTIC_QC = QC / "semantic_harmonization"
CACHE = SEMANTIC_QC / "effective_inference_cache.private.json"
SUMMARY = SEMANTIC_QC / "effective_variable_summary.parquet"
FAMILIES = SEMANTIC_QC / "effective_family_summary.parquet"
COVERAGE = SEMANTIC_QC / "effective_changes_by_group_protocol.csv"
PRIVACY = SEMANTIC_QC / "10_to_share_privacy_audit.json"


def comparator_config(ctx: PhaseContext) -> dict:
    """Resolve shared rules/resources and override all population paths in memory."""
    try:
        cfg = load_config()
    except (FileNotFoundError, ValueError) as error:
        raise Blocked(f"Canonical semantic configuration is unavailable: {error}") from None
    qc = ctx.root / SEMANTIC_QC
    cfg["paths"].update(
        obj1_root=str(ctx.root), integrated=str(ctx.root / INTEGRATION / MASTER),
        context=str(ctx.root / INTEGRATION / CONTEXT), source_events=str(ctx.inputs["labs"]),
        share_spine=str(ctx.root / FEATURE_FILES["episodes"]), analytic=str(ctx.root / SEMANTIC),
        output=str(qc), report=str(qc), historical_output=str(qc),
        baseline=None, audit=None, gold=None,
    )
    cfg.pop("active_cache_compatibility", None)
    cfg.pop("comparison", None)
    return cfg


# Capture the configured interpreter search roots before lazy model imports.
# Model libraries may add transient search paths or distribution finders.
_RUNTIME_PATHS = tuple(dict.fromkeys(str(Path(entry or ".").resolve())
                                    for entry in sys.path if isinstance(entry, str)))


def _distribution_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _runtime_inventory() -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Rescan installed metadata in the initial environment, not live finders."""
    found = MetadataPathFinder.find_distributions(
        context=DistributionFinder.Context(path=_RUNTIME_PATHS))
    selected = {}
    inventory = set()
    for item in found:
        name = item.metadata["Name"]
        version = item.version
        if name and version is not None:
            name = _distribution_name(name)
            inventory.add((name, version))
            selected.setdefault(name, version)
    return sorted(inventory), selected


def semantic_identity(ctx: PhaseContext, cfg: dict) -> tuple[dict, dict]:
    """Verify resources and return inspectable, stable identity components."""
    try:
        resources = verify(cfg, require_inference=False)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        raise Blocked(f"Local semantic resources are unavailable or unverified: {error}") from None

    # Keep the canonical code, rules, model, resource and container identity.
    # Only the package inventory uses fixed search roots; it is rescanned after
    # calculation so actual package changes still invalidate the publication.
    identity = build_identity(cfg, resources, {})
    inventory, selected = _runtime_inventory()
    identity["dependencies"] = {
        name: selected.get(_distribution_name(name)) for name in identity["dependencies"]
    }
    identity["execution_environment"]["runtime_sha256"] = digest(inventory)
    return resources, identity


def changed_identity_components(before: dict, after: dict) -> list[str]:
    """Report changed component names only, never config values or clinical text."""
    changed = []
    for key in sorted(before.keys() | after.keys()):
        left, right = before.get(key), after.get(key)
        if left == right:
            continue
        if isinstance(left, dict) and isinstance(right, dict):
            changed.extend(f"{key}.{name}" for name in sorted(left.keys() | right.keys())
                           if left.get(name) != right.get(name))
        else:
            changed.append(key)
    return changed


def authorized_share_ids(ctx: PhaseContext, effective: pd.DataFrame):
    """Reuse canonical share IDs, withholding patients without an authorized ID."""
    source = pd.read_parquet(ctx.root / FEATURE_FILES["episodes"], columns=[*KEYS, SUBJECT])
    canonical = pd.read_parquet(ctx.inputs["sjd_spine"], columns=[*KEYS, SUBJECT])
    if set(canonical.patient_id.astype("string")) & set(source.patient_id.astype("string")):
        raise ValueError("Comparator and SjD share spines have overlapping patients")
    published = pd.read_csv(ctx.inputs["sjd_share"], usecols=["patient_id"], dtype="string")
    if published.patient_id.isna().any():
        raise ValueError("The published SjD share has missing identifiers")
    combined = pd.concat([source, canonical], ignore_index=True)
    mapping, audit = make_subject_map(effective, combined, withhold_missing=True)
    identifiers = pd.read_parquet(ctx.inputs["comparator"], columns=[*KEYS, MRN])
    return mapping, audit, identifiers, published


def share_candidate(ctx: PhaseContext, effective: pd.DataFrame):
    """Build the canonical share export from the authorized subset."""
    mapping, audit, identifiers, published = authorized_share_ids(ctx, effective)
    subset = effective.loc[effective.patient_id.isin(mapping)]
    share, qc = build_share_dataset(subset, patient_id_map=mapping)
    qc.update(audit)
    qc["subject_number_source"] = "Step 12 comparator spine checked against canonical Step 00 and SjD share"
    qc["id_method"] = "canonical longest authorized subject number; withhold missing or unsupported identifiers"
    validate_share(share, mapping, effective, identifiers, published)
    return share, qc


def run(ctx: PhaseContext, cfg: dict, resources: dict, identity: str) -> tuple[dict, list[Path]]:
    """Stage the locally derived Effective, safe share candidate and aggregate QC."""
    try:
        original, wide, references, text, _ = calculate_active(
            cfg, ctx.root / CACHE,
            serology_paths=dict(eda_root=ctx.eda, labs_path=ctx.inputs["labs"],
                                eda_spine_path=ctx.root / FEATURE_FILES["episodes"],
                                all_spine_path=ctx.root / FEATURE_FILES["episodes"], strict=True),
            index_path=ctx.work / "knowledge_index", resources=resources, identity=identity,
        )
    except InferenceUnavailable as error:
        cause = error.__cause__
        detail = f" ({type(cause).__name__}: {cause.name})" if isinstance(cause, ImportError) else ""
        raise Blocked(f"{error}{detail}") from None
    except ImportError as error:
        raise Blocked(f"Missing or incompatible local semantic import: {error.name or type(error).__name__}") from None
    except PermissionError as error:
        raise Blocked(f"Local semantic path is inaccessible: {error.filename}") from None

    wide = lowercase_lab_results(wide)
    validate_effective(original, wide, cfg)
    schema = compare_schema(wide.schema, ctx.inputs["sjd_effective"])
    if schema["status"] != "compatible":
        raise ValueError("Comparator Effective schema differs from published SjD Effective on shared columns")
    effective = wide.to_pandas()
    share, privacy = share_candidate(ctx, effective)
    review = _active_review(original, wide, cfg)

    # Persist aggregate changes only. The consolidated inventory is the sole HTML.
    pq.write_table(review["effective_variable_summary"], ctx.staged(SUMMARY))
    pq.write_table(review["effective_family_summary"], ctx.staged(FAMILIES))
    original_frame = original.to_pandas()
    changed = effective[KEYS].copy()
    for name in effective.columns.difference(KEYS):
        left, right = original_frame[name], effective[name]
        differs = left.isna().ne(right.isna()) | (left.notna() & right.notna() & ~left.eq(right))
        if differs.any():
            changed[name] = differs
    member = pd.read_parquet(ctx.root / INTEGRATION / MEMBERS)
    episodes = pd.read_parquet(ctx.root / FEATURE_FILES["episodes"])
    rows = coverage_rows(episodes, member, {"Semantic changes": (changed, True)}, include_pop=False)
    pd.DataFrame(rows, columns=COVERAGE_COLUMNS).to_csv(ctx.staged(COVERAGE), index=False)

    effective_path = SEMANTIC / EFFECTIVE
    share_path = SEMANTIC / "to_share.csv"
    share.to_csv(ctx.staged(share_path), index=False)
    write_json(ctx.staged(PRIVACY), privacy)
    pq.write_table(wide, ctx.staged(effective_path))
    _write_active_cache(ctx.staged(CACHE), identity, text.inference_cache)
    return {
        "counts": {"effective_episodes": len(effective), "share_episodes": len(share),
                   "patients_withheld_from_share": privacy["n_patients_withheld"],
                   "changed_cells": int(sum(review["effective_variable_summary"]["changed_cells"].to_pylist())),
                   "note_recovery_no_result": sum(n for (_, _, decision), n in references.items() if decision == "no_result"),
                   "inference_cache_hits": text.cache_hits, "new_inference_results": text.cache_new},
        "schema": schema, "effective": str(ctx.root / effective_path),
        "warnings": (["Some comparator patients lacked an authorized share identifier."]
                     if privacy["n_patients_withheld"] else []),
    }, [SUMMARY, FAMILIES, COVERAGE, PRIVACY, CACHE, share_path, effective_path]


def cache_identity(ctx, identity, input_identity):
    """Bind the canonical inference cache to comparator inputs including context."""
    return digest({"semantic_identity": identity, "comparison_population": "Step 12 comparators",
                   "inputs": input_identity})
