#!/usr/bin/env python3
"""Audit observed Step-10 laboratory representations without transforming the master.

Model eligibility requires representation-specific support and an evidenced assay
approval. Context is read-only metadata; reference status is never a new result.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

import common
from src.studies._shared import load_parquet, validate_integrated_dataset
from src.studies.graph._feature_catalog import (
    CONTRACT_VERSION as FEATURE_CONTRACT_VERSION,
    namespace_audit,
)
from src.studies.graph._pipeline import stage_outputs

SCRIPT_NAME = Path(__file__).stem
OUTPUT_DIR = common.STUDIES_TABLES_DIR / "pharma" / SCRIPT_NAME
DEFAULT_OUTPUT = OUTPUT_DIR / "00_pharma_lab_profile.csv"
from src._internal.studies.pharma._00_profile_labs.catalogs import (
    downstream_impact,
    expected_lab_audit,
    exploratory_lab_catalog,
    graph_candidates,
    GRAPH_COLUMNS,
    SEROLOGY_COLUMNS,
    serology_profile,
    text_code_audit,
)
from src._internal.studies.pharma._00_profile_labs.eligibility import (
    decide_downstream_eligibility,
    profile_labs,
)
from src._internal.studies.pharma._00_profile_labs.inputs import (
    CONTEXT_SUFFIXES,
    DEFAULT_REGISTRY,
    join_lab_context,
    KEYS,
    LAB_RESULT_SUFFIXES,
    lab_stem,
    load_registry,
    _validate_keys,
    _validate_profile_frame,
)
from src._internal.studies.pharma._00_profile_labs.quality import (
    assess_lab_quality_and_coverage,
    CONTRACT_VERSION,
    _coverage,
    _metadata_status,
    _support,
)
from src._internal.studies.pharma._00_profile_labs.representations import (
    BINARY_CODES,
    CENSOR,
    _display,
    extract_lab_representations,
    _norm,
    ORDINAL_CODES,
    parse_result,
    PLACEHOLDERS,
    REPRESENTATIONS,
    _safe_code,
    _valid_mask,
    _values,
)
from src._internal.studies.pharma._00_profile_labs.semantic_features import (
    profile_semantic_features,
    _sha256,
)
EXPECTED_AUDIT_NAME = "00_pharma_expected_lab_audit.csv"
GRAPH_CANDIDATES_NAME = "00_pharma_graph_lab_candidates.csv"
SEROLOGY_NAME = "00_pharma_serology_profile.csv"
TEXT_AUDIT_NAME = "00_pharma_text_code_audit.csv"
IMPACT_NAME = "00_pharma_downstream_impact.csv"
SUMMARY_NAME = "00_pharma_profile_summary.json"
SELECTION_AUDIT_NAME = "00_pharma_graph_lab_selection_audit.csv"
SEMANTIC_PROFILE_NAME = "00_pharma_semantic_feature_profile.parquet"
NAMESPACE_AUDIT_NAME = "00_pharma_feature_namespace_audit.csv"
FAILURE_NAME = "00_pharma_failure.json"


def run(args: argparse.Namespace) -> pd.DataFrame:
    from src.semantic_harmonization.study_input import active_study_input

    selected = active_study_input()
    if selected is None:
        return run_profile(args)
    args = argparse.Namespace(**vars(args))
    selected.select("integrated", args.integrated, default=common.EFFECTIVE_LONGITUDINAL_PARQUET)
    args.integrated = selected.require("integrated")
    args.context = selected.select("context", getattr(args, "context", None))
    if getattr(args, "no_context", False) and args.context:
        raise ValueError("The selected semantic candidate includes a verified context")
    args.no_context = args.context is None
    args.semantic_feature_manifest = selected.select("feature_manifest")
    if Path(args.output) == DEFAULT_OUTPUT:
        args.output = DEFAULT_OUTPUT.parent / "semantic_harmonization" / selected.run_id / DEFAULT_OUTPUT.name
    output = Path(args.output).resolve()
    if any(output.is_relative_to(directory) for directory in (selected.manifest.parent, args.integrated.parent)):
        raise ValueError("Pharma cannot write into a validated semantic publication")
    return run_profile(args)


def run_profile(args: argparse.Namespace, *, provenance_paths: dict[Path, Path] | None = None) -> pd.DataFrame:
    """Profile an explicit input and publish its coupled Graph sidecars."""
    provenance_paths = provenance_paths or {}
    integrated, output = common.resolve_effective_longitudinal_input(args.integrated), Path(args.output)
    if "runs" in output.parts or "runs" in output.resolve().parts:
        raise ValueError("Use a current Pharma00 output directory outside runs")

    context_path = getattr(args, "context", None)
    if getattr(args, "no_context", False):
        context_path, mode = None, "integrated_only_explicit"
    elif context_path is not None:
        context_path, mode = Path(context_path), "explicit_context"
        if not context_path.is_file():
            raise FileNotFoundError(f"Explicit context file not found: {context_path}")
    else:
        sidecar_base = common.step10_sidecar_base(integrated)
        companion = sidecar_base.with_name("10_integrated_longitudinal_context.parquet")
        context_path = companion if companion.is_file() else None
        mode = "adjacent_context" if context_path else "integrated_only_no_companion"
    logging.info("Laboratory metadata mode: %s", mode)
    registry_path = Path(getattr(args, "registry", DEFAULT_REGISTRY))
    previous_path = getattr(args, "previous_profile", None)
    inputs = [integrated, registry_path] + ([context_path] if context_path else []) + ([Path(previous_path)] if previous_path else [])
    destinations = [output] + [output.parent / name for name in (EXPECTED_AUDIT_NAME, GRAPH_CANDIDATES_NAME,
                    SEROLOGY_NAME, TEXT_AUDIT_NAME, IMPACT_NAME, SUMMARY_NAME, SELECTION_AUDIT_NAME, NAMESPACE_AUDIT_NAME)]
    if output.suffix.lower() != ".csv" or len(set(p.resolve() for p in destinations)) != len(destinations):
        raise ValueError("--output must be a distinct profile CSV path")
    if any(out.resolve() == inp.resolve() for out in destinations for inp in inputs):
        raise ValueError("Profiling outputs must not overwrite any input")
    semantic_manifest = getattr(args, "semantic_feature_manifest", None)
    if semantic_manifest:
        semantic_manifest = Path(semantic_manifest)
        inputs.append(semantic_manifest)
        destinations.extend(output.parent / name for name in (
            SEMANTIC_PROFILE_NAME, SEMANTIC_PROFILE_NAME.replace(".parquet", ".csv"),
            SEMANTIC_PROFILE_NAME.replace(".parquet", ".csv.schema.json")))
        if any(out.resolve() == semantic_manifest.resolve() for out in destinations):
            raise ValueError("Semantic profiling outputs must not overwrite input")
    hashes = {path: _sha256(path) for path in inputs}
    registry = load_registry(registry_path)
    master = load_parquet(integrated)
    _validate_profile_frame(master)
    contract = validate_integrated_dataset(master)
    context = load_parquet(context_path) if context_path else None
    profile = profile_labs(master, context, registry=registry)
    audit = expected_lab_audit(profile, registry=registry)
    selection = exploratory_lab_catalog(master, context, profile, registry, getattr(args, "coverage_threshold", .70), hashes[integrated])
    candidates = selection.loc[selection.included].copy()
    serology = serology_profile(master)
    impact = downstream_impact(profile, pd.read_csv(previous_path).fillna("") if previous_path else None)
    counts = lambda table, column: {str(k): int(v) for k, v in table[column].value_counts().sort_index().items()} if column in table else {}
    schema = {"n_columns": len(master.columns), "lab_stems": len(profile),
              "lab_value_columns": sum(c.startswith("lab__") and c.endswith("__value") for c in master),
              "lab_text_columns": sum(c.startswith("lab__") and c.endswith("__text") for c in master), "serology_columns": len(serology)}
    expected_schema = {"n_columns": 485, "lab_stems": 177, "lab_value_columns": 100, "lab_text_columns": 177, "serology_columns": 36}
    summary = {"profile_contract_version": CONTRACT_VERSION, "feature_contract_version": FEATURE_CONTRACT_VERSION,
               "graph_use_mode": "exploratory", "analysis_mode": "exploratory", "profile_output_name": output.name, "clinical_validation": "not_established", "registry_version": registry["registry_version"],
               "thresholds": registry["thresholds"], "dataset_contract": contract,
               "input_hashes": [{"role": "integrated" if p == integrated else "registry" if p == registry_path else "previous_profile" if previous_path and p == Path(previous_path) else "semantic_feature_manifest" if p == semantic_manifest else "context", "sha256": sha, **({"path": str(provenance_paths[p])} if p in provenance_paths else {})}
                                for p, sha in hashes.items()],
               "context_mode": mode, "context_audit": profile.attrs["context_audit"],
               "schema": schema, "reference_schema": expected_schema,
               "schema_comparison_scope": "documented_family_counts_only_exact_header_not_supplied", "schema_matches_reference": schema == expected_schema,
               "schema_drift": {key: {"expected": expected_schema[key], "observed": value} for key, value in schema.items() if value != expected_schema[key]},
               "reference_snapshot": {"source": "investigator_specification_2026-10-16_not_independently_verified", "labs": 177,
                                      "numeric_longitudinal": 99, "categorical_longitudinal": 11, "descriptive_only": 41, "exclude": 26, "graph_candidates": 110},
               "availability_lab_counts": {key: int(profile[key].gt(0).sum()) if key in profile else 0 for key in (
                   "n_numeric_episodes", "n_numeric_baseline_patients", "n_numeric_patients_ge2_dates",
                   "n_categorical_interpretable_episodes", "n_categorical_baseline_patients",
                   "n_categorical_patients_ge2_dates", "n_eligible_baseline_patients", "n_eligible_longitudinal_patients")},
               "new_recommended_use_counts": counts(profile, "recommended_use"), "new_status_counts": counts(profile, "status"),
               "graph_candidate_counts": counts(candidates, "graph_candidate_status"), "expected_concept_counts": counts(audit, "match_status"),
               "serology_kind_counts": counts(serology, "kind"), "previous_snapshot_available": previous_path is not None,
               "downstream_impact_counts": counts(impact, "impact_pharma01"),
               "downstream_graph_impact_counts": counts(impact, "impact_graph01"),
               "release_recommendation": "exploratory_baseline_permitted_clinical_release_not_established",
               "clinical_release_blockers": ["review_per_lab_impact_before_clinical_release", "pending_assay_approvals_and_metadata",
                            "serology_temporal_construction_unverified"] + ([] if previous_path else ["previous_row_level_snapshot_missing"]),
               "privacy": "aggregate_only_free_text_redacted_no_patient_records", "inputs_unchanged": True}
    tables = [(profile, output.name), (audit, EXPECTED_AUDIT_NAME),
              (candidates, GRAPH_CANDIDATES_NAME), (serology, SEROLOGY_NAME),
              (text_code_audit(master), TEXT_AUDIT_NAME), (impact, IMPACT_NAME),
              (selection, SELECTION_AUDIT_NAME), (namespace_audit(master), NAMESPACE_AUDIT_NAME)]
    semantic = profile_semantic_features(master, semantic_manifest, registry) if semantic_manifest else None
    if semantic is not None:
        summary["semantic_feature_profile"] = {
            "manifest_sha256": hashes[semantic_manifest], "rows": semantic.num_rows,
            "model_consumption": "not run",
        }
    owned = {path.name for path in destinations}
    with stage_outputs({"pharma": output.parent}, lambda _, name: name in owned,
                       failure=("pharma", FAILURE_NAME), completion=output.parent / SUMMARY_NAME) as staging:
        folder = staging["pharma"]
        for table, name in tables:
            table.to_csv(folder / name, index=False)
        summary["output_hashes"] = {name: _sha256(folder / name) for _, name in tables}
        if semantic is not None:
            import pyarrow.parquet as pq
            from src.semantic_harmonization.table_exports import export_csv

            path = folder / SEMANTIC_PROFILE_NAME
            pq.write_table(semantic, path)
            export_csv(path)
            summary["output_hashes"].update({asset.name: _sha256(asset) for asset in (
                path, path.with_suffix(".csv"), path.with_suffix(".csv.schema.json"))})
        (folder / SUMMARY_NAME).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        for path, digest in hashes.items():
            if _sha256(path) != digest:
                raise RuntimeError("Input changed during profiling; refusing to publish outputs")
    print(f"Laboratory metadata mode: {mode}")
    print(f"Lab stems: {len(profile)}; serology fields (separate): {len(serology)}")
    print(f"Recommended use: {summary['new_recommended_use_counts']}")
    print(f"Schema family counts match investigator reference: {summary['schema_matches_reference']}")
    print(f"Clinical release: HOLD; exploratory baseline candidates: {len(candidates)}")
    print(f"Profile output: {output}")
    return profile


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrated", type=Path, default=common.EFFECTIVE_LONGITUDINAL_PARQUET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    context = parser.add_mutually_exclusive_group()
    context.add_argument("--context", type=Path)
    context.add_argument("--no-context", action="store_true")
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--coverage-threshold", type=float, default=.70)
    parser.add_argument("--previous-profile", type=Path, help="Archived real profile for row-level downstream drift; never overwritten")
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run(parse_args())
