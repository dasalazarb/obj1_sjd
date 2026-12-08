#!/usr/bin/env python3
"""Curate validated episode products into the longitudinal data contract.

Step 10 is deliberately the only integration policy boundary.  Upstream products
remain the source of detailed QC and provenance; this module classifies every
observed column and emits a small analytic master, scientific context, registry,
and compact audit products.  It never reconstructs clinical facts.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import common  # noqa: E402
from src._internal.block_A._10_build_integrated_longitudinal_dataset.step10_share import (
    harmonize_interval_names,
    organize_analytic_columns,
)

from src._internal.block_A._10_build_integrated_longitudinal_dataset.contracts import (
    CuratedBuild,
    CurationContractError,
    DATASET_CONTRACT_VERSION,
    DATE_COLUMNS,
    _different,
    INTEGRATION_BUILD_VERSION,
    KEYS,
    _normalise_sex,
    _normalise_structure,
    require_columns,
    STRUCTURAL_COLUMNS,
    validate_overlap_contract,
    validate_source,
    validate_spine,
)
from src._internal.block_A._10_build_integrated_longitudinal_dataset.integration import (
    build_curated,
    build_integrated,
    _merge_partition,
)
from src._internal.block_A._10_build_integrated_longitudinal_dataset.outputs import (
    _integrate_medication_context,
    _write_audits,
)
from src._internal.block_A._10_build_integrated_longitudinal_dataset.qc import (
    _aligned,
    AUDIT_COLUMNS,
    build_coverage,
    build_redundancy_audit,
    build_zero_block_qc,
    _comparison,
    overlap_tristate_qc,
    verify_aliases,
    zero_block_distribution,
)
from src._internal.block_A._10_build_integrated_longitudinal_dataset.registry import (
    build_variable_registry,
    classify_column,
    classify_extended_column,
    classify_lab_column,
    classify_overlap_column,
    classify_pop_column,
    classify_pro_column,
    classify_spine_column,
    ColumnClassification,
    _decision,
    derive_public_name,
    DOWNSTREAM_DERIVED,
    EXTENDED_CLINICAL_PRIMARY_FEATURES,
    KNOWN_ALIASES,
    _lab_text_is_redundant,
    _legacy,
    PRODUCER_SCRIPTS,
    ROLE_DESTINATION,
    ROLES,
    _temporal_scope,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spine", type=Path, default=common.CLINICAL_VISIT_SPINE_PARQUET)
    parser.add_argument("--pop", type=Path, default=common.POP_LONGITUDINAL_PARQUET)
    parser.add_argument("--labs", type=Path, default=common.LABS_EPISODE_WIDE_PARQUET)
    parser.add_argument("--overlap", type=Path, default=common.OVERLAP_LONGITUDINAL_PARQUET)
    parser.add_argument("--pros", type=Path, default=common.PROS_LONGITUDINAL_PARQUET)
    parser.add_argument("--extended-clinical", type=Path, default=common.EXTENDED_CLINICAL_LONGITUDINAL_PARQUET)
    parser.add_argument("--output", type=Path, default=common.INTEGRATED_LONGITUDINAL_PARQUET)
    parser.add_argument("--qc-dir", type=Path, default=None,
                        help="Optional isolated QC folder for a staged integration")
    medications = parser.add_mutually_exclusive_group()
    medications.add_argument("--medication-input", type=Path,
                             default=common.MEDICATION_EPISODE_FEATURES_PARQUET,
                             help="Published Step08 episode names with a validated manifest")
    medications.add_argument("--no-medications", action="store_true",
                             help="Explicit clinical-only build, recorded in QC")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    qc_dir = args.qc_dir if args.qc_dir is not None else (common.BLOCKA_QC_DIR / "10_build_integrated_longitudinal_dataset")
    qc_dir.mkdir(parents=True, exist_ok=True)
    frames = [pd.read_parquet(path) for path in [args.spine, args.pop, args.labs, args.overlap, args.pros, args.extended_clinical]]
    # Classify once without raising so contract failures still leave actionable audit files.
    build = build_curated(*frames, fail_closed=False)
    build.registry.loc[build.registry.role.eq("UNCLASSIFIED")].to_csv(qc_dir / "10_unclassified_variables.csv", index=False)
    unclassified = build.registry.loc[build.registry.role.eq("UNCLASSIFIED")]
    if not unclassified.empty:
        details = unclassified[["source", "variable", "dtype", "n_nonmissing"]].to_dict("records")
        raise CurationContractError(f"unclassified upstream variables: {details[:20]}")
    medication_qc = {"omitted_explicitly": True, "reason": "--no-medications"}
    if not args.no_medications:
        build, medication_qc = _integrate_medication_context(
            build, medication_input=args.medication_input, clinical_spine_path=args.spine)
    # Reorder only after medications have been integrated; preserve all canonical fields.
    build.analytic = organize_analytic_columns(build.analytic)
    if "spine__interval_name" in build.analytic:
        build.analytic["spine__interval_name"] = harmonize_interval_names(
            build.analytic["spine__interval_name"]
        )
    qc = _write_audits(build, args.output, qc_dir)
    if medication_qc is not None:
        (qc_dir / "10_medication_documentation_qc.json").write_text(
            json.dumps(medication_qc, indent=2, sort_keys=True), encoding="utf-8")
    if qc["zero_block_qc"]["zero_block_baseline_present"]:
        print("WARNING: clinical baseline episodes exist with zero integrated data blocks; review before Step 11.")
    print(f"Wrote {len(build.analytic):,} curated clinical episodes to {args.output}")
    print(f"Wrote pseudonymized review-only candidate to {args.output.with_name('to_share.csv')}")


if __name__ == "__main__":
    main()
