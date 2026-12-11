"""Publication of analysis products."""

import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
import pandas as pd
from src._internal.block_A._10_build_integrated_longitudinal_dataset.step10_share import (
    build_share_dataset,
)
from .contracts import (
    CuratedBuild,
    CurationContractError,
    DATASET_CONTRACT_VERSION,
    INTEGRATION_BUILD_VERSION,
    KEYS,
)
from .qc import build_zero_block_qc, overlap_tristate_qc, zero_block_distribution
from .registry import ColumnClassification


def _write_audits(build: CuratedBuild, output: Path, qc_dir: Path) -> dict:
    context_path = output.with_name("10_integrated_longitudinal_context.parquet")
    registry_path = output.with_name("10_variable_registry.csv")
    build.analytic.to_parquet(output, index=False)
    build.analytic.to_csv(output.with_suffix(".csv"), index=False)
    share, share_qc = build_share_dataset(build.analytic)
    share_path = output.with_name("to_share.csv")
    share.to_csv(share_path, index=False)
    (qc_dir / "10_to_share_privacy_audit.json").write_text(
        json.dumps(share_qc, indent=2, sort_keys=True), encoding="utf-8"
    )
    build.context.to_parquet(context_path, index=False)
    build.registry.to_csv(registry_path, index=False)
    build.registry[["source", "producer_script", "original_variable", "public_variable",
                    "clinical_domain", "role", "destination", "alias_of"]].to_csv(
        output.with_name("10_variable_name_mapping.csv"), index=False)
    build.redundancy_audit.to_csv(qc_dir / "10_semantic_redundancy_audit.csv", index=False)
    pd.DataFrame(build.source_summaries).to_csv(qc_dir / "10_integrated_source_summary.csv", index=False)
    pd.DataFrame(build.key_mismatches, columns=["source", *KEYS, "mismatch"]).to_csv(qc_dir / "10_integrated_key_mismatch_qc.csv", index=False)
    pd.DataFrame(build.structural_discrepancies, columns=["source", *KEYS, "variable", "spine_value", "source_value"]).to_csv(qc_dir / "10_integrated_structural_discrepancy_qc.csv", index=False)
    build.coverage[KEYS + [c for c in build.coverage if c.startswith("has_") or c == "n_integrated_blocks_available"]].to_csv(
        qc_dir / "10_integrated_longitudinal_coverage.csv", index=False
    )
    build.registry.loc[build.registry.role.eq("UNCLASSIFIED")].to_csv(qc_dir / "10_unclassified_variables.csv", index=False)
    overlap_qc = overlap_tristate_qc(build.analytic, build.context)
    overlap_qc.to_csv(qc_dir / "10_overlap_tristate_qc.csv", index=False)
    excluded = build.registry.loc[~build.registry.role.isin(["STRUCTURAL", "ANALYTIC", "CONTEXT"])]
    excluded.to_csv(qc_dir / "10_excluded_variables.csv", index=False)
    summary = build.registry.groupby(["role", "destination"]).size().rename("n_source_variables").reset_index()
    summary.to_csv(qc_dir / "10_curation_summary.csv", index=False)
    zero_block, zero_summary = build_zero_block_qc(build.coverage)
    for variable, filename in [("clinical_visit_number", "10_zero_block_by_clinical_visit_number.csv"),
                               ("visit_type", "10_zero_block_by_visit_type.csv"),
                               ("is_clinical_baseline", "10_zero_block_by_baseline_status.csv")]:
        zero_block_distribution(zero_block, variable).to_csv(qc_dir / filename, index=False)
    counts = build.registry.role.value_counts()
    qc = {
        "dataset_contract_version": DATASET_CONTRACT_VERSION,
        "integration_build_version": INTEGRATION_BUILD_VERSION,
        "run_date": date.today().isoformat(), "n_rows": len(build.analytic),
        "n_patients": int(build.analytic.patient_id.nunique()),
        "n_unique_patient_episode": int(build.analytic[KEYS].drop_duplicates().shape[0]),
        "n_duplicate_keys": int(build.analytic.duplicated(KEYS).sum()),
        "spine_preserved": True, "n_analytic_columns": len(build.analytic.columns),
        "n_context_columns": len(build.context.columns),
        "n_qc_columns_excluded": int(counts.get("QC", 0) + counts.get("PROVENANCE", 0)),
        "n_aliases_excluded": int(counts.get("DEPRECATED_ALIAS", 0)),
        "n_legacy_columns": int(counts.get("LEGACY", 0)),
        "n_downstream_derived": int(counts.get("DOWNSTREAM_DERIVED", 0)),
        "n_inherited_copies": int(counts.get("INHERITED_COPY", 0)),
        "n_registry_metadata": int(counts.get("REGISTRY_METADATA", 0)),
        "n_unclassified": int(counts.get("UNCLASSIFIED", 0)),
        "input_column_counts": {row["source"]: row["n_columns"] for row in build.source_summaries},
        "n_unique_observed_columns": int(build.registry.variable.nunique()),
        "sources": build.source_summaries, "zero_block_qc": zero_summary,
        "overlap_tristate_qc": overlap_qc.to_dict("records"),
    }
    (qc_dir / "10_integrated_longitudinal_qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    return qc


def _integrate_medication_context(build: CuratedBuild, *, medication_input: Path,
                                  clinical_spine_path: Path) -> tuple[CuratedBuild, dict]:
    """Merge the sole validated episode-name contract into both published products."""
    from src._internal.block_A._10_build_integrated_longitudinal_dataset.step10_medications import load_contract
    features, qc = load_contract(medication_input, build.analytic, clinical_spine_path)
    return _merge_medication_features(build, features, qc)


def _merge_medication_features(build: CuratedBuild, features: pd.DataFrame, qc: dict) -> tuple[CuratedBuild, dict]:
    """Merge episode-name features validated against the current clinical spine."""
    from src._internal.block_A._08_build_medications.contracts import COLUMNS, key_set, validate

    validate(features, build.analytic)
    if key_set(build.context) != key_set(build.analytic):
        raise CurationContractError("Medication master/context episode keys differ")
    for frame in (build.analytic, build.context):
        if any(c in frame for c in COLUMNS):
            raise CurationContractError("Medication variable collision")
        if any(c.startswith(("meddoc__", "medprox__", "medcand__")) for c in frame):
            raise CurationContractError("Obsolete medication schema: rebuild upstream inputs")
    analytic = build.analytic.merge(features, on=KEYS, how="left", validate="one_to_one", sort=False)
    context = build.context.merge(features, on=KEYS, how="left", validate="one_to_one", sort=False)
    rows = []
    for col in COLUMNS:
        rows.append(ColumnClassification(
            variable=col, source="step08_medication_episode_contract", family="medication_documentation",
            role="ANALYTIC", destination="analytic+context", canonical_variable=col,
            classification_rule="documented_names_by_source_and_date_evidence",
            classification_reason="Documented names for descriptive chart review; exposure not established",
            included_in_analytic=True, included_in_context=True,
            dtype=str(features[col].dtype), n_nonmissing=int(features[col].notna().sum()),
            pct_nonmissing=float(100 * features[col].notna().mean()) if len(features) else 0.,
            n_unique=int(features[col].nunique()),
            notes="DESCRIPTIVE ONLY. Not a pre-anchor predictor. Null means no assignable documentation. "
                  "End dates do not confirm discontinuation; consent is not a medication date.",
            producer_script="08_build_medications.py", original_variable=col,
            canonical_concept=col, clinical_domain="medication_documentation", public_variable=col,
            temporal_scope=col.removeprefix("medication__").removesuffix("_names")))
    registry = pd.concat([build.registry, pd.DataFrame([asdict(r) for r in rows])], ignore_index=True)
    qc.update(destination="descriptive_analytic_master_and_scientific_context",
              n_descriptive_medication_columns_added_to_master=len(COLUMNS))
    return CuratedBuild(analytic, context, build.coverage, registry,
                        [*build.source_summaries, {"source":"step08_medication_episode_contract",
                         "n_rows":len(features), "n_columns":len(features.columns),
                         "n_patients":int(features.patient_id.nunique()),
                         "n_unique_patient_episode":len(features), "n_duplicates":0,
                         "n_missing_spine_keys":0,"n_extra_keys":0,"structural_discrepancies":0,
                         "n_inherited_spine_columns":0}],
                        build.key_mismatches, build.structural_discrepancies,
                        build.redundancy_audit), qc
