"""Publish a separate Step 10-compatible analytical and context release."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src._internal.block_A._08_build_medications.contracts import key_set
from src._internal.block_A._10_build_integrated_longitudinal_dataset.integration import build_curated
from src._internal.block_A._10_build_integrated_longitudinal_dataset.outputs import _merge_medication_features
from src._internal.block_A._10_build_integrated_longitudinal_dataset.qc import build_zero_block_qc
from src._internal.block_A._10_build_integrated_longitudinal_dataset.step10_share import (
    harmonize_interval_names, organize_analytic_columns,
)
from .artifacts import CONTEXT, INTEGRATION, KEYS, MASTER, MEMBERS, QC, REGISTRY, VIEW_METADATA, PhaseContext
from .clinical_features import FEATURE_FILES, PRODUCERS, REFERENCE
from .reporting import coverage_rows

COVERAGE = QC / "integration" / "10_integrated_longitudinal_coverage.csv"
UNITS = QC / "integration" / "10_shared_lab_units.csv"
NAME_MAP = INTEGRATION / "10_variable_name_mapping.csv"


def compare_schema(candidate: pa.Schema, canonical: Path) -> dict:
    """Describe real cohort-dependent differences and enforce shared physical types."""
    if not canonical.is_file():
        return {"status": "unavailable", "path": str(canonical)}
    reference = pq.read_schema(canonical)
    shared = sorted(set(candidate.names) & set(reference.names))
    mismatches = {name: {"comparator": str(candidate.field(name).type), "sjd": str(reference.field(name).type)}
                  for name in shared if candidate.field(name).type != reference.field(name).type}
    return dict(status="different_dtypes" if mismatches else "compatible",
                shared_columns=len(shared), dtype_differences=mismatches,
                comparator_only=sorted(set(candidate.names)-set(reference.names)),
                sjd_only=sorted(set(reference.names)-set(candidate.names)))


def _harmonize_storage(frame: pd.DataFrame, canonical: Path) -> tuple[pa.Table, dict]:
    """Match shared numeric/date storage only when Arrow can cast losslessly."""
    table = pa.Table.from_pandas(frame, preserve_index=False)
    if not canonical.is_file():
        return table, compare_schema(table.schema, canonical)
    reference = pq.read_schema(canonical)
    casts = {}
    for name in sorted(set(table.column_names) & set(reference.names)):
        target = reference.field(name).type
        column = table[name]
        if column.type == target:
            continue
        try:
            converted = column.cast(target, safe=True)
            if column.null_count != len(column) and not converted.cast(column.type, safe=True).equals(column):
                continue
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
            continue
        table = table.set_column(table.schema.get_field_index(name), name, converted)
        casts[name] = str(target)
    comparison = compare_schema(table.schema, canonical)
    comparison["lossless_storage_casts"] = casts
    if comparison["status"] == "different_dtypes":
        raise ValueError(f"Incompatible shared Step 10 columns: {sorted(comparison['dtype_differences'])}")
    return table, comparison


def _preserve_shared_lab_units(context: pd.DataFrame, reference_path: Path) -> pd.DataFrame:
    """Record actual units by shared analyte without remapping source measurements."""
    fields = [c for c in context if c.startswith("lab__") and c.endswith("__unit")]
    rows = []
    if reference_path.is_file():
        reference_fields = set(pq.read_schema(reference_path).names)
        common = sorted(reference_fields.intersection(fields))
        canonical = pd.read_parquet(reference_path, columns=common)
        for column in common:
            comparator = set(context[column].dropna().astype(str))
            sjd = set(canonical[column].dropna().astype(str))
            rows.append(dict(variable=column, comparator_units=" | ".join(sorted(comparator)),
                             sjd_units=" | ".join(sorted(sjd)),
                             comparator_only_units=" | ".join(sorted(comparator-sjd))))
    return pd.DataFrame(rows, columns=["variable", "comparator_units", "sjd_units", "comparator_only_units"])


def run(ctx: PhaseContext) -> tuple[dict, list[Path]]:
    """Stage Step 10 outputs after validating full registry coverage and types."""
    frames = {name: pd.read_parquet(ctx.root / path) for name, path in FEATURE_FILES.items()}
    build = build_curated(*(frames[name] for name in PRODUCERS))
    build, medication_qc = _merge_medication_features(build, frames["medications"], {})
    build.analytic = organize_analytic_columns(build.analytic)
    if "spine__interval_name" in build.analytic:
        build.analytic["spine__interval_name"] = harmonize_interval_names(build.analytic["spine__interval_name"])

    episodes = frames["episodes"]
    if key_set(build.analytic) != key_set(episodes.loc[episodes.clinical_visit.eq(True)]):
        raise ValueError("Step 10 comparator clinical key set changed")
    member = pd.read_parquet(ctx.inputs["membership"])
    member = member.loc[member.selection_status.eq("comparator"), [
        "patient_id", "cohort_group", "selection_status", "reference_baseline_episode_id",
        "reference_baseline_date", "reference_baseline_reason",
    ]].copy()
    member["clinical_episode_count"] = member.patient_id.map(
        build.analytic.groupby("patient_id").size()).fillna(0).astype("Int64")
    member["pop_applicable"] = False
    member["baseline_provenance"] = REFERENCE
    if set(member.patient_id) != set(episodes.patient_id) or member.patient_id.duplicated().any():
        raise ValueError("Step 10 comparator membership does not cover the admitted population")

    pop = build.registry.public_variable.fillna("").str.startswith("pop__")
    build.registry.loc[pop, "notes"] = "POP does not apply to the comparator population."
    build.registry.loc[pop, "producer_script"] = "build_comparators.py"
    build.registry.loc[build.registry.source.eq("pop") & ~pop, "producer_script"] = "01_essdai_esspri.py"
    quality = frames["clinical_quality"]
    build.context = build.context.merge(episodes[KEYS + VIEW_METADATA], on=KEYS, validate="one_to_one")
    build.context = build.context.merge(quality, on=KEYS, validate="one_to_one")
    build.coverage = build.coverage.drop(columns="has_pop_state")
    _, zero_qc = build_zero_block_qc(build.coverage)

    analytic_table, analytic_schema = _harmonize_storage(build.analytic, ctx.inputs["sjd_master"])
    context_table, context_schema = _harmonize_storage(build.context, ctx.inputs["sjd_context"])
    pq.write_table(analytic_table, ctx.staged(INTEGRATION / MASTER))
    pq.write_table(context_table, ctx.staged(INTEGRATION / CONTEXT))
    member.to_parquet(ctx.staged(INTEGRATION / MEMBERS), index=False)
    build.registry.to_csv(ctx.staged(INTEGRATION / REGISTRY), index=False)
    mapping = ["source", "producer_script", "original_variable", "public_variable", "clinical_domain",
               "role", "destination", "alias_of"]
    build.registry[mapping].to_csv(ctx.staged(NAME_MAP), index=False)
    units = _preserve_shared_lab_units(build.context, ctx.inputs["sjd_context"])
    units.to_csv(ctx.staged(UNITS), index=False)

    evidence = build.coverage[KEYS + [c for c in build.coverage if c.startswith("has_")]].copy()
    evidence["has_medication_documentation"] = build.analytic[
        [c for c in build.analytic if c.startswith("medication__")]].notna().any(axis=1).to_numpy()
    modalities = {"Integration": (evidence, True)}
    source_labels = {"pop": "Observed activity", "labs": "Laboratory features", "overlap": "Overlap",
                     "pros": "PROs", "extended_clinical": "Extended phenotype",
                     "step08_medication_episode_contract": "Medication documentation"}
    for source, name in source_labels.items():
        variables = build.registry.loc[build.registry.source.eq(source) & build.registry.included_in_analytic,
                                       "public_variable"]
        columns = [c for c in variables.unique() if c not in KEYS and c in build.analytic and not c.startswith("pop__")]
        values = build.analytic[KEYS + columns].copy()
        if "ovl__status" in values:
            values["ovl__status"] = values["ovl__status"].mask(values["ovl__status"].eq("unclassifiable"))
        modalities[name] = (values, False)
    rows = coverage_rows(episodes, member, modalities, include_pop=True)
    pd.DataFrame(rows).to_csv(ctx.staged(COVERAGE), index=False)

    results = dict(counts={"registry_patients": len(member), "clinical_patients": build.analytic.patient_id.nunique(),
                           "clinical_episodes": len(build.analytic), "analytic_columns": len(build.analytic.columns),
                           "patients_without_eligible_clinical_episode": int(member.clinical_episode_count.eq(0).sum()),
                           **zero_qc},
                   schema={"analytic": analytic_schema, "context": context_schema},
                   pop_applicable=False, medication_documentation=medication_qc,
                   unit_comparison={"shared_analytes": len(units),
                                    "analytes_with_comparator_only_units": int(units.comparator_only_units.ne("").sum())})
    if units.comparator_only_units.ne("").any():
        results["warnings"] = ["Some shared analytes have comparator-only units. See 10_shared_lab_units.csv."]
    return results, [INTEGRATION / name for name in (CONTEXT, MEMBERS, REGISTRY)] + [NAME_MAP, COVERAGE, UNITS, INTEGRATION / MASTER]
