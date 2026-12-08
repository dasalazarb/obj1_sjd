"""Integration of validated clinical episode inputs."""

import pandas as pd
from .contracts import (
    CuratedBuild,
    CurationContractError,
    _different,
    KEYS,
    STRUCTURAL_COLUMNS,
    validate_overlap_contract,
    validate_source,
    validate_spine,
)
from .qc import build_coverage, build_redundancy_audit, verify_aliases
from .registry import build_variable_registry, KNOWN_ALIASES, _legacy


def _merge_partition(base: pd.DataFrame, sources: dict[str, pd.DataFrame], registry: pd.DataFrame,
                     role: str) -> pd.DataFrame:
    output = base.copy()
    for source_name, frame in sources.items():
        rows = registry.loc[(registry.source == source_name) & (registry.role == role)
                            & registry.present_in_input]
        mapping = dict(zip(rows.variable, rows.public_variable))
        mapping = {old: new for old, new in mapping.items() if old not in STRUCTURAL_COLUMNS}
        candidate = frame[KEYS + list(mapping)].rename(columns=mapping)
        collisions = [c for c in mapping.values() if c in output.columns]
        if collisions:
            compared = output[KEYS + collisions].merge(candidate[KEYS + collisions], on=KEYS, suffixes=("_existing", "_source"), validate="one_to_one")
            discordant = [c for c in collisions if _different(compared[f"{c}_existing"], compared[f"{c}_source"]).any()]
            if discordant:
                raise AssertionError(f"{source_name} has conflicting duplicate features: {sorted(discordant)}")
        selected = [c for c in mapping.values() if c not in output.columns]
        if selected:
            output = output.merge(candidate[KEYS + selected], on=KEYS, how="left", validate="one_to_one")
    return output


def build_curated(clinical_spine: pd.DataFrame, pop: pd.DataFrame, labs: pd.DataFrame,
                  overlap: pd.DataFrame, pros: pd.DataFrame,
                  extended_clinical: pd.DataFrame, *, fail_closed: bool = True) -> CuratedBuild:
    spine = validate_spine(clinical_spine)
    raw_sources = {"clinical_spine": spine, "pop": pop, "labs": labs, "overlap": overlap,
                   "pros": pros, "extended_clinical": extended_clinical}
    validated = {"clinical_spine": spine}
    summaries: list[dict] = [{"source": "clinical_spine", "n_rows": len(spine), "n_columns": len(spine.columns),
                              "n_patients": spine.patient_id.nunique(), "n_unique_patient_episode": len(spine),
                              "n_duplicates": 0, "n_missing_spine_keys": 0, "n_extra_keys": 0,
                              "structural_discrepancies": 0, "n_inherited_spine_columns": 0}]
    mismatches: list[dict] = []
    discrepancies: list[dict] = []
    for name in ["pop", "labs", "overlap", "pros", "extended_clinical"]:
        clean, summary, key_qc, structural_qc = validate_source(spine, raw_sources[name], name)
        validated[name] = clean
        summaries.append(summary)
        mismatches.extend(key_qc)
        discrepancies.extend(structural_qc)

    validate_overlap_contract(validated["overlap"])

    registry = build_variable_registry(validated)
    pop_legacy = registry.loc[(registry.source == "pop") & (registry.role == "LEGACY"), "variable"].tolist()
    if pop_legacy:
        raise CurationContractError(
            "pop source contains deprecated ESSPRI proxy/sensitivity columns; rerun "
            f"01_pop_distribution.py with the observed-only contract. Examples: {pop_legacy[:10]}"
        )
    unclassified = registry.loc[registry.role.eq("UNCLASSIFIED")]
    if fail_closed and not unclassified.empty:
        details = unclassified[["source", "variable", "dtype", "n_nonmissing"]].to_dict("records")
        raise CurationContractError(f"unclassified upstream variables: {details[:20]}")
    verify_aliases(validated, spine, registry)
    redundancy_audit = build_redundancy_audit(validated, spine)

    # Only the explicit structural contract seeds the master -- never spine.copy().
    analytic = spine[STRUCTURAL_COLUMNS].copy()
    analytic_order = ["clinical_spine", "pop", "overlap", "extended_clinical", "pros", "labs"]
    analytic_sources = {name: validated[name] for name in analytic_order}
    analytic = _merge_partition(analytic, analytic_sources, registry, "ANALYTIC")
    context = spine[KEYS + ["clinical_anchor_date"]].copy()
    context = _merge_partition(context, validated, registry, "CONTEXT")
    labs_normalised = validated["labs"].reset_index(drop=True)
    coverage = build_coverage(analytic, context, labs_normalised)

    spine_keys = set(map(tuple, spine[KEYS].itertuples(index=False, name=None)))
    for label, frame in {"analytic": analytic, "context": context}.items():
        keys = set(map(tuple, frame[KEYS].itertuples(index=False, name=None)))
        if len(frame) != len(spine) or frame.duplicated(KEYS).any() or keys != spine_keys:
            raise AssertionError(f"{label} dataset does not preserve the clinical spine")
        bad = [c for c in frame if c.endswith(("_x", "_y"))]
        if bad:
            raise AssertionError(f"{label} dataset has unexpected merge columns: {bad}")
    forbidden = [c for c in analytic if c in KNOWN_ALIASES or c.startswith(("previous_", "delta_")) or _legacy(c)]
    if forbidden:
        raise AssertionError(f"analytic master contains excluded variables: {forbidden}")
    return CuratedBuild(analytic, context, coverage, registry, summaries, mismatches, discrepancies, redundancy_audit)


def build_integrated(clinical_spine: pd.DataFrame, pop: pd.DataFrame, labs: pd.DataFrame,
                     overlap: pd.DataFrame, pros: pd.DataFrame,
                     extended_clinical: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Compatibility API returning the new analytic master and source summaries."""
    build = build_curated(clinical_spine, pop, labs, overlap, pros, extended_clinical)
    return build.analytic, build.source_summaries[1:]
