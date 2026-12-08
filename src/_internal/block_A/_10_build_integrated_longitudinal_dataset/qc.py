"""Quality checks and diagnostic summaries."""

import pandas as pd
from .contracts import CurationContractError, _different, KEYS, _normalise_sex
from .registry import EXTENDED_CLINICAL_PRIMARY_FEATURES


def _aligned(frame: pd.DataFrame, column: str, spine: pd.DataFrame) -> pd.Series:
    """Align one column to authoritative spine order without duplicating key labels."""
    if column not in frame.columns:
        raise CurationContractError(
            f"Column {column!r} not found for alias verification"
        )

    required = list(dict.fromkeys([*KEYS, column]))

    aligned = spine[KEYS].merge(
        frame[required],
        on=KEYS,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    return aligned[column].reset_index(drop=True)


def verify_aliases(sources: dict[str, pd.DataFrame], spine: pd.DataFrame, registry: pd.DataFrame) -> None:
    """Exclude aliases only after their canonical values have been proved equal."""
    aliases = registry.loc[registry.role.eq("DEPRECATED_ALIAS")]
    locations: dict[str, list[tuple[str, pd.DataFrame]]] = {}
    for source, frame in sources.items():
        for column in frame.columns:
            locations.setdefault(column, []).append((source, frame))
    for row in aliases.itertuples(index=False):
        candidates = locations.get(row.alias_of, [])
        if not candidates:
            raise CurationContractError(f"{row.source}.{row.variable} aliases absent canonical {row.alias_of}")
        alias_values = _aligned(sources[row.source], row.variable, spine)
        if not any(not _different(alias_values, _aligned(frame, row.alias_of, spine)).any()
                   for _, frame in candidates):
            raise CurationContractError(
                f"deprecated alias {row.source}.{row.variable} is discordant with {row.alias_of}"
            )


AUDIT_COLUMNS = ["variable_a", "variable_b", "source_a", "source_b", "comparison_level",
                 "n_both_present", "n_equal_after_normalization", "n_discordant", "n_a_only",
                 "n_b_only", "clinical_semantics_equal", "decision", "reason"]


def _comparison(a: pd.Series, b: pd.Series, *, variable_a: str, variable_b: str,
                source_a: str, source_b: str, level: str, decision: str,
                semantics: bool | None, reason: str) -> dict:
    both = a.notna() & b.notna(); equal = both & a.eq(b)
    return {"variable_a": variable_a, "variable_b": variable_b, "source_a": source_a,
            "source_b": source_b, "comparison_level": level,
            "n_both_present": int(both.sum()), "n_equal_after_normalization": int(equal.sum()),
            "n_discordant": int((both & ~a.eq(b)).sum()),
            "n_a_only": int((a.notna() & b.isna()).sum()), "n_b_only": int((a.isna() & b.notna()).sum()),
            "clinical_semantics_equal": semantics, "decision": decision, "reason": reason}


def build_redundancy_audit(sources: dict[str, pd.DataFrame], spine: pd.DataFrame) -> pd.DataFrame:
    """Build aggregate-only semantic comparisons; never emit keys or row values."""
    rows: list[dict] = []
    if "ids__age_at_visit" in spine and "age_baseline" in sources["pros"]:
        age_visit = pd.to_numeric(_aligned(spine, "ids__age_at_visit", spine), errors="coerce")
        age_base = pd.to_numeric(_aligned(sources["pros"], "age_baseline", spine), errors="coerce")
        baseline = spine["is_clinical_baseline"].fillna(False).astype(bool).reset_index(drop=True)
        rows.append(_comparison(age_visit[baseline].reset_index(drop=True), age_base[baseline].reset_index(drop=True),
            variable_a="ids__age_at_visit", variable_b="age_baseline", source_a="clinical_spine", source_b="pros",
            level="clinical_baseline", decision="DISTINCT_TEMPORAL", semantics=False,
            reason="Episode age and baseline-selected age have distinct temporal references; comparison is diagnostic only."))
        varying = spine.assign(_age=age_visit.to_numpy()).groupby("patient_id")["_age"].nunique(dropna=True).gt(1).sum()
        baseline_variation = sources["pros"].assign(_age=age_base.to_numpy()).groupby("patient_id")["_age"].nunique(dropna=True).gt(1).sum()
        rows[-1]["reason"] += (f" Patients with observed visit-age temporal variation: {int(varying)}; "
                               f"patients with non-constant baseline age: {int(baseline_variation)}.")
        if baseline_variation:
            rows[-1].update(decision="CONFLICT", reason=rows[-1]["reason"] +
                            " Possible upstream baseline-covariate failure; values were not coalesced.")
    if "ids__sex" in spine and "sex" in sources["pros"]:
        a = _normalise_sex(_aligned(spine, "ids__sex", spine))
        b = _normalise_sex(_aligned(sources["pros"], "sex", spine))
        probe = _comparison(a, b, variable_a="ids__sex", variable_b="sex", source_a="clinical_spine", source_b="pros",
                            level="episode", decision="EXACT_ALIAS", semantics=True,
                            reason="Compared with documented case/label normalization; PRO representation owns demo__sex.")
        if probe["n_discordant"]:
            probe.update(decision="CONFLICT", clinical_semantics_equal=None,
                         reason="Normalized sex values disagree; no cross-source imputation or coalescing was applied.")
        rows.append(probe)
    candidates = [
        ("sgus_theander_final_score_grade", "sgus_theander_sg_us_final_score_grade", "extended_clinical", "DISTINCT_CLINICAL", "Definitions require upstream codebook confirmation."),
        ("salivary_flow_unstimulated", "salivary_total_unstimulated_flow", "extended_clinical", "DISTINCT_CLINICAL", "Potentially different salivary-flow definitions; retained."),
        ("igg__value", "igg_total__value", "labs", "INSUFFICIENT_EVIDENCE", "Assay and units may differ; retained."),
    ]
    for left, right, source, decision, reason in candidates:
        frame = sources[source]
        if left in frame and right in frame:
            rows.append(_comparison(_aligned(frame, left, spine), _aligned(frame, right, spine),
                variable_a=left, variable_b=right, source_a=source, source_b=source, level="episode",
                decision=decision, semantics=False if decision == "DISTINCT_CLINICAL" else None, reason=reason))
    return pd.DataFrame(rows, columns=AUDIT_COLUMNS)


def build_coverage(analytic: pd.DataFrame, context: pd.DataFrame, labs: pd.DataFrame) -> pd.DataFrame:
    coverage = analytic[KEYS + ["is_clinical_baseline", "clinical_visit_number", "visit_type"]].copy()
    coverage["has_pop_state"] = analytic.get("pop__status", pd.Series(pd.NA, index=analytic.index)).isin(["Pop1", "Pop2", "Pop3"])
    coverage["has_essdai"] = analytic.get("essdai__total", pd.Series(pd.NA, index=analytic.index)).notna()
    coverage["has_esspri_observed"] = analytic.get("esspri__total", pd.Series(pd.NA, index=analytic.index)).notna()
    counts = [c for c in labs if c.endswith("__n_measurements")]
    dates = [c for c in labs if c.endswith("__measurement_date")]
    lab_evidence = (labs[counts].fillna(0).gt(0).any(axis=1) if counts
                    else labs[dates].notna().any(axis=1) if dates else pd.Series(False, index=labs.index))
    lab_coverage = labs[KEYS].copy()
    lab_coverage["has_lab_measurement"] = lab_evidence.to_numpy()
    coverage = coverage.merge(lab_coverage, on=KEYS, how="left", validate="one_to_one")
    context_evidence = context[KEYS].copy()
    context_evidence["has_overlap_data"] = context.get(
        "ovl__evaluable", pd.Series(False, index=context.index)
    ).eq(True).to_numpy()
    evaluability = [c for c in context if c.endswith("_evaluable")]
    context_evidence["has_evaluable_clinical_phenotype"] = (
        context[evaluability].eq(True).any(axis=1).to_numpy() if evaluability else False
    )
    coverage = coverage.merge(context_evidence, on=KEYS, how="left", validate="one_to_one")
    pro = [c for c in ["esspri__total", "pro__sf36_pcs", "pro__sf36_mcs", "pro__profad_total", "pro__mdafs_global"] if c in analytic]
    coverage["has_pro_data"] = analytic[pro].notna().any(axis=1) if pro else False
    extended_evidence = analytic[KEYS].copy()
    evidence_columns = []
    for column in EXTENDED_CLINICAL_PRIMARY_FEATURES:
        public_column = f"ext__{column}"
        holder = context if public_column in context else analytic
        if public_column in holder:
            evidence_column = f"_evidence_{len(evidence_columns)}"
            keyed = holder[KEYS].copy()
            keyed[evidence_column] = (
                holder[public_column].eq(True) if column == "sgus_available" else holder[public_column].notna()
            ).to_numpy()
            extended_evidence = extended_evidence.merge(keyed, on=KEYS, how="left", validate="one_to_one")
            evidence_columns.append(evidence_column)
    extended_evidence["has_extended_clinical_data"] = (
        extended_evidence[evidence_columns].any(axis=1) if evidence_columns else False
    )
    extended_evidence = extended_evidence[KEYS + ["has_extended_clinical_data"]]
    coverage = coverage.merge(extended_evidence, on=KEYS, how="left", validate="one_to_one")
    blocks = ["has_pop_state", "has_lab_measurement", "has_overlap_data", "has_pro_data", "has_extended_clinical_data"]
    coverage["n_integrated_blocks_available"] = coverage[blocks].sum(axis=1).astype("Int64")
    coverage["has_any_curated_clinical_evidence"] = coverage[
        ["has_essdai", "has_esspri_observed", "has_lab_measurement", "has_pro_data",
         "has_extended_clinical_data", "has_evaluable_clinical_phenotype"]
    ].any(axis=1)
    # Raw producer keys may be object dtype while curated keys are string.
    # Merges must not change the public identifier dtype under row permutation.
    for key in KEYS:
        coverage[key] = coverage[key].astype("string")
    return coverage


def build_zero_block_qc(coverage: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return zero-block episodes and their aggregate, non-identifying QC."""
    zero_block = coverage.loc[coverage["n_integrated_blocks_available"].eq(0)].copy()
    baseline = zero_block["is_clinical_baseline"].fillna(False).astype(bool)
    patient_counts = coverage.groupby("patient_id")["n_integrated_blocks_available"].sum(min_count=1)
    summary = {
        "n_zero_block_episodes": int(len(zero_block)),
        "n_zero_block_patients": int(zero_block["patient_id"].nunique()),
        "n_zero_block_clinical_baselines": int(baseline.sum()),
        "n_zero_block_nonbaseline_episodes": int((~baseline).sum()),
        "n_zero_block_with_curated_clinical_evidence": int(
            zero_block.get("has_any_curated_clinical_evidence", pd.Series(False, index=zero_block.index)).eq(True).sum()
        ),
        "n_patients_with_all_episodes_zero_block": int(patient_counts.fillna(0).eq(0).sum()),
        "zero_block_baseline_present": bool(baseline.any()),
    }
    return zero_block, summary


def zero_block_distribution(zero_block: pd.DataFrame, column: str) -> pd.DataFrame:
    output_columns = [column, "n_zero_block_episodes", "pct_zero_block_episodes"]
    if column not in zero_block:
        return pd.DataFrame(columns=output_columns)
    output = zero_block.groupby(column, dropna=False).size().rename("n_zero_block_episodes").reset_index()
    output["pct_zero_block_episodes"] = output["n_zero_block_episodes"].div(len(zero_block)).mul(100) if len(zero_block) else 0.0
    return output[output_columns]


def overlap_tristate_qc(analytic: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    """Aggregate, non-identifying True/False/NA and evaluability metrics."""
    joined = analytic.merge(context, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_context"))
    flags = [c for c in joined if c in {"ovl__glandular_active", "ovl__extraglandular_active", "ovl__active"}
             or (c.startswith("essdai__") and c.endswith("_active"))]
    rows = []
    for flag in flags:
        values = joined[flag].astype("boolean")
        eval_col = flag.removesuffix("_active") + "_evaluable"
        evaluable = joined[eval_col].astype("boolean") if eval_col in joined else values.notna().astype("boolean")
        rows.append({
            "variable": flag, "n_rows": len(joined),
            "n_true": int(values.eq(True).sum()), "n_false": int(values.eq(False).sum()),
            "n_missing": int(values.isna().sum()), "n_evaluable": int(evaluable.eq(True).sum()),
            "n_not_evaluable": int(evaluable.ne(True).fillna(True).sum()),
        })
    return pd.DataFrame(rows)
