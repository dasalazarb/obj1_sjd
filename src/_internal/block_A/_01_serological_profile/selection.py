"""Deduplication and representative analyte selection by episode."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from .harmonization import (
    _comparable_unit,
    classify_result_rows,
    INVALID_MAPPING,
    _is_invalid_nonresult,
    _normal_unit,
    _reference_status,
    _text,
    _value_type,
)
from .schema import ANALYTE_KEY, _bool, _coerce_analyte_output_schema, _column, KEY, _slug


def _mapping_valid(labs: pd.DataFrame) -> pd.Series:
    status = _column(labs, "semantic_mapping_status").astype("string").str.strip()
    # Missing mapping status is not evidence of a valid upstream mapping.
    return status.notna() & ~status.str.contains(INVALID_MAPPING, na=True)


def _add_lab_id(labs: pd.DataFrame) -> pd.DataFrame:
    """Add canonical-or-provenance lab identity without changing source fields."""
    out = labs.copy()
    canonical = _column(out, "canonical_analyte").astype("string")
    order = _column(out, "order_name_original").map(_slug)
    observation = _column(out, "cluster_name_original").map(_slug)
    fallback = (order + "__" + observation).astype("string")
    fallback = fallback.where(order.ne("") & observation.ne(""), pd.NA)
    out["lab_id"] = canonical.where(canonical.notna(), fallback)
    return out


def _logical_id(row: pd.Series) -> str:
    order = _text(row, "order_identifier")
    if order:
        return "order:" + order
    specimen = _text(row, "specimen_datetime")
    assay = _text(row, "assay")
    if specimen and assay:
        return f"specimen-assay:{specimen}|{assay}"
    order_name, cluster = (
        _text(row, "order_name_original"),
        _text(row, "cluster_name_original"),
    )
    if specimen and order_name and cluster:
        return f"specimen-order-cluster:{specimen}|{order_name}|{cluster}"
    # No strong identity evidence: retain the row as a separate measurement.
    return f"row:{row.name}"


def _prepare_selection(group: pd.DataFrame) -> pd.DataFrame:
    work = group.copy()
    work["_logical_id"] = work.apply(_logical_id, axis=1)
    status = _column(work, "result_status", "").astype("string").str.lower()
    work["_status_rank"] = np.select(
        [
            status.str.contains("final|verified", na=False).to_numpy(dtype=bool, na_value=False),
            status.str.contains("prelim", na=False).to_numpy(dtype=bool, na_value=False),
        ],
        [0, 2],
        default=1,
    )
    return work


def _deduplicate(group: pd.DataFrame, *, prepared: bool = False) -> pd.DataFrame:
    work = group if prepared else _prepare_selection(group)
    # Sorting remains local to each episode/analyte; ties preserve source order.
    if len(work) <= 1:
        return work
    work = work.sort_values(["_logical_id", "_status_rank"], kind="stable")
    return work.drop_duplicates("_logical_id", keep="first")


def _signature(row: pd.Series) -> tuple[Any, ...]:
    kind = _value_type(row)
    if kind == "exact_numeric":
        value = pd.to_numeric(
            pd.Series([row.get("result_numeric_exact")]), errors="coerce"
        ).iloc[0]
    elif kind == "censored_numeric":
        value = (
            _text(row, "result_operator"),
            pd.to_numeric(
                pd.Series([row.get("result_numeric_bound")]), errors="coerce"
            ).iloc[0],
        )
    else:
        value = (_text(row, "result_text") or _text(row, "result_raw")).casefold()
    return kind, value, _normal_unit(row.get("unit"))


def _semantic_signature(row: pd.Series) -> tuple[Any, ...]:
    """Represent meaning, without treating repeated exact values as categories."""
    kind = _value_type(row)
    if kind == "qualitative":
        status = _reference_status(row)
        return (kind, status) if status != "uninterpretable" else _signature(row)[:2]
    if kind == "censored_numeric":
        return _signature(row)[:2]
    return (kind,)


def select_episode_analytes(
    usable: pd.DataFrame, spine: pd.DataFrame
) -> tuple[pd.DataFrame, set[int]]:
    anchor = spine.set_index(KEY)
    rows: list[dict[str, Any]] = []
    conflict_record_ids: set[int] = set()
    if usable.empty:
        return _coerce_analyte_output_schema(pd.DataFrame(rows)), conflict_record_ids
    prepared = _prepare_selection(usable)
    prepared["_selection_invalid"], prepared["_selection_type"] = classify_result_rows(prepared)
    for key, original in prepared.groupby(ANALYTE_KEY, sort=False, dropna=False):
        group = _deduplicate(original, prepared=True)
        invalid_mask = group["_selection_invalid"]
        interpretable = group.loc[~invalid_mask].copy()
        candidates = interpretable if not interpretable.empty else group
        distances = pd.to_numeric(group["days_from_clinical_anchor"], errors="coerce")
        candidate_distances = distances.reindex(candidates.index)
        minimum = (
            candidate_distances.abs().min()
            if candidate_distances.notna().any()
            else np.nan
        )
        nearest = (
            candidates[candidate_distances.abs().eq(minimum)].copy()
            if pd.notna(minimum)
            else candidates.copy()
        )
        # At equal absolute distance, anchor-day/pre-anchor evidence precedes post-anchor.
        pre = pd.to_numeric(nearest["days_from_clinical_anchor"], errors="coerce").le(0)
        if pre.any():
            nearest = nearest[pre].copy()

        value_types = candidates["_selection_type"]
        nearest_types = nearest["_selection_type"]
        exact = pd.to_numeric(
            _column(candidates, "result_numeric_exact"), errors="coerce"
        )
        exact_rows = candidates[value_types.eq("exact_numeric")].copy()
        comparable_units = {_comparable_unit(x) for x in exact_rows.get("unit", pd.Series(dtype="object")).dropna()}
        comparable_units.discard(pd.NA)
        unit_conflict = len(comparable_units) > 1
        repeated_numeric = len(exact_rows) >= 2 and not unit_conflict

        # Numeric variation is not semantic disagreement.  Censored observations
        # remain distinct, and mixed/categorical states must agree exactly.
        if (
            nearest_types.eq("exact_numeric").all()
            or nearest_types.eq("invalid_nonresult").all()
        ) and not unit_conflict:
            result_conflict = False
        else:
            semantic_signatures = {
                _semantic_signature(row) for _, row in nearest.iterrows()
            }
            result_conflict = len(semantic_signatures) > 1
        conflict = bool(unit_conflict or result_conflict)
        # Administrative placeholders would have produced a semantic conflict
        # only when at least one genuine result remains to supersede them.
        conflict_resolved_by_filter = bool(
            invalid_mask.any() and not interpretable.empty and not conflict
        )
        if conflict:
            conflict_record_ids.update(
                original["_lab_record_id"].dropna().astype(int).tolist()
            )

        chosen = nearest.sort_values(["lab_date"], kind="stable").iloc[0]
        value_type = chosen["_selection_type"]
        nearest_exact = pd.to_numeric(
            _column(nearest[nearest_types.eq("exact_numeric")], "result_numeric_exact"),
            errors="coerce",
        ).dropna()
        repeated_nearest = len(nearest_exact) >= 2 and not conflict
        selected_numeric = (
            nearest_exact.median()
            if value_type == "exact_numeric" and not conflict and len(nearest_exact)
            else np.nan
        )
        text_value = _text(chosen, "result_text") or (
            _text(chosen, "result_raw")
            if value_type in {"qualitative", "uninterpretable", "invalid_nonresult"}
            else ""
        )
        compatible = exact if repeated_numeric else exact.iloc[0:0]
        spine_row = anchor.loc[(key[0], key[1])]
        if conflict:
            selection_status = "conflict"
        elif repeated_nearest:
            selection_status = "selected_repeated_numeric_median"
        elif value_type == "qualitative":
            selection_status = "selected_qualitative"
        elif value_type == "censored_numeric":
            selection_status = "selected_censored"
        elif value_type == "uninterpretable":
            selection_status = "selected_uninterpretable"
        elif value_type == "invalid_nonresult":
            selection_status = "selected_invalid_nonresult"
        else:
            selection_status = "selected_single"
        rows.append({
            "patient_id": key[0], "clinical_episode_id": key[1],
            "clinical_anchor_date": spine_row.get("clinical_anchor_date"),
            "clinical_visit_number": spine_row.get("clinical_visit_number", spine_row.get("visit_number", pd.NA)),
            "clinical_visit": spine_row.get("clinical_visit", pd.NA),
            "visit_type": spine_row.get("visit_type", pd.NA),
            "episode_start_date": spine_row.get("episode_start_date", pd.NaT),
            "episode_end_date": spine_row.get("episode_end_date", pd.NaT),
            "lab_id": key[2],
            "canonical_analyte": chosen.get("canonical_analyte"),
            "order_name_original": chosen.get("order_name_original"),
            "cluster_name_original": chosen.get("cluster_name_original"),
            "lab_family": chosen.get("lab_family"),
            "analytic_role": chosen.get("analytic_role"), "selected_lab_date": chosen.get("lab_date"),
            "selected_days_from_clinical_anchor": chosen.get("days_from_clinical_anchor"),
            "selected_value_type": value_type, "selected_value_numeric": selected_numeric,
            "selected_operator": chosen.get("result_operator") if value_type == "censored_numeric" and not conflict else pd.NA,
            "selected_numeric_bound": chosen.get("result_numeric_bound") if value_type == "censored_numeric" and not conflict else np.nan,
            "selected_value_text": text_value if not conflict else pd.NA,
            "selected_reported_interpretation": chosen.get("reported_interpretation") if not conflict else pd.NA,
            "selected_unit": chosen.get("unit") if not unit_conflict else pd.NA,
            "selected_reference_range_raw": chosen.get("reference_range_raw"),
            "selected_reference_low": chosen.get("reference_low"), "selected_reference_high": chosen.get("reference_high"),
            "selected_reference_operator": chosen.get("reference_operator"), "selected_reference_bound": chosen.get("reference_bound"),
            "selected_reference_status": _reference_status(chosen) if not conflict else pd.NA,
            "n_measurements_in_episode": len(group),
            "n_valid_measurements_in_episode": int((~invalid_mask).sum()),
            "same_day_multiple_measurements": bool(len(nearest) > 1 and minimum == 0),
            "same_day_conflict": bool(result_conflict and len(nearest) > 1 and minimum == 0),
            "repeated_numeric_measurement": bool(repeated_numeric),
            "unit_conflict": bool(unit_conflict), "true_result_conflict": bool(result_conflict),
            "result_conflict": bool(conflict), "selection_status": selection_status,
            "selected_episode_match_method": chosen.get("episode_match_method"),
            "invalid_tokens_filtered_from_competition": bool(invalid_mask.any()),
            "conflict_resolved_by_invalid_token_filter": conflict_resolved_by_filter,
            "source_protocol": chosen.get("source_protocol"),
            "episode_numeric_min": compatible.min() if compatible.notna().any() else np.nan,
            "episode_numeric_max": compatible.max() if compatible.notna().any() else np.nan,
            "episode_numeric_median": compatible.median() if compatible.notna().any() else np.nan,
            "episode_numeric_range": compatible.max() - compatible.min() if compatible.notna().any() else np.nan,
        })
    return _coerce_analyte_output_schema(pd.DataFrame(rows)), conflict_record_ids


def eligible_matched_labs(labs: pd.DataFrame) -> pd.Series:
    """Select the source observations used by Step 01 episode history."""
    return (
        _bool(labs["result_valid_for_analysis"])
        & labs["matched_clinical_episode_id"].notna()
        & ~_bool(labs["episode_match_ambiguous"])
    )
