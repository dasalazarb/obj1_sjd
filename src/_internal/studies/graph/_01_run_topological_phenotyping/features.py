"""Baseline Graph feature selection and manifest."""

from __future__ import annotations

import logging
import re
import numpy as np
import pandas as pd
from src.studies.graph import _lab_contract as LAB
from src.studies.graph import _feature_catalog as CATALOG


PRO_FEATURES = ("sf36_pcs", "sf36_mcs", "profad_total", "mdafs_global")
OVERLAP_FEATURES = ("overlap_baseline",)
EXPECTED_LAB_AUDIT = ("anti_ro_ssa", "anti_la_ssb", "ana", "rheumatoid_factor",
                      "cryoglobulin", "complement_c3", "complement_c4", "igg",
                      "iga", "igm", "esr", "crp")
GRAPH_COLUMNS = {
    **{feature: (f"pro__{feature}", feature) for feature in PRO_FEATURES},
    "overlap_baseline": ("ovl__status", "overlap_status", "overlap_baseline"),
}
LEAKAGE_PATTERNS = ("ever_positive", "through_episode", "future", "next_",
                    "delta_", "previous_", "time_to_", "post_baseline")
UNKNOWN_CATEGORIES = {"", "unknown", "not reported", "not_reported", "n/a", "na",
                      "uninterpretable", "indeterminate", "not tested", "not_tested"}
BINARY_PAIRS = ({"positive", "negative"}, {"pos", "neg"},
                {"reactive", "nonreactive"}, {"detected", "not detected"},
                {"present", "absent"}, {"high", "normal"}, {"low", "normal"})
BINARY_POSITIVE = {"positive", "pos", "reactive", "detected", "present", "high", "low"}


def normalize_clinical_category(value: object) -> str | None:
    """Normalize a reported category without treating missing/unknown as a result."""
    if pd.isna(value):
        return None
    normalized = re.sub(r"\s+", " ", str(value).strip().lower()).replace("non-reactive", "nonreactive")
    return None if normalized in UNKNOWN_CATEGORIES else normalized


def _category_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value).strip("_")


def _candidate_source_column(row: object) -> str:
    primary = str(getattr(row, "primary_result_source", "")).strip().lower()
    field = {
        "reference_status_column": "reference_status_column",
        "reference_status_categorical": "reference_status_column",
        "text_column": "text_column", "text_categorical": "text_column",
        "value_column": "value_column", "value_numeric": "value_column",
        "value_categorical": "value_column",
    }.get(primary, "value_column" if getattr(row, "graph_candidate_status", "") == "include_numeric" else "")
    value = getattr(row, field, "") if field else ""
    return "" if pd.isna(value) else str(value).strip()


def _graph_source_column(frame: pd.DataFrame, feature: str) -> str | None:
    """Prefer public Step-10 columns while retaining legacy input support."""
    return next((column for column in GRAPH_COLUMNS.get(feature, (feature,))
                 if column in frame), None)


def canonical_lab_name(lab: str) -> str:
    """Normalize the optional public namespace, preserving compound lab names."""
    return lab.strip().lower().removeprefix("lab__")


def _build_legacy_feature_manifest(baseline: pd.DataFrame, candidates: pd.DataFrame,
                           minimum_coverage: float, feature_policy: str = "legacy_with_overlap",
                           graph_release_id: str | None = None) -> tuple[pd.DataFrame, dict[str, pd.Series], dict[str, str], pd.DataFrame]:
    LAB.validate_candidate_rows(baseline, candidates)
    if feature_policy not in LAB.FEATURE_POLICIES:
        raise LAB.LabContractError("CONTRACT_MISMATCH", f"Unknown feature policy {feature_policy}")
    if "patient_id" in baseline and baseline.patient_id.duplicated().any():
        raise LAB.LabContractError("CONTRACT_MISMATCH", "Baseline coverage requires one row per patient")
    if not 0 <= minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be in [0, 1]")
    rows: list[dict] = []
    audits: list[dict] = []
    values: dict[str, pd.Series] = {}
    lab_names: dict[str, str] = {}
    denominator = len(baseline)

    for candidate in candidates.itertuples(index=False):
        lab = str(candidate.lab).strip()
        status = str(candidate.graph_candidate_status).strip()
        hint = str(candidate.graph_encoding_hint).strip()
        source_column = str(candidate.source_column) if pd.notna(candidate.source_column) else ""
        approved = status in {"include_numeric", "include_categorical"}
        found = bool(source_column and source_column in baseline)
        leakage = any(pattern in source_column.lower() for pattern in LEAKAGE_PATTERNS)
        raw = baseline[source_column] if found else pd.Series(np.nan, index=baseline.index)
        normalized = raw.map(normalize_clinical_category) if status == "include_categorical" else raw
        nonmissing = int(normalized.notna().sum())
        coverage = nonmissing / denominator if denominator else 0.0
        unique = int(normalized.nunique(dropna=True))
        feature_series: dict[str, pd.Series] = {}
        representation = "numeric" if status == "include_numeric" else hint
        reason = ""
        if not approved:
            reason = "review_before_graph_not_approved" if status == "review_before_graph" else "candidate_not_approved"
        elif leakage:
            reason = "temporal_leakage_risk"
        elif not found:
            reason = "candidate_source_column_missing"
            logging.warning("Approved Graph lab %s skipped: source column %r is missing", lab, source_column)
        elif not nonmissing:
            reason = "no_observed_baseline_data"
        elif unique < 2:
            reason = "no_baseline_variability"
        elif status == "include_numeric":
            numeric = pd.to_numeric(raw, errors="coerce")
            nonmissing = int(numeric.notna().sum()); coverage = nonmissing / denominator if denominator else 0.0
            unique = int(numeric.nunique(dropna=True))
            if not nonmissing:
                reason = "no_observed_numeric_baseline_data"
            elif unique < 2:
                reason = "no_baseline_variability"
            elif coverage < minimum_coverage:
                reason = "below_minimum_baseline_coverage"
            else:
                feature_series[f"{lab}__value"] = numeric.astype(float)
        elif coverage < minimum_coverage:
            reason = "below_minimum_baseline_coverage"
        elif hint == "binary":
            categories = set(normalized.dropna().unique())
            if len(categories) != 2 or categories not in BINARY_PAIRS:
                reason = "invalid_binary_clinical_categories"
            else:
                feature_series[f"{lab}__binary"] = normalized.map(
                    lambda value: np.nan if value is None else float(value in BINARY_POSITIVE))
        else:
            reason = "unsupported_graph_encoding_hint"

        if feature_series:
            for feature, series in feature_series.items():
                values[feature] = series
                lab_names.setdefault(canonical_lab_name(lab), feature)
                rows.append({"feature": feature, "family": "lab", "source": "pharma_00_graph_lab_candidates",
                             "lab": lab, "representation_type": representation,
                             "graph_candidate_status": status, "graph_encoding_hint": hint,
                             "source_column": source_column, "n_nonmissing_baseline": int(series.notna().sum()),
                             "pct_nonmissing_baseline": float(series.notna().mean()),
                             "n_unique_baseline": int(series.nunique(dropna=True)), "included": True,
                             "exclusion_reason": ""})
        else:
            rows.append({"feature": source_column or lab, "family": "lab", "source": "pharma_00_graph_lab_candidates",
                         "lab": lab, "representation_type": representation,
                         "graph_candidate_status": status, "graph_encoding_hint": hint,
                         "source_column": source_column, "n_nonmissing_baseline": nonmissing,
                         "pct_nonmissing_baseline": coverage, "n_unique_baseline": unique,
                         "included": False, "exclusion_reason": reason})
        audits.append({"lab": lab, "graph_candidate_status": status, "graph_encoding_hint": hint,
                       "primary_result_source": getattr(candidate, "primary_result_source", ""),
                       "source_column": source_column, "source_column_found": found,
                       "baseline_nonmissing": nonmissing, "baseline_coverage": coverage,
                       "final_graph_feature_names": " | ".join(feature_series),
                       "included_in_graph": bool(feature_series), "exclusion_reason": reason})

    fixed = [(column, "pro", "integrated_master") for column in PRO_FEATURES]
    fixed += [(column, "overlap", "integrated_master") for column in OVERLAP_FEATURES]
    fixed += [("age_dx", "age_at_diagnosis", "blockA_11_integrated_baseline_characterization")]
    for column, family, source in fixed:
        source_column = _graph_source_column(baseline, column)
        found = source_column is not None
        if column == "overlap_baseline" and source_column in {"ovl__status", "overlap_status"}:
            # Derive the baseline indicator from the official episode's state;
            # unclassifiable/unknown states must remain missing, not negative.
            status = baseline[source_column].astype("string").str.strip().str.lower()
            numeric = status.map({"overlap": 1., "glandular_only": 0.,
                                  "extraglandular_only": 0., "neither": 0.})
            evaluable = next((name for name in ("ovl__evaluable", "overlap_evaluable")
                              if name in baseline), None)
            if evaluable:
                numeric = numeric.where(baseline[evaluable].eq(True).fillna(False))
        else:
            numeric = (pd.to_numeric(baseline[source_column], errors="coerce") if found
                       else pd.Series(np.nan, index=baseline.index))
        nonmissing, unique = int(numeric.notna().sum()), int(numeric.nunique(dropna=True))
        reason = ("source_column_missing" if not found else
                  "no_observed_baseline_data" if not nonmissing else
                  "no_baseline_variability" if unique < 2 else "")
        if column == "overlap_baseline" and feature_policy == "without_overlap":
            reason = "excluded_by_feature_policy_without_overlap"
        included = not reason
        if included:
            values[column] = numeric.astype(float)
        rows.append({"feature": column, "family": family, "source": source, "lab": "",
                     "representation_type": "numeric", "graph_candidate_status": "",
                     "graph_encoding_hint": "", "source_column": source_column or column,
                     "n_nonmissing_baseline": nonmissing,
                     "pct_nonmissing_baseline": nonmissing / denominator if denominator else 0.0,
                     "n_unique_baseline": unique, "included": included, "exclusion_reason": reason})
    metadata = candidates.set_index("lab")
    for row in rows + audits:
        lab = row.get("lab", "")
        source = metadata.loc[lab] if lab in metadata.index else {}
        row.update(pharma_contract_version=LAB.PROFILE_VERSION,
                   clinically_approved=source.get("clinically_approved", ""),
                   eligibility_reason=source.get("eligibility_reason", ""),
                   feature_policy=feature_policy, graph_release_id=graph_release_id)
        if lab:
            raw = baseline[row["source_column"]] if row["source_column"] in baseline else pd.Series(dtype=float)
            row["n_before_cast"] = int(raw.notna().sum())
            row["n_after_cast"] = row.get("baseline_nonmissing", row.get("n_nonmissing_baseline", 0))
            row["approved_by_pharma00"] = source.get("graph_candidate_status") in {"include_numeric", "include_categorical"}
            row["present_in_baseline"] = bool(raw.notna().any())
            row["passed_baseline_coverage"] = row.get("baseline_coverage", row.get("pct_nonmissing_baseline", 0)) >= minimum_coverage
        if row.get("feature") == "age_dx":
            row["temporal_lineage_status"] = "temporal_lineage_unverified"
    audit_frame = pd.DataFrame(audits)
    if audit_frame.empty:
        audit_frame = pd.DataFrame(columns=["lab", "graph_candidate_status", "graph_encoding_hint",
            "source_column", "source_column_found", "baseline_nonmissing", "baseline_coverage",
            "final_graph_feature_names", "included_in_graph", "exclusion_reason",
            "pharma_contract_version", "clinically_approved", "eligibility_reason",
            "feature_policy", "graph_release_id"])
    return pd.DataFrame(rows), values, lab_names, audit_frame


def build_feature_manifest(baseline, candidates, minimum_coverage, feature_policy=None,
                           graph_release_id=None, *, analysis_mode="exploratory", metadata=None, source_hash=""):
    # Discovery defaults to the shared expanded contract. The explicit None
    # path is retained only for archived, clinically reviewed v2 consumers.
    if analysis_mode is None:
        return _build_legacy_feature_manifest(baseline, candidates, minimum_coverage,
            feature_policy=feature_policy or "legacy_with_overlap", graph_release_id=graph_release_id)
    return CATALOG.build_catalog(baseline, candidates, minimum_coverage,
        analysis_mode=analysis_mode, feature_policy=feature_policy or "phenotype_independent", metadata=metadata, source_hash=source_hash)
