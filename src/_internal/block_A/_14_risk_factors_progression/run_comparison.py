"""Comparison with previous progression runs."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from .provenance import sha256_file, _write_csv


def load_run_reference(directories):
    qc = directories["qc"]
    metadata_path = qc / "14_analysis_metadata.json"
    path = qc / "14_dry_run_feasibility.csv"
    if "tables" in directories:
        fitted = directories["tables"] / "14_model_interpretation_summary.csv"
        if fitted.is_file():
            path = fitted
    if not metadata_path.is_file() and not path.is_file():
        return {"status": "reference_unavailable", "metadata": {}, "results": pd.DataFrame()}
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    return {"status": "previous_publication" if metadata else "reference_metadata_unavailable",
        "metadata": metadata, "results": pd.read_csv(path) if path.exists() else pd.DataFrame(),
        "results_sha256": sha256_file(path) if path.exists() else None}


def build_run_comparison(reference, metadata, results):
    old = reference["metadata"]
    identical = bool(old.get("input_sha256", {}).get("integrated") and old.get("input_sha256", {}).get("baseline")) and all(
        old.get("input_sha256", {}).get(name) == metadata["input_sha256"].get(name)
        for name in ("integrated", "baseline", "context", "progression"))
    rows = []
    for name in ("n_baseline_patients", "n_episodes", "n_unique_complete_panel_discordant", "n_articular_negative_subtractions",
                 "n_supported_primary_trajectories", "n_primary_trajectory_fallbacks", "n_failed_primary_cox",
                 "n_valid_primary", "n_primary_family_q_below_005", "n_primary_outcome_wide_q_below_005",
                 "duration_n_available", "code_tree_sha256", "git_commit", "git_branch", "git_diff_sha256", "reproducibility_status"):
        before, after = old.get(name), metadata.get(name)
        if identical and name in {"n_baseline_patients", "n_episodes"} and before is not None and before != after:
            raise ValueError("Unchanged canonical input hashes but cohort/episode count changed")
        delta = after-before if isinstance(before, (float, int)) and isinstance(after, (float, int)) else np.nan
        rows.append({"scope": "run", "metric": name, "before": before, "after": after, "delta": delta,
            "comparison_status": "same_inputs" if identical else reference["status"]})
    fields = ["n_patients", "n_intervals", "n_events", "n_complete_cases", "supported_for_model", "model_status",
        "selected_adjustment_level", "adjustment_covariates", "model_used", "estimate", "standard_error", "ci95_low",
        "ci95_high", "p_value", "q_value_family", "q_value_outcome_wide", "support_reason"]
    keys = ["analysis_type", "predictor", "outcome", "sensitivity", "transform"]
    previous = reference["results"]
    if not previous.empty:
        if previous.duplicated(keys).any() or results.duplicated(keys).any():
            raise ValueError("Run comparison requires one selected row per planned hypothesis")
        # Outer join preserves unavailable/failed hypotheses and new sensitivities.
        joined = previous.reindex(columns=keys + fields).merge(results.reindex(columns=keys + fields),
            on=keys, how="outer", validate="one_to_one", suffixes=("_before", "_after"), indicator=True)
        for _, pair in joined.iterrows():
            for field in fields:
                if (old.get("dry_run") or metadata["dry_run"]) and field in {"model_status", "model_used", "estimate", "standard_error",
                    "ci95_low", "ci95_high", "p_value", "q_value_family", "q_value_outcome_wide"}:
                    continue
                before, after = pair[field+"_before"], pair[field+"_after"]
                delta = after-before if isinstance(before, (float, int)) and isinstance(after, (float, int)) else np.nan
                rows.append({"scope": "hypothesis", **pair[keys].to_dict(), "metric": field,
                    "before": before, "after": after, "delta": delta,
                    "comparison_status": "prefit_only" if metadata["dry_run"] else str(pair["_merge"])})
    return pd.DataFrame(rows)


def write_run_comparison(reference, metadata, results, qc_directory):
    comparison = build_run_comparison(reference, metadata, results)
    _write_csv(comparison, qc_directory/"14_run_comparison_summary.csv")
    note = ("Reference outputs were not available; no productive scientific before/after inference is claimed."
        if reference["status"] == "reference_unavailable" else
        "The previous publication was used for comparison. The CSV records hypothesis-level changes.")
    if reference["metadata"].get("git_worktree_dirty") and not reference["metadata"].get("git_diff_sha256"):
        note += " Reference code was dirty without a diff hash; its commit alone does not identify the generating code."
    (qc_directory/"14_run_comparison.md").write_text(
        "# Step 14 run comparison\n\n" + note + "\n\n" +
        f"Current commit: {metadata['git_commit']}; branch: {metadata['git_branch']}; status: {metadata['reproducibility_status']}.\n\n" +
        f"Code tree SHA-256: {metadata['code_tree_sha256']}. Input hashes and configuration are in 14_analysis_metadata.json.\n\n" +
        ("This is a dry-run: only pre-fit counts/support are compared; no fitted N, effects or p/q changes are asserted.\n\n" if metadata["dry_run"] else
         "All planned hypotheses, including unsupported and failed models, are compared separately from estimator attempts.\n\n") +
        "Review sample/event counts, adjustment, estimator, effect, CI, p, family BH and outcome-wide BH separately. "
        "Other-domains adjustment still predicts subsequent total ESSDAI, not exclusively other-domain progression. "
        "Treatment adjustment is not implemented.\n", encoding="utf-8")
