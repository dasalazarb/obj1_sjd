"""Quality checks and diagnostic summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
from .classification import label_visit, unclassifiable_reason
from .summaries import POP_ORDER


def describe_baseline_unclassifiable(baseline: pd.DataFrame) -> pd.DataFrame:
    """Summarize ESSDAI/ESSPRI availability for patients unclassifiable at baseline."""
    unclassifiable = baseline[baseline["pop_status"] == "Unclassifiable"].copy()
    if unclassifiable.empty:
        return pd.DataFrame(
            columns=[
                "patient_id",
                "baseline_date",
                "essdai_total",
                "esspri_total",
                "essdai_baseline_status",
                "esspri_baseline_status",
                "unclassifiable_reason",
            ]
        )

    unclassifiable["essdai_baseline_status"] = np.where(
        unclassifiable["essdai_total"].notna(),
        "available",
        "missing",
    )
    unclassifiable["esspri_baseline_status"] = np.where(
        unclassifiable["esspri_total"].notna(),
        "available",
        "missing",
    )

    conditions = [
        unclassifiable["essdai_total"].isna() & unclassifiable["esspri_total"].isna(),
        unclassifiable["essdai_total"].isna() & unclassifiable["esspri_total"].notna(),
        unclassifiable["essdai_total"].notna() & unclassifiable["esspri_total"].isna(),
    ]
    reasons = [
        "missing ESSDAI and ESSPRI at baseline",
        "missing ESSDAI at baseline",
        "missing ESSPRI at baseline with ESSDAI <5",
    ]
    unclassifiable["unclassifiable_reason"] = np.select(
        conditions,
        reasons,
        default="not classifiable by ESSDAI/ESSPRI rule",
    )
    return unclassifiable[
        [
            "patient_id",
            "baseline_date",
            "essdai_total",
            "esspri_total",
            "essdai_baseline_status",
            "esspri_baseline_status",
            "unclassifiable_reason",
        ]
    ]


def describe_visit_unclassifiable(longitudinal: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    unclassifiable = longitudinal[longitudinal["pop_status"] == "Unclassifiable"].copy()
    unclassifiable["unclassifiable_reason"] = unclassifiable.apply(unclassifiable_reason, axis=1) if not unclassifiable.empty else pd.Series(dtype="string")
    if unclassifiable.empty:
        reason_counts = pd.DataFrame(columns=["visit_number", "time_point_label", "unclassifiable_reason", "n_visits", "pct_unclassifiable_visits"])
    else:
        total_by_visit = unclassifiable.groupby("visit_number").size()
        reason_counts = (
            unclassifiable.groupby(["visit_number", "unclassifiable_reason"])
            .size()
            .rename("n_visits")
            .reset_index()
        )
        reason_counts["time_point_label"] = reason_counts["visit_number"].map(label_visit)
        reason_counts["pct_unclassifiable_visits"] = reason_counts.apply(
            lambda row: 100 * row["n_visits"] / total_by_visit.loc[row["visit_number"]], axis=1
        )
        reason_counts = reason_counts[["visit_number", "time_point_label", "unclassifiable_reason", "n_visits", "pct_unclassifiable_visits"]]
    return reason_counts, unclassifiable


def build_by_visit_qc(longitudinal: pd.DataFrame, outside: int, warnings: list[str]) -> dict:
    denom = longitudinal.groupby("visit_number")["patient_id"].count()
    return {
        "n_visits_max": int(longitudinal["visit_number"].max()) if not longitudinal.empty else 0,
        "denominators_by_visit_number": {str(k): int(v) for k, v in denom.items()},
        "pop_counts_by_visit_number": {str(k): v.value_counts().reindex(POP_ORDER, fill_value=0).to_dict() for k, v in longitudinal.groupby("visit_number")["pop_status"]},
        "unclassifiable_counts_by_visit_number": {str(k): int((g["pop_status"] == "Unclassifiable").sum()) for k, g in longitudinal.groupby("visit_number")},
        "essdai_missing_by_visit_number": {str(k): int(g["essdai_total"].isna().sum()) for k, g in longitudinal.groupby("visit_number")},
        "esspri_missing_by_visit_number": {str(k): int(g["esspri_total"].isna().sum()) for k, g in longitudinal.groupby("visit_number")},
        "late_followup_sparse_flags": {str(k): bool(v < 10) for k, v in denom.items()},
        "n_plot_points_outside_xlim": outside,
        "warnings": warnings,
    }
