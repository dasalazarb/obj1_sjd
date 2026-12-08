"""Descriptive summaries for the analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.derivations.overlap_flags import EXTRAGLANDULAR_DOMAINS


STATUS_ORDER = [
    "overlap",
    "glandular_only",
    "extraglandular_only",
    "neither",
    "unclassifiable",
]


def pct(n: float, d: float) -> float:
    return float(100 * n / d) if d else np.nan


def overlap_summary(group: pd.DataFrame) -> dict[str, float | int]:
    counts = group["overlap_status"].value_counts()
    n_eval = int(group["overlap_evaluable"].sum())
    result: dict[str, float | int] = {
        "n_patients": int(group["patient_id"].nunique()),
        "n_evaluable": n_eval,
    }
    for status in STATUS_ORDER:
        n = int(counts.get(status, 0))
        denominator = len(group) if status == "unclassifiable" else n_eval
        result[f"n_{status}"] = n
        result[f"pct_{status}"] = pct(n, denominator)
    result["clinical_percentage_denominator"] = (
        "overlap_evaluable (unclassifiable: all patients)"
    )
    return result


def visit_summaries(episodes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    visits = pd.DataFrame(
        [
            {"clinical_visit_number": number, **overlap_summary(group)}
            for number, group in episodes.groupby(
                "clinical_visit_number", dropna=False, sort=True
            )
        ]
    )
    domain_rows = []
    for number, group in episodes.groupby(
        "clinical_visit_number", dropna=False, sort=True
    ):
        for key, meta in EXTRAGLANDULAR_DOMAINS.items():
            evaluable = group[f"eg_{key}_evaluable"]
            active = evaluable.eq(True) & group[meta["active_col"]].eq(True)
            domain_rows.append(
                {
                    "clinical_visit_number": number,
                    "domain": meta["label"],
                    "n_evaluable": int(evaluable.sum()),
                    "n_active": int(active.sum()),
                    "pct_active": pct(active.sum(), evaluable.sum()),
                }
            )
    return visits, pd.DataFrame(domain_rows)


def baseline_summary(baseline: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "measure": status,
            "n": int((baseline["overlap_status"] == status).sum()),
            "denominator": int(baseline["overlap_evaluable"].sum())
            if status != "unclassifiable"
            else len(baseline),
            "pct": pct(
                (baseline["overlap_status"] == status).sum(),
                baseline["overlap_evaluable"].sum()
                if status != "unclassifiable"
                else len(baseline),
            ),
        }
        for status in STATUS_ORDER
    ]
    for key, meta in EXTRAGLANDULAR_DOMAINS.items():
        ev = baseline[f"eg_{key}_evaluable"]
        n = int((baseline[meta["active_col"]].eq(True) & ev.eq(True)).sum())
        rows.append(
            {
                "measure": f"domain_{key}",
                "n": n,
                "denominator": int(ev.sum()),
                "pct": pct(n, ev.sum()),
            }
        )
    return pd.DataFrame(rows)
