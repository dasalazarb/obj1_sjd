"""Descriptive summaries for the analysis."""

from __future__ import annotations

import pandas as pd
import common


def write_table1(baseline: pd.DataFrame) -> None:
    labels = {
        "baseline_anti_ro_ssa": "Anti-Ro/SSA positive",
        "baseline_anti_la_ssb": "Anti-La/SSB positive",
        "baseline_ana": "ANA positive",
        "baseline_rf": "Rheumatoid factor positive",
        "baseline_cryoglobulinemia": "Cryoglobulinemia",
        "baseline_low_c4": "Low C4",
        "baseline_leukopenia": "Leukopenia",
    }
    rows = []
    for col, label in labels.items():
        values = (
            baseline[col].astype("boolean")
            if col in baseline
            else pd.Series(pd.array([pd.NA] * len(baseline), dtype="boolean"))
        )
        n = int(values.notna().sum())
        rows.append(
            {
                "section": "Serologic characteristics",
                "variable": label,
                "value": (
                    f"{int(values.sum(skipna=True))} ({100 * values.mean():.1f}%)"
                    if n
                    else "NA"
                ),
                "n_total_cohort": len(baseline),
                "n_tested": n,
                "n_interpretable": n,
                "missing_n": int(values.isna().sum()),
                "unclassified_n": 0,
                "denominator_type": "20b baseline interpretable",
            }
        )
    path = common.BLOCKA_TABLES_DIR / "01_serological_profile" / "01_table1_overall.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if "section" in old:
        old = old[old.section.ne("Serologic characteristics")]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True, sort=False).to_csv(
        path, index=False
    )
