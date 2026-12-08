"""Glandular and domain association estimates."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
from src.derivations.overlap_flags import EXTRAGLANDULAR_DOMAINS
from .summaries import pct


def _ratio_ci(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    if (a + b) == 0 or (c + d) == 0:
        return np.nan, np.nan, np.nan
    r1, r0 = a / (a + b), c / (c + d)
    if c == 0:
        return (np.inf if r1 > 0 else np.nan), np.nan, np.nan
    if a == 0:
        return 0.0, np.nan, np.nan
    pr = r1 / r0
    se = np.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    return (
        pr,
        float(np.exp(np.log(pr) - 1.96 * se)),
        float(np.exp(np.log(pr) + 1.96 * se)),
    )


def _bh_fdr(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply Benjamini-Hochberg once to the non-missing p-values."""
    out = frame.copy()
    out["q_value_BH_FDR"] = np.nan
    pvals = out.loc[out.p_value.notna(), "p_value"].sort_values()
    if not pvals.empty:
        adjusted = (
            (pvals * len(pvals) / np.arange(1, len(pvals) + 1))[::-1]
            .cummin()[::-1]
            .clip(upper=1)
        )
        out.loc[adjusted.index, "q_value_BH_FDR"] = adjusted
    return out


def _wilson(events: int, total: int) -> tuple[float, float]:
    if not total:
        return np.nan, np.nan
    proportion, z = events / total, 1.959963984540054
    denominator = 1 + z**2 / total
    centre = (proportion + z**2 / (2 * total)) / denominator
    half_width = (
        z * np.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2))
        / denominator
    )
    return float(centre - half_width), float(centre + half_width)


def binary_exposure_domain_associations(
    baseline: pd.DataFrame,
    exposure_col: str,
    exposure_evaluable_col: str,
    exposure_label: str,
    analysis_tier: str,
    apply_fdr: bool = True,
) -> pd.DataFrame:
    """Generic complete-case 2x2 analysis preserving tri-state missingness."""
    rows = []
    exposure_known = baseline[exposure_col].notna()
    if exposure_evaluable_col != exposure_col:
        exposure_known &= baseline[exposure_evaluable_col].eq(True)
    for key, meta in EXTRAGLANDULAR_DOMAINS.items():
        outcome_known = baseline[f"eg_{key}_evaluable"].eq(True) & baseline[meta["active_col"]].notna()
        data = baseline[exposure_known & outcome_known]
        exposure = data[exposure_col].astype(bool)
        outcome = data[meta["active_col"]].astype(bool)
        a = int((exposure & outcome).sum())
        b = int((exposure & ~outcome).sum())
        c = int((~exposure & outcome).sum())
        d = int((~exposure & ~outcome).sum())
        assert len(data) == a + b + c + d
        n_pos, n_neg = a + b, c + d
        estimable = n_pos > 0 and n_neg > 0
        table = np.array([[a, b], [c, d]])
        if estimable:
            if table.sum(axis=0).min() == 0:
                odds, p = fisher_exact(table)
                test = "Fisher exact"
            else:
                _, _, _, expected = chi2_contingency(table, correction=False)
                if (table < 5).any() or (expected < 5).any():
                    odds, p = fisher_exact(table)
                    test = "Fisher exact"
                else:
                    _, p, _, _ = chi2_contingency(table, correction=False)
                    odds = a * d / (b * c) if b * c else np.inf
                    test = "chi-square"
        else:
            odds, p, test = np.nan, np.nan, "not estimable"
        pr, pr_l, pr_u = _ratio_ci(a, b, c, d)
        pos_l, pos_u = _wilson(a, n_pos)
        neg_l, neg_u = _wilson(c, n_neg)
        if not n_pos:
            note = f"not estimable: no {exposure_label}-positive patients"
        elif not n_neg:
            note = f"not estimable: no {exposure_label}-negative patients"
        elif c == 0 and a > 0:
            note = "reference group exists, zero observed prevalence; PR is infinite"
        elif a == 0 and c == 0:
            note = "both observed prevalences are zero"
        else:
            note = "estimable"
        if all(x > 0 for x in (a, b, c, d)):
            se = np.sqrt(sum(1 / x for x in (a, b, c, d)))
            or_l, or_u = np.exp(np.log(odds) + np.array([-1, 1]) * 1.96 * se)
        else:
            or_l = or_u = np.nan
        rows.append({
            "exposure": exposure_label, "domain": meta["label"],
            "n_total_baseline": len(baseline),
            "n_evaluable_exposure": int(exposure_known.sum()),
            "n_evaluable_outcome": int(outcome_known.sum()),
            "n_complete": len(data),
            "n_excluded_exposure_unknown": int((~exposure_known).sum()),
            "n_excluded_outcome_unknown": int((exposure_known & ~outcome_known).sum()),
            "n_missing_or_not_evaluable": len(baseline) - len(data),
            "component_pos_domain_pos": a, "component_pos_domain_neg": b,
            "component_neg_domain_pos": c, "component_neg_domain_neg": d,
            "n_component_positive": n_pos, "n_component_negative": n_neg,
            "pct_domain_active_if_component_pos": pct(a, n_pos),
            "pct_domain_active_if_component_neg": pct(c, n_neg),
            "prevalence_positive_group": a / n_pos if n_pos else np.nan,
            "prevalence_positive_group_95CI_lower": pos_l,
            "prevalence_positive_group_95CI_upper": pos_u,
            "prevalence_negative_group": c / n_neg if n_neg else np.nan,
            "prevalence_negative_group_95CI_lower": neg_l,
            "prevalence_negative_group_95CI_upper": neg_u,
            "prevalence_ratio": pr, "PR_95_CI_lower": pr_l,
            "PR_95_CI_upper": pr_u,
            "risk_difference": a / n_pos - c / n_neg if estimable else np.nan,
            "odds_ratio": odds, "OR_95_CI_lower": or_l, "OR_95_CI_upper": or_u,
            "test_used": test, "p_value": p, "analysis_tier": analysis_tier,
            "estimability_note": note,
        })
    result = pd.DataFrame(rows)
    return _bh_fdr(result) if apply_fdr else result.assign(q_value_BH_FDR=np.nan)


def associations(baseline: pd.DataFrame) -> pd.DataFrame:
    """Compatibility output for the non-identifiable global comparison."""
    out = binary_exposure_domain_associations(
        baseline, "glandular_active", "glandular_evaluable", "glandular", "QC"
    )
    # Preserve historical names used by downstream consumers.
    return out.rename(columns={
        "component_pos_domain_pos": "glandular_pos_domain_pos",
        "component_pos_domain_neg": "glandular_pos_domain_neg",
        "component_neg_domain_pos": "glandular_neg_domain_pos",
        "component_neg_domain_neg": "glandular_neg_domain_neg",
        "pct_domain_active_if_component_pos": "pct_domain_active_if_glandular_pos",
        "pct_domain_active_if_component_neg": "pct_domain_active_if_glandular_neg",
    }).assign(
        analysis_status=lambda x: np.where(x.test_used.eq("not estimable"), "not estimable", "estimable"),
        reason=lambda x: np.where(
            x.n_component_negative.eq(0),
            "no observed glandular-negative patients among evaluable baseline patients",
            x.estimability_note,
        ),
    )
