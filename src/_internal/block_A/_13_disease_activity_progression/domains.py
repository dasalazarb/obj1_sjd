"""ESSDAI domain contracts and model inference."""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_estimating_equations import GEE, OrdinalGEE
from .continuous_models import _fixed_effect_inference_valid, MIN_REPEATED_PATIENTS, _warning_text
from .contracts import DOMAIN_ALIASES, DOMAIN_LABELS, DOMAINS, TIME


MIN_STATE_CHANGES = 5


def bh_fdr(values: pd.Series) -> pd.Series:
    out=pd.Series(np.nan,index=values.index,dtype=float); valid=values.dropna(); m=len(valid)
    if not m:return out
    order=valid.sort_values().index; ranked=valid.loc[order].to_numpy()*m/np.arange(1,m+1)
    adjusted=np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1); out.loc[order]=adjusted
    return out


def resolve_domains(df: pd.DataFrame) -> dict[str,str]:
    resolved={}
    for domain in DOMAINS:
        matches=[c for c in DOMAIN_ALIASES[domain] if c in df]
        if len(matches)>1: raise ValueError(f"Ambiguous ordinal columns for {domain}: {matches}")
        if matches: resolved[domain]=matches[0]
    return resolved


def domain_contract_qc(df, resolved):
    rows = []
    for domain in DOMAINS:
        col = resolved.get(domain)
        valid = df[col].notna() if col else pd.Series(False, index=df.index)
        rows.append({"domain": domain, "expected_public_column": DOMAIN_ALIASES[domain][0],
                     "resolved_column": col, "available": col is not None,
                     "n_nonmissing": int(valid.sum()), "n_patients": df.loc[valid, "patient_id"].nunique(),
                     "status": "pass" if col == DOMAIN_ALIASES[domain][0] else "legacy_alias"
                               if col else "missing", "n_domains_expected": 12,
                     "n_domains_resolved": len(resolved),
                     "missing_domains": ";".join(d for d in DOMAINS if d not in resolved)})
    return pd.DataFrame(rows)


def _valid_gee(fit, caught, key):
    warning = _warning_text(caught).lower()
    return (_fixed_effect_inference_valid(fit, key)
            and not any(s in warning for s in ("iteration limit", "perfect separation", "singular")))


def domain_analyses(df, resolved):
    models, changes, support = [], [], []
    for domain in DOMAINS:
        col = resolved.get(domain)
        z = df[["patient_id", TIME, "is_clinical_baseline"] + ([col] if col else [])].copy()
        if col:
            z[col] = pd.to_numeric(z[col], errors="coerce")
            if (~z[col].dropna().isin([0, 1, 2, 3])).any():
                raise ValueError(f"{col} outside ordinal range 0-3")
            z = z.dropna(subset=[col, TIME])
            z = z.loc[np.isfinite(z[TIME]) & z[TIME].ge(0)].sort_values(["patient_id", TIME], kind="stable")
        else:
            z = z.iloc[:0]
        repeats = z.groupby("patient_id")[TIME].nunique()
        changes_n = 0
        if col:
            for _, group in z.groupby("patient_id"):
                changes_n += int((group[col].diff().ne(0) & group[TIME].diff().gt(0)).sum())
        sup = {"domain": domain, "column": col, "resolved_column": col,
               "n_patients": z.patient_id.nunique(), "n_patients_repeated": int(repeats.ge(2).sum()),
               "n_observations": len(z), "n_nonzero": int(z[col].gt(0).sum()) if col else 0,
               "n_state_changes": changes_n, "n_unique_levels": z[col].nunique() if col else 0,
               "n_active_patients": z.loc[z[col].gt(0), "patient_id"].nunique() if col else 0,
               "n_inactive_patients": z.loc[z[col].eq(0), "patient_id"].nunique() if col else 0}
        support.append(sup)
        row = {**sup, "domain_label": DOMAIN_LABELS[domain], "outcome_type": "ordinal",
               "model": "none", "cluster_variable": "patient_id", "effect": np.nan,
               "effect_scale": "descriptive_only", "ci95_low": np.nan, "ci95_high": np.nan,
               "p_value": np.nan, "model_status": "descriptive_only" if col else "column_unavailable",
               "valid_for_inference": False, "converged": False,
               "fallback_used": False, "fallback_reason": "", "ordinal_warning": "",
               "binary_warning": "", "interpretation_note": "Insufficient repeated-measure support"}
        gate = (sup["n_patients_repeated"] >= MIN_REPEATED_PATIENTS
                and changes_n >= MIN_STATE_CHANGES and sup["n_unique_levels"] >= 2)
        if gate:
            key = TIME
            caught = []
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    # OrdinalGEE inserts threshold intercepts internally. Its
                    # slope models P(score > cut); positive is higher activity.
                    fit = OrdinalGEE(z[col].astype(int), z[[key]].astype(float),
                        groups=z.patient_id.to_numpy(), cov_struct=Exchangeable()).fit(cov_type="robust")
                row["ordinal_warning"] = _warning_text(caught)
                if not _valid_gee(fit, caught, key):
                    raise RuntimeError("OrdinalGEE nonconverged or invalid robust inference")
                e, se = float(fit.params[key]), float(fit.bse[key])
                row.update(model="OrdinalGEE", effect=e, effect_scale="ordinal log-odds per year",
                           ci95_low=e - norm.ppf(.975)*se, ci95_high=e + norm.ppf(.975)*se,
                           p_value=float(fit.pvalues[key]), model_status="ok", converged=True,
                           valid_for_inference=True, interpretation_note="Patient-clustered ordinal time effect")
            except Exception as exc:
                row.update(fallback_used=True, fallback_reason=str(exc), ordinal_warning=_warning_text(caught))
                q = z.assign(active=z[col].gt(0).astype(int), time=z[TIME].astype(float))
                binary_changes = sum(int((g.active.diff().ne(0) & g.time.diff().gt(0)).sum())
                                     for _, g in q.groupby("patient_id"))
                binary_supported = (q.active.nunique() == 2 and binary_changes >= MIN_STATE_CHANGES
                                    and q.time.nunique() >= 2)
                if binary_supported:
                    caught_binary = []
                    try:
                        with warnings.catch_warnings(record=True) as caught_binary:
                            warnings.simplefilter("always")
                            fit = GEE.from_formula("active ~ time", groups="patient_id", data=q,
                                family=Binomial(), cov_struct=Exchangeable()).fit(cov_type="robust")
                        row["binary_warning"] = _warning_text(caught_binary)
                        if not _valid_gee(fit, caught_binary, "time"):
                            raise RuntimeError("Binomial GEE nonconverged or invalid robust inference")
                        e, se = float(fit.params.time), float(fit.bse.time)
                        effect, lo, hi = np.exp([e, e - norm.ppf(.975)*se, e + norm.ppf(.975)*se])
                        if not np.isfinite([effect, lo, hi]).all() or lo <= 0:
                            raise RuntimeError("Nonfinite binary odds-ratio inference")
                        row.update(outcome_type="binary", model="GEE binomial", effect=effect,
                                   effect_scale="odds ratio active vs inactive per year", ci95_low=lo,
                                   ci95_high=hi, p_value=float(fit.pvalues.time), model_status="ok",
                                   converged=True, valid_for_inference=True,
                                   interpretation_note="Patient-clustered active/inactive fallback; descriptive association")
                    except Exception as exc2:
                        row.update(model_status="failed", binary_warning=_warning_text(caught_binary),
                                   interpretation_note=f"Ordinal and binary models failed: {exc}; {exc2}")
                else:
                    row["interpretation_note"] = f"Ordinal model failed ({exc}); insufficient active/inactive variation"
        models.append(row)
        paired = []
        if col:
            for _, g in z.groupby("patient_id"):
                b = g.loc[g.is_clinical_baseline.eq(True), col]
                after = g.loc[~g.is_clinical_baseline.eq(True) & g[TIME].gt(0)]
                if len(b) == 1 and len(after):
                    paired.append((float(b.iloc[0]), float(after.iloc[-1][col])))
        delta = np.array([b - a for a, b in paired])
        changes.append({"domain": domain, "n_paired_patients": len(paired),
            "baseline_median": np.median([a for a, _ in paired]) if paired else np.nan,
            "last_median": np.median([b for _, b in paired]) if paired else np.nan,
            "median_delta": np.median(delta) if len(delta) else np.nan,
            "improved_one_or_more_levels": int((delta < 0).sum()), "stable": int((delta == 0).sum()),
            "worsened_one_or_more_levels": int((delta > 0).sum())})
    models = pd.DataFrame(models)
    models["q_value"] = np.nan
    valid = models.valid_for_inference & models.model_status.eq("ok")
    models.loc[valid, "q_value"] = bh_fdr(models.loc[valid, "p_value"])
    models["fdr_family"] = "ESSDAI domain time effects"
    return models, pd.DataFrame(changes), pd.DataFrame(support)
