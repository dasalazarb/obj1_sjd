"""Observed activity changes, endpoints and transitions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from config import ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS
from .contracts import ESSDAI, STATE_ORDER, STATE_RANK
from .inputs import classify_essdai_activity


def baseline_to_last_status(baseline_state: str, last_state: str) -> str:
    if baseline_state not in STATE_RANK or last_state not in STATE_RANK: return "not_evaluable"
    delta = STATE_RANK[last_state] - STATE_RANK[baseline_state]
    return "worsened" if delta > 0 else "improved" if delta < 0 else "stable"


def patient_progression(df: pd.DataFrame) -> pd.DataFrame:
    """Patient endpoints anchored only at the official clinical baseline."""
    rows = []
    for pid, g in df.groupby("patient_id", sort=False):
        b = g.loc[g.is_clinical_baseline.eq(True)]
        if len(b) != 1 or pd.isna(b.iloc[0][ESSDAI]): continue
        b = b.iloc[0]; after = g.loc[(g.clinical_anchor_date > b.clinical_anchor_date) & g[ESSDAI].notna()]
        if after.empty: continue
        last = after.iloc[-1]; bs, ls = classify_essdai_activity(b[ESSDAI]), classify_essdai_activity(last[ESSDAI])
        ranks = after[ESSDAI].map(classify_essdai_activity).map(STATE_RANK)
        br = STATE_RANK[bs]
        rows.append({"patient_id": pid, "baseline_essdai": b[ESSDAI], "last_essdai": last[ESSDAI],
            "baseline_state": bs, "last_state": ls, "delta_essdai": last[ESSDAI]-b[ESSDAI],
            "status": baseline_to_last_status(bs, ls),
            "followup_years": (last.clinical_anchor_date-b.clinical_anchor_date).days/365.25,
            "ever_worsened": bool((ranks > br).any()), "ever_improved": bool((ranks < br).any()),
            "maximum_state_reached": STATE_ORDER[int(max([br, *ranks.dropna().tolist()]))],
            "minimum_state_reached": STATE_ORDER[int(min([br, *ranks.dropna().tolist()]))]})
    return pd.DataFrame(rows, columns=["patient_id", "baseline_essdai", "last_essdai",
        "baseline_state", "last_state", "delta_essdai", "status", "followup_years",
        "ever_worsened", "ever_improved", "maximum_state_reached", "minimum_state_reached"])


# Absolute change complements (and never redefines) categorical progression.
DELTA_STATUSES = ("improved", "stable", "worsened")
DELTA_BASE_COLUMNS = ["patient_id", "baseline_clinical_episode_id", "baseline_date",
    "baseline_essdai", "baseline_state", "last_clinical_episode_id", "last_date",
    "last_essdai", "last_state", "followup_years", "n_essdai_followup_assessments",
    "n_distinct_essdai_followup_dates", "delta_essdai_last",
    "delta_essdai_max_from_baseline", "delta_essdai_min_from_baseline"]


def build_patient_absolute_change_endpoints(df: pd.DataFrame) -> pd.DataFrame:
    """One row per eligible patient; call validate_inputs against Step 11 first.

    Retain canonical episodes on tied dates. The last valid episode in canonical
    date/episode-ID order supplies the last score; ever uses all valid episodes.
    Same-day baseline companions are never follow-up. Missing scores are skipped.
    """
    columns = list(DELTA_BASE_COLUMNS)
    for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS:
        columns += [f"last_status_pm{k}", f"last_stable_pm{k}",
            f"still_worsened_at_last_ge{k}", f"not_worsened_at_last_after_ever_ge{k}"]
        for direction in ("worsened", "improved"):
            columns += [f"ever_{direction}_ge{k}", f"last_{direction}_ge{k}"]
        for direction in ("worsening", "improvement"):
            columns.append(f"first_observed_{direction}_ge{k}_date")
    rows = []
    ordered = df.sort_values(["patient_id", "clinical_anchor_date", "clinical_episode_id"], kind="stable")
    for pid, g in ordered.groupby("patient_id", sort=False):
        base = g.loc[g.is_clinical_baseline.eq(True)]
        if len(base) != 1:
            raise ValueError("absolute change requires exactly one official baseline per patient")
        b = base.iloc[0]
        if pd.isna(b[ESSDAI]):
            continue
        after = g.loc[g.clinical_anchor_date.gt(b.clinical_baseline_date) & g[ESSDAI].notna()]
        if after.empty:
            continue
        last = after.iloc[-1]
        delta = after[ESSDAI] - b[ESSDAI]
        row = {"patient_id": pid, "baseline_clinical_episode_id": b.clinical_episode_id,
            "baseline_date": b.clinical_baseline_date, "baseline_essdai": b[ESSDAI],
            "baseline_state": classify_essdai_activity(b[ESSDAI]),
            "last_clinical_episode_id": last.clinical_episode_id,
            "last_date": last.clinical_anchor_date, "last_essdai": last[ESSDAI],
            "last_state": classify_essdai_activity(last[ESSDAI]),
            "followup_years": (last.clinical_anchor_date - b.clinical_baseline_date).days / 365.25,
            "n_essdai_followup_assessments": len(after),
            "n_distinct_essdai_followup_dates": after.clinical_anchor_date.nunique(),
            "delta_essdai_last": delta.iloc[-1], "delta_essdai_max_from_baseline": delta.max(),
            "delta_essdai_min_from_baseline": delta.min()}
        for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS:
            worse, better = delta.ge(k), delta.le(-k)
            row[f"last_status_pm{k}"] = "worsened" if worse.iloc[-1] else "improved" if better.iloc[-1] else "stable"
            row[f"last_stable_pm{k}"] = not (worse.iloc[-1] or better.iloc[-1])
            row[f"still_worsened_at_last_ge{k}"] = bool(worse.any() and worse.iloc[-1])
            row[f"not_worsened_at_last_after_ever_ge{k}"] = bool(worse.any() and not worse.iloc[-1])
            for direction, date_label, mask in (("worsened", "worsening", worse), ("improved", "improvement", better)):
                row[f"ever_{direction}_ge{k}"] = bool(mask.any())
                row[f"last_{direction}_ge{k}"] = bool(mask.iloc[-1])
                row[f"first_observed_{date_label}_ge{k}_date"] = after.loc[mask, "clinical_anchor_date"].iloc[0] if mask.any() else pd.NaT
        rows.append(row)
    out = pd.DataFrame(rows, columns=columns)
    for col in columns:
        if col.endswith("_date") or col in ("baseline_date", "last_date"):
            out[col] = pd.to_datetime(out[col])
        elif col.startswith(("ever_", "last_worsened", "last_improved", "last_stable", "still_", "not_worsened")):
            out[col] = out[col].astype(bool)
    return out


def absolute_change_strata(patient_delta):
    yield "overall", "Overall", patient_delta
    for state in STATE_ORDER:
        yield "baseline_state", state, patient_delta.loc[patient_delta.baseline_state.eq(state)]


def _delta_proportion(n_event, n):
    """Patient proportion with Wilson 95% bounds; empty strata are not estimable."""
    if not n:
        return {"pct_patients": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}
    p, z = n_event / n, norm.ppf(.975)
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return {"pct_patients": 100*p, "ci95_low": 100*max(0., center-half), "ci95_high": 100*min(1., center+half)}


def summarize_absolute_change_endpoints(patient_delta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stype, stratum, g in absolute_change_strata(patient_delta):
        for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS:
            for assessment, directions in (("baseline_to_last", ("worsening", "improvement", "stable")),
                                           ("ever_observed", ("worsening", "improvement"))):
                for direction in directions:
                    status = {"worsening": "worsened", "improvement": "improved", "stable": "stable"}[direction]
                    mask = g[f"last_status_pm{k}"].eq(status) if assessment == "baseline_to_last" else g[f"ever_{status}_ge{k}"]
                    n_event, n = int(mask.sum()), len(g)
                    rows.append({"stratum_type": stype, "stratum": stratum, "threshold_abs": k,
                        "direction": direction, "assessment": assessment, "n_patients_evaluable": n,
                        "n_patients_event": n_event, **_delta_proportion(n_event, n)})
    return pd.DataFrame(rows)


def reconcile_absolute_change_endpoints(patient_delta):
    rows = []
    for stype, stratum, g in absolute_change_strata(patient_delta):
        for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS:
            ever, last = g[f"ever_worsened_ge{k}"], g[f"last_worsened_ge{k}"]
            for category, mask in ((f"never_ge{k}", ~ever), (f"ever_ge{k}_not_last", ever & ~last),
                                   (f"ever_ge{k}_and_last", ever & last)):
                n_event = int(mask.sum())
                rows.append({"stratum_type": stype, "stratum": stratum, "threshold_abs": k,
                    "category": category, "n_patients_evaluable": len(g), "n_patients_event": n_event,
                    **_delta_proportion(n_event, len(g))})
    return pd.DataFrame(rows)


def absolute_change_state_crosstab(patient_delta):
    rows = []
    for state in STATE_ORDER:
        g = patient_delta.loc[patient_delta.baseline_state.eq(state)]
        for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS:
            for last_state in STATE_ORDER:
                for status in DELTA_STATUSES:
                    n = int((g.last_state.eq(last_state) & g[f"last_status_pm{k}"].eq(status)).sum())
                    rows.append({"baseline_state": state, "last_state": last_state, "threshold_abs": k,
                        "last_status": status, "n_patients": n, "n_from_baseline_state": len(g),
                        "pct_within_baseline_state": 100*n/len(g) if len(g) else np.nan})
    return pd.DataFrame(rows)


def summarize_worsening_by_baseline_state(patient_delta):
    rows = []
    for stype, state, g in absolute_change_strata(patient_delta):
        for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS:
            row = {"stratum_type": stype, "baseline_state": state, "threshold_abs": k, "n_evaluable": len(g)}
            for assessment, direction in (("ever", "worsened"), ("last", "worsened"), ("last", "improved")):
                n = int(g[f"{assessment}_{direction}_ge{k}"].sum())
                row[f"n_{assessment}_{direction}"] = n
                row[f"pct_{assessment}_{direction}"] = _delta_proportion(n, len(g))["pct_patients"]
            row["median_followup_years"] = g.followup_years.median() if len(g) else np.nan
            row["median_n_followup_visits"] = g.n_essdai_followup_assessments.median() if len(g) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


EVER_WORSENING_CATEGORIES = ("never_observed", "ever_not_last", "ever_and_last")


def ever_worsening_categories(endpoints, k):
    """Categories use existing flags only; never infer remission or persistence."""
    ever, last = endpoints[f"ever_worsened_ge{k}"], endpoints[f"last_worsened_ge{k}"]
    return pd.Series(np.select([~ever, ever & ~last], EVER_WORSENING_CATEGORIES[:2],
                               default="ever_and_last"), index=endpoints.index)


def build_state_transitions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use adjacent clinical episodes only; missing middle ESSDAI breaks a chain."""
    intervals=[]
    for pid, g in df.groupby("patient_id", sort=False):
        g=g.sort_values(["clinical_anchor_date", "clinical_episode_id"], kind="stable").reset_index(drop=True)
        for i in range(1, len(g)):
            a,b=g.iloc[i-1],g.iloc[i]
            if pd.isna(a[ESSDAI]) or pd.isna(b[ESSDAI]): continue
            if pd.isna(a.clinical_anchor_date) or pd.isna(b.clinical_anchor_date): continue
            years=(b.clinical_anchor_date-a.clinical_anchor_date).days/365.25
            if years <= 0: continue
            intervals.append({"patient_id":pid,"from_state":classify_essdai_activity(a[ESSDAI]),
                "to_state":classify_essdai_activity(b[ESSDAI]),"interval_years":years})
    raw=pd.DataFrame(intervals)
    rows=[]
    for fr in STATE_ORDER:
        denom=int((raw.from_state.eq(fr)).sum()) if not raw.empty else 0
        for to in STATE_ORDER:
            z=raw.loc[raw.from_state.eq(fr)&raw.to_state.eq(to)] if not raw.empty else raw
            rows.append({"from_state":fr,"to_state":to,"n_intervals":len(z),
                "n_patients":z.patient_id.nunique() if len(z) else 0,"row_total":denom,
                "row_pct":100*len(z)/denom if denom else np.nan,
                "median_interval_years":z.interval_years.median() if len(z) else np.nan})
    return pd.DataFrame(rows),raw
