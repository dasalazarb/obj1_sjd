"""First-observed worsening risk sets and Kaplan–Meier summaries."""

from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd
from .contracts import ESSDAI


MIN_KM_EVENTS = 5
MIN_KM_MEDIAN_RISK = 5
LANDMARKS = (0, .5, 1, 2, 3, 5)
EVENT_NOTE = ("First-observed-event analysis: state change occurs between the last "
              "non-event visit and the first event-positive visit; conventional KM "
              "uses the latter as observed event time.")


def build_tte_risk_set(df: pd.DataFrame, origin: str) -> pd.DataFrame:
    """Keep observed-event times and the preceding non-event bound."""
    if origin not in {"low", "moderate"}:
        raise ValueError("origin must be low or moderate")
    rows = []
    columns = ["patient_id", "baseline_essdai", "event", "time_years",
               "event_or_censor_date", "last_non_event_time_years",
               "event_time_years", "event_score", "analysis"]
    for pid, g in df.groupby("patient_id", sort=False):
        b = g.loc[g.is_clinical_baseline.eq(True)]
        if len(b) != 1 or pd.isna(b.iloc[0][ESSDAI]):
            continue
        b = b.iloc[0]
        score = float(b[ESSDAI])
        eligible = score < 5 if origin == "low" else 5 <= score < 14
        if not eligible:
            continue
        after = g.loc[(g.clinical_anchor_date > b.clinical_anchor_date) & g[ESSDAI].notna()]
        after = after.sort_values(["clinical_anchor_date", "clinical_episode_id"], kind="stable")
        if after.empty:
            continue
        positive = after[ESSDAI].ge(5 if origin == "low" else 14)
        event = bool(positive.any())
        endpoint = after.loc[positive].iloc[0] if event else after.iloc[-1]
        prior = after.loc[(after.clinical_anchor_date < endpoint.clinical_anchor_date)
                          & ~positive]
        left = (prior.iloc[-1].clinical_anchor_date - b.clinical_anchor_date).days/365.25 if len(prior) else 0.
        time = (endpoint.clinical_anchor_date - b.clinical_anchor_date).days/365.25
        rows.append({"patient_id": pid, "baseline_essdai": score, "event": event,
                     "time_years": time, "event_or_censor_date": endpoint.clinical_anchor_date,
                     "last_non_event_time_years": left if event else time,
                     "event_time_years": time if event else np.nan,
                     "event_score": endpoint[ESSDAI] if event else np.nan,
                     "analysis": "first-observed-event"})
    out = pd.DataFrame(rows, columns=columns)
    if not out.empty and (out.time_years <= 0).any():
        raise AssertionError("KM event/censor time must be >0")
    return out


def km_estimate(tte: pd.DataFrame, landmarks: Iterable[float] = (1, 2, 5)):
    rows = []
    survival = 1.
    for t in sorted(tte.time_years.unique()) if len(tte) else []:
        risk = int(tte.time_years.ge(t).sum())
        events = int((tte.time_years.eq(t) & tte.event).sum())
        if events:
            survival *= 1 - events/risk
        rows.append({"time": t, "n_at_risk": risk, "n_events": events, "survival": survival})
    curve = pd.DataFrame(rows, columns=["time", "n_at_risk", "n_events", "survival"])
    stats = {}
    for y in landmarks:
        prior = curve.loc[curve.time.le(y)]
        # Do not extrapolate beyond the last observation.
        available = len(tte) and y <= tte.time_years.max()
        stats[f"event_free_{y}y"] = (float(prior.iloc[-1].survival) if len(prior) else 1.) if available else np.nan
        stats[f"n_at_risk_{y}y"] = int(tte.time_years.ge(y).sum()) if len(tte) else 0
    reached = curve.loc[curve.survival.le(.5)]
    events = int(tte.event.sum()) if len(tte) else 0
    reliable = (events >= MIN_KM_EVENTS and len(reached)
                and reached.iloc[0].n_at_risk >= MIN_KM_MEDIAN_RISK)
    stats["median_time_to_event"] = float(reached.iloc[0].time) if reliable else "NR"
    stats["median_time_to_event_status"] = ("estimable" if reliable else "not_reliably_estimable"
        if events < MIN_KM_EVENTS or len(reached) else "not_reached")
    stats["interpretation_status"] = ("descriptive_sparse_events" if events < MIN_KM_EVENTS
                                      else "descriptive_first_observed_event")
    return curve, stats


def tte_summary(tte, analysis):
    _, stats = km_estimate(tte)
    events = int(tte.event.sum()) if len(tte) else 0
    person_years = float(tte.time_years.sum()) if len(tte) else 0.
    return {"analysis": analysis, "n_at_risk": len(tte), "n_events": events,
            "n_censored": len(tte) - events,
            "observed_event_proportion": events/len(tte) if len(tte) else np.nan,
            "total_person_years": person_years,
            "event_rate_per_100_person_years": events/person_years*100 if person_years else np.nan,
            "median_followup": tte.time_years.median() if len(tte) else np.nan,
            **stats, "interval_censored_sensitivity": "not executed; first-observed-event KM is primary",
            "note": EVENT_NOTE + (f" Only {events} observed event(s); estimates are descriptive and unstable."
                                    if events < MIN_KM_EVENTS else "")}
