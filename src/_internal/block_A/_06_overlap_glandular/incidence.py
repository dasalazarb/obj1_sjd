"""Glandular and domain incidence after baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.derivations.overlap_flags import EXTRAGLANDULAR_DOMAINS
from .summaries import pct


DAY_PER_YEAR = 365.25


def domain_incidence(episodes: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, meta in EXTRAGLANDULAR_DOMAINS.items():
        baseline_negative = baseline[
            baseline[f"eg_{key}_evaluable"].eq(True)
            & baseline[meta["active_col"]].eq(False)
        ]
        durations, event_dates, event_times = [], [], []
        eligible_patients = []
        for patient, base_date in baseline_negative.set_index("patient_id")[
            "clinical_anchor_date"
        ].items():
            follow = episodes[
                (episodes["patient_id"] == patient)
                & (episodes["clinical_anchor_date"] > base_date)
                & episodes[f"eg_{key}_evaluable"].eq(True)
            ].sort_values("clinical_anchor_date")
            if follow.empty:
                continue

            eligible_patients.append(patient)
            event = follow[follow[meta["active_col"]].eq(True)]
            end = (
                event.iloc[0]["clinical_anchor_date"]
                if not event.empty
                else follow.iloc[-1]["clinical_anchor_date"]
            )
            duration = max(0.0, (end - base_date).days / DAY_PER_YEAR)
            durations.append(duration)
            if not event.empty:
                event_dates.append(end)
                event_times.append(duration)

        n_at_risk = len(eligible_patients)
        assert len(event_dates) <= n_at_risk, (
            f"Incident {key} events exceed the population at risk"
        )
        assert n_at_risk <= len(baseline_negative), (
            f"The {key} population at risk exceeds baseline-evaluable inactive patients"
        )
        assert len(set(eligible_patients)) == n_at_risk, (
            f"Duplicate patients in the {key} population at risk"
        )
        py = float(sum(durations))
        rows.append(
            {
                "domain": meta["label"],
                "n_at_risk": n_at_risk,
                "n_incident": len(event_dates),
                "pct_incident": pct(len(event_dates), n_at_risk),
                "person_years_observed": py,
                "incidence_rate_per_100_py": 100 * len(event_dates) / py
                if py
                else np.nan,
                "median_time_to_domain_yrs": float(np.median(event_times))
                if event_times
                else np.nan,
                "first_event_date_min": min(event_dates) if event_dates else pd.NaT,
                "first_event_date_max": max(event_dates) if event_dates else pd.NaT,
            }
        )
    return pd.DataFrame(rows)


def global_incidence(episodes: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    candidates = baseline[
        baseline.glandular_active.eq(True)
        & baseline.glandular_evaluable.eq(True)
        & baseline.extraglandular_evaluable.eq(True)
        & baseline.extraglandular_active.eq(False)
    ]
    events, times, domains = 0, [], []
    n_at_risk = 0
    for _, base in candidates.iterrows():
        follow = episodes[
            (episodes.patient_id == base.patient_id)
            & (episodes.clinical_anchor_date > base.clinical_anchor_date)
            & episodes.extraglandular_evaluable.eq(True)
        ].sort_values("clinical_anchor_date")
        if follow.empty:
            continue
        n_at_risk += 1
        event = follow[follow.extraglandular_active.eq(True)]
        if event.empty:
            continue
        first = event.iloc[0]
        events += 1
        times.append(
            (first.clinical_anchor_date - base.clinical_anchor_date).days / DAY_PER_YEAR
        )
        domains.extend(
            key
            for key, meta in EXTRAGLANDULAR_DOMAINS.items()
            if pd.notna(first[meta["active_col"]]) and bool(first[meta["active_col"]])
        )
    common_domain = pd.Series(domains).value_counts().index[0] if domains else pd.NA
    return pd.DataFrame(
        [
            {
                "n_at_risk": n_at_risk,
                "n_incident": events,
                "pct_incident": pct(events, n_at_risk),
                "most_common_incident_domain": common_domain,
                "median_time_to_first_incident_extraglandular_yrs": float(
                    np.median(times)
                )
                if times
                else np.nan,
            }
        ]
    )
