"""Quality checks and diagnostic summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
from config import ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS, ESSDAI_MAX_VALID
from .continuous_models import continuous_model_data
from .contracts import DOMAINS, ESSDAI, STATE_ORDER, TIME
from .endpoints import (
    absolute_change_state_crosstab,
    absolute_change_strata,
    build_patient_absolute_change_endpoints,
    EVER_WORSENING_CATEGORIES,
    ever_worsening_categories,
    reconcile_absolute_change_endpoints,
    summarize_absolute_change_endpoints,
    summarize_worsening_by_baseline_state,
)
from .inputs import classify_essdai_activity
from .sensitivity import (
    observation_opportunity_bands,
    summarize_baseline_change_opportunity,
    summarize_observation_opportunity_sensitivity,
)


TIME_WINDOWS = ("baseline", ">0-1y", ">1-2y", ">2-3y", ">3-5y", ">5y")
WINDOW_SELECTION = ("Official clinical baseline; follow-up closest to window center "
                    "(0.5, 1.5, 2.5, 4 years); >5y first eligible; ties by date then episode ID")


def absolute_change_eligibility_qc(df, patient_delta):
    bases = df.loc[df.is_clinical_baseline.eq(True)]
    later = df.loc[df.clinical_anchor_date.gt(df.clinical_baseline_date) & df[ESSDAI].notna()]
    rows = []
    for stype, state, g in absolute_change_strata(patient_delta):
        b = bases if state == "Overall" else bases.loc[bases[ESSDAI].map(classify_essdai_activity).eq(state)]
        obs = later.loc[later.patient_id.isin(b.patient_id)]
        row = {"stratum_type": stype, "stratum": state, "n_baseline_patients": len(b),
            "n_baseline_essdai_available": int(b[ESSDAI].notna().sum()),
            "n_baseline_essdai_missing": int(b[ESSDAI].isna().sum()),
            "n_with_later_essdai": obs.patient_id.nunique(), "n_patients_evaluable": len(g),
            "n_valid_baseline_without_followup": int((b[ESSDAI].notna() & ~b.patient_id.isin(obs.patient_id)).sum()),
            "n_valid_essdai_episodes": int(df.loc[df.patient_id.isin(b.patient_id), ESSDAI].notna().sum()),
            "n_eligible_followup_assessments": int(g.n_essdai_followup_assessments.sum()),
            "n_eligible_distinct_followup_dates": int(g.n_distinct_essdai_followup_dates.sum()),
            "n_same_date_followup_extra_assessments": int((g.n_essdai_followup_assessments - g.n_distinct_essdai_followup_dates).sum()),
            "n_same_baseline_date_nonbaseline_valid_episodes": int((df.patient_id.isin(b.patient_id) & ~df.is_clinical_baseline.eq(True) & df.clinical_anchor_date.eq(df.clinical_baseline_date) & df[ESSDAI].notna()).sum()),
            "status": "pass" if len(g) else "not_estimable",
            "policy": "canonical episodes retained; last valid episode ordered by date then episode ID; only dates > official baseline"}
        for col, label in (("followup_years", "followup_years"), ("n_essdai_followup_assessments", "n_followup_visits")):
            for stat, q in (("min", 0), ("q25", .25), ("median", .5), ("q75", .75), ("max", 1)):
                row[f"{stat}_{label}"] = g[col].quantile(q) if len(g) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def absolute_change_invariants_qc(df, endpoints, legacy, summary, reconciliation, crosstab, compact, hard_fail=True):
    """Aggregate-only QC. The caller saves failures before raising in production."""
    rows = []
    def record(check, count, reason):
        rows.append({"check": check, "status": "fail" if count else "pass", "n_failures": int(count),
                     "reason": reason if count else "", "n_patients_evaluable": len(endpoints)})
    record("unique_patient_ids", endpoints.patient_id.isna().sum() + endpoints.patient_id.duplicated().sum(), "missing or duplicate patient IDs")
    record("baseline_state_partition", abs(len(endpoints) - endpoints.baseline_state.isin(STATE_ORDER).sum()), "unknown baseline activity state")
    expected = build_patient_absolute_change_endpoints(df)
    # This also verifies episode IDs, official dates, strict follow-up, extrema,
    # first documented dates, same-date selection and all endpoint flags.
    record("canonical_endpoint_rows", int(not endpoints.reset_index(drop=True).equals(expected)), "endpoints differ from canonical observed episodes")
    record("positive_followup", (~endpoints.last_date.gt(endpoints.baseline_date)).sum() + endpoints.followup_years.le(0).sum(), "follow-up must be strictly after baseline")
    cols = ["patient_id", "baseline_essdai", "last_essdai", "baseline_state", "last_state", "delta_essdai"]
    a = endpoints.rename(columns={"delta_essdai_last": "delta_essdai"})[cols].sort_values("patient_id").reset_index(drop=True)
    b = legacy[cols].sort_values("patient_id").reset_index(drop=True)
    record("legacy_patient_progression_agreement", int(not a.equals(b)), "patient population, scores or states differ from legacy progression")
    for direction in ("worsened", "improved"):
        for assessment in ("ever", "last"):
            small, large = sorted(ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS)
            record(f"{assessment}_{direction}_nested_thresholds", (endpoints[f"{assessment}_{direction}_ge{large}"] & ~endpoints[f"{assessment}_{direction}_ge{small}"]).sum(), "larger absolute change must imply smaller")
        for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS:
            record(f"last_implies_ever_{direction}_{k}", (endpoints[f"last_{direction}_ge{k}"] & ~endpoints[f"ever_{direction}_ge{k}"]).sum(), "last event missing from ever event")
    for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS:
        partition = endpoints[[f"last_worsened_ge{k}", f"last_stable_pm{k}", f"last_improved_ge{k}"]].sum(axis=1)
        record(f"last_partition_{k}", partition.ne(1).sum(), "last categories must be exclusive and exhaustive")
        e, l = endpoints[f"ever_worsened_ge{k}"], endpoints[f"last_worsened_ge{k}"]
        record(f"ever_reconciliation_{k}", abs(int(e.sum()) - int((e & l).sum()) - int((e & ~l).sum())), "ever must equal ever-and-last plus ever-not-last")
    for name, actual, rebuilt in (("threshold_summary", summary, summarize_absolute_change_endpoints(endpoints)),
            ("ever_last_reconciliation", reconciliation, reconcile_absolute_change_endpoints(endpoints)),
            ("state_crosstab", crosstab, absolute_change_state_crosstab(endpoints)),
            ("compact_summary", compact, summarize_worsening_by_baseline_state(endpoints))):
        record(name, int(not actual.equals(rebuilt)), "table counts, denominators or percentages differ from patient endpoints")
    last = summary.loc[summary.assessment.eq("baseline_to_last")]
    partitions = last.groupby(["stratum", "threshold_abs"]).agg(events=("n_patients_event", "sum"), n=("n_patients_evaluable", "first"))
    record("summary_last_partition", partitions.events.ne(partitions.n).sum(), "last category counts do not sum to evaluable patients")
    record("patient_percentage_bounds", ((summary.pct_patients.notna()) & ~summary.pct_patients.between(0, 100)).sum(), "patient percentages outside 0-100")
    totals = crosstab.groupby("threshold_abs").n_patients.sum()
    record("crosstab_patient_totals", totals.ne(len(endpoints)).sum(), "crosstab must count patients once per threshold")
    out = pd.DataFrame(rows)
    if hard_fail and out.status.eq("fail").any():
        raise ValueError("Absolute-change QC failed: " + ", ".join(out.loc[out.status.eq("fail"), "check"]))
    return out


def absolute_change_refinement_qc(endpoints, sensitivity, opportunity, reconciliation, hard_fail=True):
    """Aggregate diagnostics only: no identifiers, exact dates or row dumps."""
    rows = []
    def record(check, failures, reason):
        rows.append({"check": check, "status": "fail" if failures else "pass",
                     "n_failures": int(failures), "reason": reason if failures else ""})

    for name, actual, rebuilt in (
            ("sensitivity_table", sensitivity, summarize_observation_opportunity_sensitivity(endpoints)),
            ("baseline_opportunity_table", opportunity, summarize_baseline_change_opportunity(endpoints))):
        record(name, int(not actual.equals(rebuilt)), "aggregate table differs from endpoint-derived summary")
    record("followup_assessments_vs_dates",
           (~(endpoints.n_distinct_essdai_followup_dates.ge(1)
              & endpoints.n_distinct_essdai_followup_dates.le(endpoints.n_essdai_followup_assessments)
              & endpoints.n_distinct_essdai_followup_dates.mod(1).eq(0))).sum(),
           "distinct follow-up dates must be positive integers, no greater than assessment counts; tied episodes retained")
    for stratifier, bands in observation_opportunity_bands(endpoints).items():
        record(f"{stratifier}_exhaustive", bands.isna().sum(), "some evaluable patients have no valid band")
        for _, state, g in absolute_change_strata(endpoints):
            table = sensitivity.loc[sensitivity.stratifier.eq(stratifier) & sensitivity.baseline_state.eq(state)]
            totals = table.groupby("threshold_abs")
            record(f"{stratifier}_{state}_denominators", totals.n_patients_evaluable.sum().ne(len(g)).sum(),
                   "bands must partition the evaluable stratum for each threshold")
            for assessment in ("ever", "last"):
                expected = pd.Series({k: int(g[f"{assessment}_worsened_ge{k}"].sum()) for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS})
                record(f"{stratifier}_{state}_{assessment}_totals",
                       totals[f"n_{assessment}_worsened"].sum().reindex(expected.index).ne(expected).sum(),
                       "band event totals disagree with primary endpoints")
            wide = table.pivot(index="band", columns="threshold_abs", values=["n_patients_evaluable", "n_ever_worsened", "n_last_worsened"])
            small, large = sorted(ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS)
            failures = wide["n_patients_evaluable"][small].ne(wide["n_patients_evaluable"][large]).sum()
            for event in ("n_ever_worsened", "n_last_worsened"):
                failures += wide[event][large].gt(wide[event][small]).sum()
            failures += table.n_last_worsened.gt(table.n_ever_worsened).sum()
            record(f"{stratifier}_{state}_nested", failures, "threshold denominators or event nesting disagree within bands")
        overall = sensitivity.loc[sensitivity.stratifier.eq(stratifier) & sensitivity.baseline_state.eq("Overall")]
        states = sensitivity.loc[sensitivity.stratifier.eq(stratifier) & sensitivity.baseline_state.isin(STATE_ORDER)]
        counts = ["n_patients_evaluable", "n_ever_worsened", "n_last_worsened", "n_ever_not_last"]
        expected = overall.set_index(["band", "threshold_abs"])[counts].sort_index()
        actual = states.groupby(["band", "threshold_abs"])[counts].sum().reindex(expected.index)
        record(f"{stratifier}_states_sum_to_overall", actual.ne(expected).to_numpy().sum(),
               "baseline-state counts must sum to Overall in every band")
    for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS:
        ever, last = endpoints[f"ever_worsened_ge{k}"], endpoints[f"last_worsened_ge{k}"]
        categories = ever_worsening_categories(endpoints, k)
        record(f"trajectory_last_implies_ever_{k}", (last & ~ever).sum(), "last worsening missing from ever flag")
        for stype, state, g in absolute_change_strata(endpoints):
            part = reconciliation.loc[reconciliation.stratum.eq(state) & reconciliation.threshold_abs.eq(k)].set_index("category")
            counts = categories.loc[g.index].value_counts()
            failures = abs(int(counts.sum()) - len(g))
            for category, original in zip(EVER_WORSENING_CATEGORIES, (f"never_ge{k}", f"ever_ge{k}_not_last", f"ever_ge{k}_and_last")):
                failures += abs(int(counts.get(category, 0)) - int(part.loc[original, "n_patients_event"]))
            record(f"trajectory_reconciliation_{state}_{k}", failures, "plot categories must partition and reconcile within each baseline stratum")
        for direction, possible in (("improve", endpoints.baseline_essdai.ge(k)),
                ("worsen", endpoints.baseline_essdai.add(k).le(ESSDAI_MAX_VALID))):
            status = "improved" if direction == "improve" else "worsened"
            for assessment in ("ever", "last"):
                record(f"{assessment}_{direction}_mathematically_possible_{k}",
                       (endpoints[f"{assessment}_{status}_ge{k}"] & ~possible).sum(),
                       "observed change cannot exceed mathematical baseline opportunity")
            part = opportunity.loc[opportunity.threshold_abs.eq(k)]
            failures = (part[f"n_can_{direction}_by_k"] + part[f"n_cannot_{direction}_by_k"]).ne(part.n_evaluable).sum()
            failures += part[f"n_last_{status}_all"].ne(part[f"n_last_{status}_among_possible"]).sum()
            record(f"{direction}_opportunity_partition_{k}", failures, "possibility must partition evaluable patients and preserve all real events")
    out = pd.DataFrame(rows)
    if hard_fail and out.status.eq("fail").any():
        raise ValueError("Absolute-change refinement QC failed; inspect aggregate check names and reasons")
    return out


def availability(df, measures):
    rows = []
    for name, col in measures.items():
        valid = df[col].notna() if col in df else pd.Series(False, index=df.index)
        z = df.loc[valid]
        counts = z.groupby("patient_id").size()
        dates = z.groupby("patient_id").clinical_anchor_date.nunique()
        spans = z.groupby("patient_id")[TIME].agg(lambda s: s.max() - s.min())
        rows.append({"measure": name, "n_observations": len(z),
                     "n_patients_any": z.patient_id.nunique(), "n_patients_repeated": int(counts.ge(2).sum()),
                     "n_patients_distinct_dates_ge2": int(dates.ge(2).sum()),
                     "median_measurements_per_patient": counts.median(),
                     "median_observed_span_years": spans.median(),
                     "q1_observed_span_years": spans.quantile(.25), "q3_observed_span_years": spans.quantile(.75)})
    return pd.DataFrame(rows)


def select_one_episode_per_patient_per_window(df):
    """Select independently of outcome availability, preventing visit weighting."""
    x = df.copy()
    times = pd.to_numeric(x[TIME], errors="coerce")
    x["time_window"] = pd.Series(pd.NA, index=x.index, dtype="string")
    official = x.is_clinical_baseline.eq(True)
    x.loc[official, "time_window"] = "baseline"
    follow = ~official & times.gt(0) & np.isfinite(times)
    x.loc[follow, "time_window"] = pd.cut(times.loc[follow], [0, 1, 2, 3, 5, np.inf],
                                         labels=TIME_WINDOWS[1:]).astype("string")
    x = x.loc[x.time_window.notna()].copy()
    centers = {">0-1y": .5, ">1-2y": 1.5, ">2-3y": 2.5, ">3-5y": 4.}
    x["_distance"] = (x[TIME] - x.time_window.map(centers)).abs()
    x.loc[x.time_window.eq(">5y"), "_distance"] = x.loc[x.time_window.eq(">5y"), TIME]
    x.loc[x.time_window.eq("baseline"), "_distance"] = 0.
    if x.loc[x.time_window.eq("baseline")].patient_id.duplicated().any():
        raise ValueError("multiple official baselines in descriptive windows")
    x = x.sort_values(["patient_id", "time_window", "_distance", "clinical_anchor_date",
                       "clinical_episode_id"], kind="stable")
    x = x.drop_duplicates(["patient_id", "time_window"])
    x["selection_rule"] = WINDOW_SELECTION
    return x.drop(columns="_distance")


def missingness_by_time(selected, measures):
    rows = []
    for name, col in measures.items():
        for period in TIME_WINDOWS:
            g = selected.loc[selected.time_window.eq(period)]
            valid = g[col].notna() if col in g else pd.Series(False, index=g.index)
            eligible = g.patient_id.nunique()
            evaluable = g.loc[valid, "patient_id"].nunique()
            rows.append({"measure": name, "time_window": period,
                         "n_patients_eligible": eligible, "n_patients_evaluable": evaluable,
                         "n_patients_missing": eligible - evaluable,
                         "pct_missing": 100*(eligible - evaluable)/eligible if eligible else np.nan,
                         "n_rows": len(g), "selection_rule": WINDOW_SELECTION})
    return pd.DataFrame(rows)


def domain_activity_by_time(selected, resolved):
    rows = []
    for domain in DOMAINS:
        col = resolved.get(domain)
        for period in TIME_WINDOWS:
            g = selected.loc[selected.time_window.eq(period)]
            z = pd.to_numeric(g[col], errors="coerce").dropna() if col else pd.Series(dtype=float)
            rows.append({"domain": domain, "time_window": period, "n_evaluable": len(z),
                         "pct_active": 100*z.gt(0).mean() if len(z) else np.nan,
                         "selection_rule": WINDOW_SELECTION})
    return pd.DataFrame(rows)


def progression_attrition(df, measures, baseline_ids):
    """Sequential patient exclusions; the last set equals continuous_model_data."""
    rows = []
    initial = set(baseline_ids)
    for name, col in measures.items():
        obs = df.loc[df[col].notna()] if col in df else df.iloc[:0]
        counts = obs.groupby("patient_id").size()
        dates = obs.groupby("patient_id").clinical_anchor_date.nunique()
        eligible = set(continuous_model_data(df, col).patient_id)
        steps = [
            ("canonical_baseline_cohort", "Canonical Step 11 baseline cohort", initial),
            ("at_least_one_outcome", ">=1 observed outcome", set(counts.index)),
            ("at_least_two_outcomes", ">=2 observed outcome rows", set(counts.index[counts.ge(2)])),
            ("distinct_dates", ">=2 distinct valid outcome dates", set(dates.index[dates.ge(2)])),
            ("valid_time", "After dropping invalid/negative/nonfinite times, >=2 dates and times", eligible),
            ("final_modeled_cohort", "Final eligible cohort supplied to longitudinal model", eligible)]
        remaining = initial.copy()
        for order, (step, description, keep) in enumerate(steps, 1):
            previous = len(remaining)
            remaining &= keep
            rows.append({"outcome": name, "step_order": order, "step": step,
                         "description": description, "n_remaining": len(remaining),
                         "n_excluded_at_step": previous - len(remaining)})
    return pd.DataFrame(rows)


def same_date_episode_qc(df):
    valid = df.loc[df.clinical_anchor_date.notna()]
    dup = valid.duplicated(["patient_id", "clinical_anchor_date"], keep=False)
    groups = valid.loc[dup].groupby(["patient_id", "clinical_anchor_date"]).size()
    return pd.DataFrame([{"n_same_date_episode_rows": int(dup.sum()),
        "n_same_date_patient_dates": len(groups), "n_patients_affected": valid.loc[dup, "patient_id"].nunique(),
        "n_zero_interval_pairs": int((groups - 1).sum()),
        "policy": "retained as distinct canonical episodes; zero-duration transition intervals excluded"}])
