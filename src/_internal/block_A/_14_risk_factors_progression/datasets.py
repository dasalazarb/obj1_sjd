"""Construction of analysis datasets."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from config import CHANGE_THRESHOLDS
from src._internal.block_A import _13_disease_activity_progression as step13
from .composition import derive_other_domain_adjustments
from .contracts import DOMAINS, ESSDAI, KEYS, TIME
from .predictors import (
    build_predictor_registry,
    domain_values,
    _evaluation_columns,
    predictor_values,
    resolve_predictors,
)


def read_table(path: Path) -> pd.DataFrame:
    return step13.read_table(Path(path))


def attach_episode_context(integrated, baseline, context):
    """Join canonical Step 10 evaluability/lab/provenance metadata, never predictors.

    Step 10 deliberately partitions its analytic and context products. Step 11
    remains the sole baseline selector; enrich its existing episode keys only.
    """
    frames = [integrated.copy(), baseline.copy(), context.copy()]
    for frame in frames:
        for key in KEYS:
            if key not in frame or frame[key].isna().any():
                raise ValueError("Step 10 context join requires nonmissing episode keys")
            frame[key] = frame[key].astype("string")
        if frame.duplicated(KEYS).any():
            raise ValueError("Step 10 context join has duplicate episode keys")
    integrated, baseline, context = frames
    if set(map(tuple, integrated[KEYS].to_numpy())) != set(map(tuple, context[KEYS].to_numpy())):
        raise ValueError("Step 10 context episode keys disagree with integrated data")
    provenance_fields = {"source_protocol", "_essdai_total_version", "_essdai_version", "_essdai_domain_version",
                         "essdai_total_source", "_essdai_resolution_method"}
    allowed = [c for c in context if c in provenance_fields or c.endswith(("_evaluable", "_valid", "__measurement_date",
                                                "__days_from_anchor", "__unit", "__n_measurements"))]
    allowed += [c for c in ("_essdai_version", "_essdai_total_version", "essdai_total_source")
                if c in context and c not in allowed]
    out = []
    for frame in (integrated, baseline):
        shared = [c for c in allowed + ["clinical_anchor_date"] if c in frame and c in context]
        checked = frame[KEYS+shared].merge(context[KEYS+shared], on=KEYS, how="left", validate="one_to_one", suffixes=("_source", "_context"))
        for col in shared:
            a, b = checked[col+"_source"], checked[col+"_context"]
            if col.endswith("date"):
                a, b = pd.to_datetime(a, errors="coerce"), pd.to_datetime(b, errors="coerce")
            if not (a.eq(b) | (a.isna() & b.isna())).all():
                raise ValueError(f"Step 10 context conflicts with source: {col}")
        additional = [c for c in allowed if c not in frame]
        enriched = frame.merge(context[KEYS+additional], on=KEYS, how="left", validate="one_to_one")
        enriched.attrs = frame.attrs.copy()
        out.append(enriched)
    return tuple(out)


def validate_inputs(integrated, baseline, progression=None):
    """Fail on conflicting official baselines, chronology, values or episode keys."""
    df = step13.validate_inputs(integrated, baseline)
    baseline = baseline.copy()
    baseline.patient_id = baseline.patient_id.astype("string")
    baseline.clinical_episode_id = baseline.clinical_episode_id.astype("string")
    for col in ("clinical_anchor_date", "clinical_baseline_date"):
        if col not in baseline:
            raise ValueError(f"Step 11 baseline lacks {col}")
        baseline[col] = pd.to_datetime(baseline[col], errors="coerce")
    actual = df.loc[df.is_clinical_baseline.eq(True)].set_index("patient_id")
    official = baseline.set_index("patient_id").reindex(actual.index)
    for col in ("clinical_anchor_date", "clinical_baseline_date", ESSDAI):
        if col not in official or not actual[col].eq(official[col]).fillna(False).where(
                ~(actual[col].isna() & official[col].isna()), True).all():
            raise ValueError(f"Step 11 official baseline conflicts with Step 10: {col}")
    for spec in resolve_predictors(build_predictor_registry(), baseline, df):
        col = spec.baseline_column
        if col and col in actual and col in official:
            if not (actual[col].eq(official[col]) | (actual[col].isna() & official[col].isna())).all():
                raise ValueError(f"Step 11 official baseline predictor conflicts with Step 10: {col}")
    if df.clinical_anchor_date.isna().any():
        raise ValueError("Missing canonical clinical anchor date; cannot establish adjacency")
    for _, g in df.groupby("patient_id"):
        order = g.sort_values("clinical_visit_number", kind="stable")
        if not order.clinical_anchor_date.is_monotonic_increasing:
            raise ValueError("Clinical dates not monotonic in canonical visit order")
    dates = (df.clinical_anchor_date - df.clinical_baseline_date).dt.total_seconds() / (86400 * 365.25)
    if not np.allclose(dates, df[TIME], atol=1/365.25, equal_nan=False):
        raise ValueError("Canonical follow-up time conflicts with baseline dates")
    for domain in DOMAINS:
        for col in step13.DOMAIN_ALIASES[domain]:
            if col not in df:
                continue
            scores = pd.to_numeric(df[col], errors="coerce")
            if (~scores.dropna().isin([0, 1, 2, 3])).any():
                raise ValueError(f"Domain ordinal score outside 0-3: {col}")
            for flag in _evaluation_columns(df, col):
                if (df[flag].eq(False).fillna(False) & scores.notna()).any():
                    raise ValueError(f"Domain score/evaluability contradiction: {col}")
    if progression is not None:
        p = progression.copy()
        if "essdai_total" in p and ESSDAI not in p:
            p = p.rename(columns={"essdai_total": ESSDAI})
        for col in KEYS:
            if col not in p or p[col].isna().any():
                raise ValueError("Step 13 progression has missing episode keys")
            p[col] = p[col].astype("string")
        if p.duplicated(KEYS).any():
            raise ValueError("Step 13 progression has duplicate keys")
        left = df.assign(clinical_episode_id=df.clinical_episode_id.astype("string")).set_index(KEYS)
        right = p.set_index(KEYS)
        if set(left.index) != set(right.index):
            raise ValueError("Step 13 progression episode keys disagree with Step 10")
        right = right.reindex(left.index)
        for col in (ESSDAI, "clinical_anchor_date", TIME):
            if col in right:
                a, b = left[col], right[col]
                if col == "clinical_anchor_date":
                    b = pd.to_datetime(b, errors="coerce")
                if not (a.eq(b) | (a.isna() & b.isna())).all():
                    raise ValueError(f"Step 13 progression disagrees with Step 10: {col}")
        state_col = next((c for c in ("essdai_activity_state", "activity_state") if c in right), None)
        if state_col:
            if not step13.classify_essdai_series(left[ESSDAI]).astype("string").eq(
                    right[state_col].astype("string")).all():
                raise ValueError("Step 13 activity states disagree with canonical definitions")
    return (df.sort_values(["patient_id", "clinical_anchor_date", "clinical_visit_number", "clinical_episode_id"], kind="stable"),
            baseline.sort_values("patient_id", kind="stable").reset_index(drop=True))


def build_baseline_analysis_dataset(baseline, registry):
    out = baseline.copy()  # Never select/reconstruct baseline from longitudinal rows.
    out["baseline_essdai"] = pd.to_numeric(out[ESSDAI], errors="coerce")
    out["baseline_activity_state"] = step13.classify_essdai_series(out.baseline_essdai)
    out["eligible_ge5"] = out.baseline_activity_state.eq("Low")
    out["eligible_high"] = out.baseline_activity_state.eq("Moderate")
    for spec in registry:
        out["pred__" + spec.name] = predictor_values(baseline, spec, True)
        if spec.family == "laboratory":
            unit = spec.baseline_column.removesuffix("__value") + "__unit" if spec.baseline_column else ""
            out["pred_unit__" + spec.name] = baseline.get(unit, pd.Series(pd.NA, index=baseline.index, dtype="string"))
    for domain in DOMAINS:
        out["eligible_new_" + domain] = domain_values(baseline, domain).eq(0)
    out["eligible_any_new_domain"] = out[["eligible_new_" + d for d in DOMAINS]].any(axis=1)
    return out


INTERVAL_COLUMNS = ["patient_id", "from_clinical_episode_id", "to_clinical_episode_id",
    "from_date", "to_date", "interval_days", "interval_years", "start_time", "stop_time",
    "from_essdai", "to_essdai", "delta_essdai", "from_activity_state", "to_activity_state",
    "event_cross_ge5", "event_cross_high", "at_risk_first_ge5", "event_first_ge5",
    "at_risk_any_new_domain", "event_any_new_domain", "from_essdai_version",
    "from_essdai_total_version", "from_essdai_total_source"]


def build_lagged_interval_dataset(df, baseline, registry):
    """Adjacent episodes only, even when an intermediate outcome is missing.

    Event risk ends at the first observed event, regardless of predictor missingness.
    Incident domains require confirmed inactivity at official baseline and FROM.
    """
    values = {s.name: predictor_values(df, s, False) for s in registry if s.time_varying_column}
    domains = {d: domain_values(df, d) for d in DOMAINS}
    base = baseline.set_index("patient_id")
    rows = []
    for pid, g in df.groupby("patient_id", sort=True):
        g = g.sort_values(["clinical_anchor_date", "clinical_visit_number", "clinical_episode_id"], kind="stable")
        b = base.loc[pid]
        eligible_domains = {d for d in DOMAINS if bool(b["eligible_new_" + d])}
        seen_domains = set()
        seen_ge5 = not bool(b.eligible_ge5)
        for pos in range(len(g)):
            a = g.iloc[pos]
            # Update from all episodes, including invalid/zero-length intervals.
            seen_ge5 |= a[ESSDAI] >= step13.ESSDAI_MODERATE_OR_HIGH_CUTOFF if pd.notna(a[ESSDAI]) else False
            seen_domains.update(d for d in DOMAINS if pd.notna(domains[d].loc[a.name]) and domains[d].loc[a.name] > 0)
            if pos == len(g) - 1:
                continue
            z = g.iloc[pos + 1]
            days = (z.clinical_anchor_date - a.clinical_anchor_date).total_seconds()/86400
            if days <= 0:
                continue
            av, zv = a[ESSDAI], z[ESSDAI]
            known = pd.notna(av) and pd.notna(zv)
            row = {"patient_id": pid, "from_clinical_episode_id": str(a.clinical_episode_id),
                "to_clinical_episode_id": str(z.clinical_episode_id),
                "from_date": a.clinical_anchor_date, "to_date": z.clinical_anchor_date,
                "interval_days": days, "interval_years": days/365.25,
                "start_time": a[TIME], "stop_time": z[TIME], "from_essdai": av, "to_essdai": zv,
                "delta_essdai": zv-av, "from_activity_state": step13.classify_essdai_activity(av),
                "to_activity_state": step13.classify_essdai_activity(zv),
                "event_cross_ge5": float(av < step13.ESSDAI_MODERATE_OR_HIGH_CUTOFF and zv >= step13.ESSDAI_MODERATE_OR_HIGH_CUTOFF) if known else np.nan,
                "event_cross_high": float(step13.classify_essdai_activity(av) == "Moderate" and step13.classify_essdai_activity(zv) == "High") if known else np.nan,
                "at_risk_first_ge5": known and not seen_ge5,
                "from_essdai_version": a.get("_essdai_version", pd.NA),
                "from_essdai_total_version": a.get("_essdai_total_version", pd.NA),
                "from_essdai_total_source": a.get("essdai_total_source", "Step 10 official total; original producer provenance unavailable"),
                "event_first_ge5": float(zv >= step13.ESSDAI_MODERATE_OR_HIGH_CUTOFF) if known and not seen_ge5 else np.nan}
            for name, series in values.items():
                row["pred__" + name] = series.loc[a.name]
            for spec in registry:
                if spec.family == "laboratory" and spec.time_varying_column:
                    unit = spec.time_varying_column.removesuffix("__value") + "__unit"
                    row["pred_unit__" + spec.name] = a.get(unit, pd.NA)
            for d in DOMAINS:
                fr, to = domains[d].loc[a.name], domains[d].loc[z.name]
                risk = d in eligible_domains and d not in seen_domains and fr == 0 and pd.notna(to)
                row["from_domain_" + d], row["to_domain_" + d] = fr, to
                row["at_risk_new_" + d] = bool(risk)
                row["event_new_domain_" + d] = float(to > 0) if risk else np.nan
            remaining = eligible_domains - seen_domains
            # A negative global interval requires evaluation of ALL remaining
            # baseline-inactive domains; partial negative panels are unknown.
            global_start = bool(remaining) and all(row["from_domain_" + d] == 0 for d in remaining)
            new_positive = any(pd.notna(row["to_domain_" + d]) and row["to_domain_" + d] > 0 for d in remaining)
            global_known = all(pd.notna(row["to_domain_" + d]) for d in remaining)
            risk_any = global_start and (new_positive or global_known) and not bool(eligible_domains & seen_domains)
            row["at_risk_any_new_domain"] = risk_any
            row["event_any_new_domain"] = float(new_positive) if risk_any else np.nan
            rows.append(row)
    extra = ["pred__" + s.name for s in registry if s.time_varying_column]
    extra += ["pred_unit__" + s.name for s in registry if s.family == "laboratory" and s.time_varying_column]
    extra += [prefix + d for d in DOMAINS for prefix in
              ("from_domain_", "to_domain_", "at_risk_new_", "event_new_domain_")]
    out = pd.DataFrame(rows, columns=INTERVAL_COLUMNS + extra)
    out = out.merge(baseline[["patient_id", "baseline_essdai", "pred__age", "pred__sex", "pred__duration"]]
                     .rename(columns={"pred__age": "age", "pred__sex": "sex", "pred__duration": "duration"}),
                     on="patient_id", how="left", validate="many_to_one")
    out, qc = derive_other_domain_adjustments(out, registry)
    out.attrs["domain_composition_qc"] = qc.to_dict("records")
    return out


RISK_COLUMNS = ["patient_id", "target_domain", "risk_start_date", "risk_end_date",
    "time_years", "event", "event_date", "baseline_target_domain_score", "last_non_event_time_years"]


def build_domain_risk_sets(df, baseline):
    """First observed incident activity, censor only at an evaluable assessment."""
    domains = {d: domain_values(df, d) for d in DOMAINS}
    rows = []
    for pid, g in df.groupby("patient_id", sort=True):
        b = baseline.loc[baseline.patient_id.eq(pid)].iloc[0]
        after = g.loc[g.clinical_anchor_date.gt(b.clinical_baseline_date)]
        if after.empty:
            continue
        eligible = [d for d in DOMAINS if b["eligible_new_" + d]]
        for d in [*eligible, "any_new_domain"]:
            scores = domains[d].reindex(after.index) if d != "any_new_domain" else None
            positive = scores.gt(0) if scores is not None else pd.DataFrame(
                {k: domains[k].reindex(after.index).gt(0) for k in eligible}).any(axis=1)
            evaluable = scores.notna() if scores is not None else pd.DataFrame(
                {k: domains[k].reindex(after.index).notna() for k in eligible}).all(axis=1)
            if not eligible or not (positive | evaluable).any():
                continue
            event = bool(positive.any())
            end = after.loc[positive].iloc[0] if event else after.loc[evaluable].iloc[-1]
            prior = after.loc[evaluable & ~positive & after.clinical_anchor_date.lt(end.clinical_anchor_date)]
            years = (end.clinical_anchor_date - b.clinical_baseline_date).total_seconds()/(86400*365.25)
            rows.append({"patient_id": pid, "target_domain": d,
                "risk_start_date": b.clinical_baseline_date, "risk_end_date": end.clinical_anchor_date,
                "time_years": years, "event": int(event),
                "event_date": end.clinical_anchor_date if event else pd.NaT,
                "baseline_target_domain_score": 0,
                "last_non_event_time_years": (prior.iloc[-1].clinical_anchor_date - b.clinical_baseline_date).days/365.25 if len(prior) else 0})
    return pd.DataFrame(rows, columns=RISK_COLUMNS).merge(baseline, on="patient_id", how="left", validate="many_to_one")


def build_worsening_sensitivity_risk_set(df, baseline):
    """Only total ESSDAI uses the upstream legacy +5 change sensitivity."""
    rows = []
    cutoff = CHANGE_THRESHOLDS["essdai_legacy_worsening"]
    for pid, g in df.groupby("patient_id"):
        b = baseline.loc[baseline.patient_id.eq(pid)].iloc[0]
        if pd.isna(b.baseline_essdai):
            continue
        after = g.loc[g.clinical_anchor_date.gt(b.clinical_baseline_date) & g[ESSDAI].notna()]
        if after.empty:
            continue
        events = (after[ESSDAI] - b.baseline_essdai).ge(cutoff)
        end = after.loc[events].iloc[0] if events.any() else after.iloc[-1]
        rows.append({"patient_id": pid, "event": int(events.any()),
                     "time_years": (end.clinical_anchor_date-b.clinical_baseline_date).days/365.25})
    return pd.DataFrame(rows, columns=["patient_id", "event", "time_years"]).merge(baseline, on="patient_id", validate="one_to_one")
