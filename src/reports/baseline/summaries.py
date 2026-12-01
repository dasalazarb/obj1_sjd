"""Aggregate-only chart and table responses."""
from collections import defaultdict
import math
import numpy as np
import pandas as pd

from . import registry as reg
from .artifacts import PATIENT
from .filters import category, check, interval, numeric, text, Selection


def counts(n, observed, valid):
    return {"selected": int(n), "observed": int(observed), "valid": int(valid),
            "missing": int(n - observed), "invalid": int(observed - valid)}


def ratio(event, denominator):
    return 100 * event / denominator if denominator else None


def describe(frame, field):
    values = numeric(frame, field).dropna()
    info = counts(len(frame), frame[field].notna().sum(), len(values))
    return {**info, "median": values.median() if len(values) else None,
            "q1": values.quantile(.25) if len(values) else None,
            "q3": values.quantile(.75) if len(values) else None,
            "mean": values.mean() if len(values) else None,
            "sd": values.std(ddof=1) if len(values) > 1 else None}


def categorical(frame, field):
    values = category(frame, field)
    n = int(values.notna().sum())
    return {**counts(len(frame), n, n), "counts": {str(key): int(value) for key, value in values.value_counts().items()}}


def predicate(scope, field, op, **kwargs):
    return {"scope": scope, "field": field, "op": op, **kwargs}


def mark(label, value, *, action=None, **meta):
    return {"label": str(label), "value": value, "filter": action, **meta}


def groups(frame, grouped=True):
    yield "Overall", frame
    if grouped:
        for group in reg.baseline.POP_ORDER:
            yield group, frame.loc[frame.pop_status.eq(group)]


def fixed_bins(values, preferred=None):
    if values.notna().sum() == 0:
        return list(preferred) if preferred is not None else [0., 1.]
    lo, hi = float(values.min()), float(values.max())
    width = 10 ** math.floor(math.log10((hi - lo) / 8)) if hi > lo else 1.
    if preferred is not None:
        starting = list(preferred)
        if lo < starting[0]:
            starting.insert(0, lo - width if lo % width == 0 else math.floor(lo / width) * width)
        if hi > starting[-1]:
            starting.append((math.floor(hi / width) + 1) * width)
        return starting
    step = max(width, math.ceil((hi - lo) / (12 * width)) * width)
    first = math.floor(lo / step)
    last = math.floor(hi / step) + 1
    return [index * step for index in range(first, last + 1)]


def bins(edges):
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        yield [lo, hi, i == len(edges) - 2]


def bin_label(bounds):
    return f"{bounds[0]:.4g}–{bounds[1]:.4g}"


def distribution(frame, native, field, scope, preferred=None, allow_filter=True):
    data = []
    values, reference = numeric(frame, field), numeric(native, field)
    info = describe(frame, field)
    for bounds in bins(fixed_bins(reference, preferred)):
        n, overall = int(interval(values, bounds).sum()), int(interval(reference, bounds).sum())
        action = predicate(scope, field, "range", bounds=bounds) if allow_filter else None
        data.append(mark(bin_label(bounds), n, action=action, denominator=info["valid"], bounds=bounds,
                         reference=overall))
    return {"type": "histogram", "data": data, "coverage": info}


def baseline_chart(chart, field, mode, frame, native):
    if chart == "joint":
        return joint(frame, native)
    if chart == "coverage":
        return coverage(frame, mode)
    if chart in ("activity_matrix", "phenotype_matrix"):
        data = []
        for variable in reg.CHARTS[chart]["fields"]:
            if variable in frame:
                data.extend(group_summaries(frame, variable))
        return {"type": "matrix", "data": data}
    if chart == "serology" and mode == "Positivity by Pop":
        data = group_summaries(frame, field)
        for point in data:
            positive = point["coverage"]["counts"].get("Positive", 0)
            point["label"] = point["group"]
            point["value"] = ratio(positive, point["denominator"])
        return {"type": "bars", "data": data, "unit": "% positive among observed"}
    if chart == "overlap":
        data = []
        universe = sorted(category(native, field).dropna().unique())
        for group, subset in groups(frame):
            summary = categorical(subset, field)
            for level in universe:
                event = summary["counts"].get(level, 0)
                value = event if mode == "Count" else ratio(event, summary["observed"])
                data.append(mark(level, value, group=group, event=event,
                                 denominator=summary["observed"], coverage=summary, field=field,
                                 action=predicate("baseline", field, "in", values=[level])))
        return {"type": "stack", "data": data, "unit": "patients" if mode == "Count" else "% observed"}
    if reg.kind(field) == "numeric":
        if mode == "Histogram":
            return distribution(frame, native, field, "baseline")
        data = group_summaries(frame, field)
        if len(frame) != len(native):
            for point, reference in zip(data, group_summaries(native, field)):
                point["reference"] = reference["value"]
        return {"type": "interval", "data": data, "coverage": describe(frame, field), "interval": "IQR"}
    summary = categorical(frame, field)
    ref = categorical(native, field)
    levels = sorted(ref["counts"], key=lambda level: (-summary["counts"].get(level, 0), level))
    if field in reg.BINARY:
        levels = ["Positive", *[value for value in ("Negative", "Other observed") if value in levels]]
    data = []
    for level in levels:
        event = summary["counts"].get(level, 0)
        data.append(mark(level, event, reference=ref["counts"].get(level, 0), event=event,
                         denominator=summary["observed"],
                         action=predicate("baseline", field, "in", values=[level]) if level in ref["counts"] else None))
    return {"type": "bars", "data": data, "coverage": summary}


def group_summaries(frame, field):
    data = []
    for group, subset in groups(frame):
        if reg.kind(field) == "numeric":
            info = describe(subset, field)
            value = info["median"]
            extra = {"low": info["q1"], "high": info["q3"], "denominator": info["valid"]}
        else:
            info = categorical(subset, field)
            event = info["counts"].get("Positive", 0)
            value = ratio(event, info["observed"])
            extra = {"event": event, "denominator": info["observed"]}
        action = predicate("baseline", "pop_status", "in", values=[group]) if group != "Overall" and len(subset) else None
        data.append(mark(reg.label(field), value, group=group, field=field, coverage=info, action=action,
                         unit=reg.BASE_UNITS.get(field, "% observed" if field in reg.BINARY else "verify source unit"),
                         **extra))
    return data


def coverage(frame, mode):
    data = []
    for group, subset in groups(frame, mode == "By Pop"):
        for field in reg.FIELDS:
            if field not in frame:
                continue
            observed = subset[field].notna().sum()
            valid = reg.baseline.validity_mask(subset, field).sum()
            info = counts(len(subset), observed, valid)
            data.append(mark(reg.label(field), ratio(valid, len(subset)), group=group, field=field,
                             coverage=info, event=int(valid), denominator=len(subset),
                             action=predicate("baseline", field, "evaluable")))
    data.sort(key=lambda item: (item["value"] is None, -(item["value"] or 0), item["label"]))
    return {"type": "coverage" if mode != "By Pop" else "heat", "data": data, "unit": "% valid"}


def joint(frame, native):
    x, y = numeric(frame, "essdai_total"), numeric(frame, "esspri_total")
    x_all, y_all = numeric(native, "essdai_total"), numeric(native, "esspri_total")
    x_edges = fixed_bins(x_all, [0, 5, 10, 20, 40, 123])
    y_edges = fixed_bins(y_all, [0, 2.5, 5, 7.5, 10])
    pair = int((x.notna() & y.notna()).sum())
    observed = int(frame[["essdai_total", "esspri_total"]].notna().all(axis=1).sum())
    data = []
    for row in bins(y_edges):
        for col in bins(x_edges):
            n = int((interval(x, col) & interval(y, row)).sum())
            data.append(mark(bin_label(col), n, group=bin_label(row), denominator=pair, bounds=col,
                             action=predicate("baseline", "essdai_esspri", "rectangles", boxes=[[col, row]])))
    return {"type": "heat", "data": data, "coverage": counts(len(frame), observed, pair),
            "axes": ["ESSDAI (threshold 5)", "ESSPRI (threshold 5)"]}


def followup_chart(chart, field, frame, native, release):
    if chart == "retention":
        data = []
        for name, days in reg.followup.RETENTION_THRESHOLDS.items():
            event, reference = int(frame.followup_days.ge(days).sum()), int(native.followup_days.ge(days).sum())
            data.append(mark(name, ratio(event, len(frame)), event=event, denominator=len(frame),
                             reference=ratio(reference, len(native)), days=days,
                             action=predicate("followup", "followup_days", "gte", value=days)))
        return {"type": "line", "data": data, "unit": "% of eligible patients",
                "coverage": describe(frame, "followup_days")}
    if chart == "timeline":
        spine = release.timeline
        selected = spine.loc[spine[PATIENT].isin(frame[PATIENT])]
        valid = selected.loc[selected.clinical_visit_number.notna()]
        edges = fixed_bins(spine.elapsed_days, [0, 182, 365, 730, 1095, 1826, 3652])
        data = []
        for visit in sorted(spine.clinical_visit_number.dropna().unique()):
            for bounds in bins(edges):
                event = (valid.clinical_visit_number.eq(visit) & interval(valid.elapsed_days, bounds)).sum()
                data.append(mark(bin_label(bounds), int(event), group=f"Visit {int(visit)}", denominator=len(valid),
                                 action=predicate("followup", "timeline", "visit_window", visit=int(visit), bounds=bounds)))
        counted = int(frame.n_clinical_episodes.sum())
        return {"type": "heat", "data": data, "axes": ["Days since official baseline", "Official clinical visit"],
                "coverage": counts(counted, len(selected), len(valid)), "unit": "episodes"}
    if field == "gap_days":
        intervals = release.follow[1]
        eligible = intervals.loc[intervals[PATIENT].isin(frame[PATIENT])]
        result = distribution(eligible, intervals, field, "followup", allow_filter=False)
        result["unit"] = "days (eligible intervals)"
    else:
        result = distribution(frame, native, field, "followup")
        result["unit"] = reg.FOLLOW_FIELDS[field]
    thresholds = []
    if chart == "episodes":
        for bound in (2, 3, 5, 10):
            thresholds.append(mark(f"≥{bound} episodes", int(frame.n_clinical_episodes.ge(bound).sum()),
                                   denominator=len(frame), action=predicate("followup", "n_clinical_episodes", "gte",
                                                                            value=bound)))
    if chart == "gaps":
        for name, bound in zip(reg.GAP_FIELDS, (180, 365, 730)):
            thresholds.append(mark(f"Gap >{bound} days", int(frame[name].sum()), denominator=len(frame),
                                   action=predicate("followup", name, "true")))
    result["thresholds"] = thresholds
    return result


def lab_chart(chart, field, mode, frame, release, active):
    _, numeric_official, categorical_official, heterogeneous = release.lab
    subset = frame.loc[frame.lab_id.eq(field)]
    analyte_n = int(subset[PATIENT].nunique())
    if chart == "lab_category":
        summary = (reg.labs.summarize_categorical_by_group_visit(subset) if active
                   else categorical_official.loc[categorical_official.lab_id.eq(field)])
        coverage_by_visit = defaultdict(set)
        observed = subset.loc[subset.value_status.eq("documented_nonnumeric")
                              & subset.raw_selected_value.astype("string").str.strip().fillna("").ne("")]
        for group, visit, patient in zip(observed.class_group, observed.clinical_visit_number, observed[PATIENT]):
            coverage_by_visit[(group, visit)].add(patient)
        data = []
        for row in summary.itertuples():
            visit = int(row.clinical_visit_number)
            data.append(mark(row.category_full, int(row.n_patients), group=row.class_group, visit=visit,
                             denominator=len(coverage_by_visit[(row.class_group, visit)]), event=int(row.n_patients),
                             action=predicate("lab", field, "lab_category", group=row.class_group, visit=visit,
                                              value=row.category_full)))
        return {"type": "lab_category", "data": data, "unit": "patients", "analyte_n": analyte_n}
    if chart == "lab_numeric" and field in heterogeneous:
        return {"status": "unavailable", "reason": "Step 01 includes mixed or undocumented numeric units."}
    summary = (reg.labs.summarize_observed_by_group_visit(subset, reps=1) if active
               else numeric_official.loc[numeric_official.lab_id.eq(field)])
    median = mode == "Median / IQR"
    comparable_ci = (not active and not median)
    data = []
    for row in summary.itertuples():
        visit = int(row.clinical_visit_number)
        n = int(row.n_patients_numeric)
        statuses = {status: int(getattr(row, col)) for status, col in {
            "Numeric": "n_numeric_values", "Documented nonnumeric / excluded nonresult": "n_documented_nonnumeric",
            "Not measured": "n_not_measured", "Censored": "n_censored",
            "Conflict or noncomparable": "n_conflict_or_noncomparable"}.items()}
        denominator = sum(statuses.values())
        if chart == "lab_coverage":
            value = ratio(n, denominator)
        else:
            value = row.median if median else row.mean
        data.append(mark(f"Visit {visit}", value, visit=visit, group=row.class_group, denominator=denominator,
                         n_numeric=n, statuses=statuses, history_n=int(row.n_total_group),
                         low=(row.q25 if median else row.ci95_low if comparable_ci else None),
                         high=(row.q75 if median else row.ci95_high if comparable_ci else None),
                         action=predicate("lab", field, "lab_visit", group=row.class_group, visit=visit)))
    return {"type": "heat" if chart == "lab_coverage" else "lab_numeric", "data": data, "analyte_n": analyte_n,
            "unit": "% valid numeric" if chart == "lab_coverage" else (
                next(iter(summary.unit.dropna()), None) if "unit" in summary else None),
            "note": ("Selected estimates omit bootstrap intervals because run settings are unverified."
                     if active and not median and chart == "lab_numeric" else None),
            "interval": ("IQR" if median else "95% patient-cluster bootstrap CI" if comparable_ci else None)
            if chart == "lab_numeric" else None}


def crosswalk(frame, release, baseline_selected):
    history = frame[[PATIENT, "class_group"]].drop_duplicates()
    matched = baseline_selected[[PATIENT, "pop_status"]].merge(history, on=PATIENT, validate="one_to_one")
    data = []
    for pop, group in groups(matched):
        for history_group in reg.labs.GROUPS:
            data.append(mark(history_group, int(group.class_group.eq(history_group).sum()),
                             group=pop, denominator=len(group)))
    return {"type": "heat", "data": data, "unit": "matched patients",
            "matched_baseline": len(matched), "unmatched_baseline": len(baseline_selected) - len(matched)}


def per_scope(release, selection):
    return {scope: selection.for_scope(scope) for scope in selection.frames}


def selected_plot(release, selection, scoped, slot):
    check(isinstance(slot, dict))
    chart = slot.get("chart")
    check(text(chart) and chart in reg.CHARTS and text(slot.get("id")))
    spec = reg.CHARTS[chart]
    scope = spec["scope"]
    fields = spec["fields"]
    default = fields[0] if fields else None
    field = slot.get("field", default)
    modes = spec["modes"] or (["Median / IQR", "Histogram"] if field in reg.FIELDS
                               and reg.kind(field) == "numeric" and chart not in {"joint", "activity_matrix", "phenotype_matrix"}
                               else [])
    mode = slot.get("mode", modes[0] if modes else None)
    check(mode is None or mode in modes)
    output = {"slot_id": slot["id"], "chart_id": chart, "field": field, "status": "ok",
              "source": {"baseline": "Step 11 official baseline", "followup": "Step 12 follow-up",
                         "lab": "Step 01 longitudinal laboratory products"}[scope]}
    if scope not in scoped or (chart == "timeline" and release.timeline is None):
        reason = release.availability["timeline" if chart == "timeline" else scope]
        return {**output, "status": "unavailable", "reason": reason}
    frame, population = scoped[scope]
    output.update(population)
    native = selection.frames[scope]
    if fields:
        check(field in fields)
    if scope == "baseline":
        if (field is not None and field not in frame and chart not in {"activity_matrix", "phenotype_matrix"}) or (
                chart == "joint" and not set(fields).issubset(frame)):
            return {**output, "status": "unavailable", "reason": "The required clinical field is absent in Step 11."}
        result = baseline_chart(chart, field, mode, frame, native)
        if field and "unit" not in result:
            result["unit"] = reg.BASE_UNITS.get(field, "source unit unverified" if reg.kind(field) == "numeric" else "patients")
    elif scope == "followup":
        result = followup_chart(chart, field, frame, native, release)
    elif chart == "crosswalk":
        if "lab" not in release.linked:
            return {**output, "status": "unavailable", "reason": "The baseline and laboratory releases require a reviewed linkage manifest."}
        result = crosswalk(frame, release, scoped["baseline"][0])
    else:
        labs = sorted(native.lab_id.unique())
        field = field or ("anti_ro_ssa" if chart == "lab_category" else "complement_c4")
        field = field if field in labs or slot.get("field") else (labs[0] if labs else field)
        output["field"] = field
        if field not in labs:
            return {**output, "status": "unavailable", "reason": "The analyte is absent in the Step 01 release."}
        result = lab_chart(chart, field, mode, frame, release, selection.active(scope))
    return {**output, **result}


def table(release, selection, view):
    check(view in ("overall", "by_pop", "followup"))
    if view == "followup":
        check(release.follow is not None, "Step 12 is unavailable.")
        metrics, _ = selection.for_scope("followup")
        gaps = release.follow[1]
        frame = (reg.followup.build_followup_summary(metrics, gaps.loc[gaps[PATIENT].isin(metrics[PATIENT])])[0]
                 if selection.active("followup") else release.follow[2])
        return {"title": "Filtered follow-up summary" if selection.active("followup") else "Official Step 12 summary",
                "columns": list(frame), "rows": [{"cells": row} for row in frame.to_dict("records")]}
    selected, scope = selection.for_scope("baseline")
    filtered = selection.active("baseline")
    if filtered:
        overall, by_pop = reg.baseline.build_table1(selected)
        # Preserve catalog rows whose level has no observations in the subset.
        official = release.overall if view == "overall" else release.by_pop
        calculated = overall if view == "overall" else by_pop
        row_keys = ["Section", "Variable"]
        frame = official[row_keys].merge(calculated, on=row_keys, how="left", validate="one_to_one")
        for column in ("N available", "N missing"):
            if column in frame:
                frame[column] = frame[column].fillna(0 if column == "N available" else len(selected)).astype(int)
    else:
        frame = release.overall if view == "overall" else release.by_pop
    # Re-create stable producer row keys from exact canonical fields and levels.
    mapping = {(block, field): (field, None) for field, block in reg.FIELDS.items()}
    mapping.update({(reg.FIELDS[field], label): (field, "Positive") for field, label in reg.BINARY.items()})
    for field in reg.CATEGORICAL.intersection(release.frame):
        for level in category(release.frame, field).dropna().unique():
            mapping[(reg.FIELDS[field], f"{field}: {level}")] = (field, level)
    rows = []
    for cells in frame.to_dict("records"):
        field, level = mapping.get((cells["Section"], cells["Variable"]), (None, None))
        stats = None
        if field:
            stats = describe(selected, field) if reg.kind(field) == "numeric" else categorical(selected, field)
            if filtered and level is not None:
                for group, subset in groups(selected, view == "by_pop"):
                    group_stats = categorical(subset, field)
                    n = group_stats["observed"]
                    event = group_stats["counts"].get(level, 0)
                    cells["Summary" if view == "overall" else group] = f"{event}/{n} ({100 * event / n:.1f}%)" if n else "NA"
                if view == "overall":
                    cells["N available"], cells["N missing"] = stats["observed"], stats["missing"]
        rows.append({"cells": cells, "field": field, "level": level, "coverage": stats})
    return {"title": "Filtered descriptive summary" if filtered else "Official Step 11 Table 1",
            "columns": list(frame), "rows": rows, **scope}


def manifest(release):
    source_fields = {}
    for field, block in reg.FIELDS.items():
        available = field in release.frame
        item = {"label": reg.label(field), "block": block, "kind": reg.kind(field), "available": available,
                "unit": reg.BASE_UNITS.get(field), "definition": reg.baseline.VARIABLE_SCHEMA.get(
                    field, (None, reg.label(field)))[1]}
        if available and reg.kind(field) != "numeric":
            item["levels"] = sorted(category(release.frame, field).dropna().unique())
        source_fields[field] = item
    analytes = {}
    if release.lab:
        _, numeric_rows, category_rows, mixed = release.lab
        with_categories = set(category_rows.lab_id)
        for lab, rows in numeric_rows.groupby("lab_id"):
            units = sorted(rows.unit.dropna().unique())
            analytes[lab] = {"label": next(iter(rows.display_label.dropna()), lab),
                             "numeric": bool(rows.n_patients_numeric.gt(0).any()) and lab not in mixed,
                             "categorical": lab in with_categories, "unit": units[0] if len(units) == 1 else None,
                             "has_incompatible_units": lab in mixed}
    kpis = {**release.metadata, "patients": len(release.frame)}
    if release.follow:
        metrics, _, _ = release.follow
        kpis.update({"episodes": int(metrics.n_clinical_episodes.sum()),
                     "dated_episodes": int(metrics.n_dated_clinical_episodes.sum()),
                     "followup_patients": len(metrics)})
    return {"fields": source_fields, "charts": reg.CHARTS, "presets": reg.PRESETS, "labs": analytes,
            "groups": reg.GROUPS,
            "histories": reg.labs.GROUP_LABELS, "followup_fields": reg.FOLLOW_FIELDS,
            "modules": release.availability, "linked_modules": sorted(release.linked),
            "source_version": release.source_version, "linkage": release.linkage, "kpis": kpis, "qc": release.qc}


def query(release, payload):
    slots = payload.get("slots", [])
    check(isinstance(slots, list) and 1 <= len(slots) <= 10, "Request 1 to 10 visible slots.")
    check(all(isinstance(s, dict) and text(s.get("id")) and
              (s.get("field") is None or text(s["field"])) and
              (s.get("mode") is None or text(s["mode"])) for s in slots))
    check(len({slot["id"] for slot in slots}) == len(slots), "Slot identifiers must be unique.")
    revision = payload.get("revision", 0)
    check(type(revision) is int and 0 <= revision <= 2**53 - 1)
    selection = Selection(release, payload)
    scoped = per_scope(release, selection)
    population = scoped["baseline"][1]
    return {"request_revision": revision, "filter_fingerprint": selection.fingerprint,
            "n_selected": population["n_selected"], "n_overall": population["n_native"], "baseline": population,
            "plots": [selected_plot(release, selection, scoped, slot) for slot in slots]}
