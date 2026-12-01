"""Typed predicates evaluated against source-specific patient sets."""
from hashlib import sha256
import json
import math

import pandas as pd

from . import registry as reg
from .artifacts import PATIENT, EPISODE


class BadQuery(ValueError):
    pass


def check(condition, message="Unsupported filter or chart configuration."):
    if not condition:
        raise BadQuery(message)


def numeric(frame, field):
    values = pd.to_numeric(frame[field], errors="coerce").astype(float)
    values = values.where(values.abs().lt(float("inf")))
    if field in reg.FIELDS:
        values = values.where(reg.baseline.validity_mask(frame, field))
    return values


def category(frame, field):
    values = frame[field].astype("string")
    if field not in reg.BINARY:
        return values
    tokens = values.str.strip().str.casefold()
    positive = tokens.isin(reg.baseline.POSITIVE_BINARY_VALUES)
    negative = tokens.isin({"0", "false", "no", "n", "negative", "absent", "inactive", "normal", "unavailable"})
    return values.where(values.isna(), "Other observed").mask(positive, "Positive").mask(negative, "Negative")


def interval(values, bounds):
    low, high, inclusive = bounds
    return values.ge(low) & (values.le(high) if inclusive else values.lt(high))


def validate_interval(bounds):
    check(isinstance(bounds, list) and len(bounds) == 3)
    lo, hi, inclusive = bounds
    check(number(lo) and number(hi) and lo <= hi and type(inclusive) is bool)
    return bounds


def number(value):
    return type(value) in (int, float) and abs(value) <= 1e12 and math.isfinite(value)


def text(value):
    return isinstance(value, str) and 0 < len(value) <= 180


def filter_lab_rows(rows, predicate):
    mask = (rows.lab_id.eq(predicate["field"]) & rows.class_group.eq(predicate["group"])
            & rows.clinical_visit_number.eq(predicate["visit"]))
    if predicate["op"] == "lab_category":
        mask &= (rows.value_status.eq("documented_nonnumeric")
                 & rows.raw_selected_value.astype("string").str.strip().eq(predicate["value"]))
    if predicate["op"] == "lab_range":
        mask &= rows.value_status.eq("valid_numeric") & interval(numeric(rows, "plot_value"), predicate["bounds"])
    return rows.loc[mask]


class Selection:
    def __init__(self, release, payload):
        predicates = payload.get("filters", [])
        self.join = payload.get("lab_join", "same_episode")
        check(self.join in ("same_episode", "any_episode"))
        check(isinstance(predicates, list) and len(predicates) <= 16, "Use at most 16 filters.")
        self.release = release
        self.frames = {"baseline": release.frame}
        if release.follow:
            self.frames["followup"] = release.follow[0]
        if release.lab:
            self.frames["lab"] = release.lab[0]
        self.predicates = {}
        self.ids = {}
        self.sources = set()
        labs = []
        for predicate in predicates:
            check(isinstance(predicate, dict))
            scope = predicate.get("scope")
            field = predicate.get("field")
            op = predicate.get("op")
            check(text(scope) and scope in self.frames and text(field) and text(op))
            key = (scope, field)
            if op.startswith("lab_"):
                key += (predicate.get("group"), predicate.get("visit"))
                check(text(key[-2]) and type(key[-1]) is int)
            check(key not in self.predicates, "Replace an existing filter on the same field or visit.")
            frame = self.frames[scope]
            if scope == "lab":
                matching = self.lab_clause(predicate)
                labs.append(matching)
            else:
                matching = self.clause(frame, predicate)
                self.record(scope, set(frame.loc[matching, PATIENT]))
            known = {"scope", "field", "op", "group", "visit", "value", "bounds", "values", "boxes"}
            check(set(predicate).issubset(known))
            self.predicates[key] = predicate
            self.sources.add(scope)
        if labs:
            if self.join == "same_episode":
                episode_sets = [set(zip(frame[PATIENT], frame[EPISODE])) for frame in labs]
                self.record("lab", {patient for patient, _ in set.intersection(*episode_sets)})
            else:
                self.record("lab", set.intersection(*(set(frame[PATIENT]) for frame in labs)))
        scopes = self.sources - {"baseline"}
        check(len(self.sources) <= 1 or scopes.issubset(release.linked),
              "The selected sources have no reviewed common lineage.")
        normalized = sorted(json.dumps(p, sort_keys=True) for p in self.predicates.values())
        self.fingerprint = sha256(json.dumps([normalized, self.join]).encode()).hexdigest()[:16]

    def record(self, scope, ids):
        self.ids[scope] = self.ids.get(scope, ids).intersection(ids)

    def clause(self, frame, predicate):
        scope, field, op = (predicate[k] for k in ("scope", "field", "op"))
        if scope == "baseline":
            if field == "essdai_esspri":
                check(op == "rectangles" and {"essdai_total", "esspri_total"}.issubset(frame))
                boxes = predicate.get("boxes")
                check(isinstance(boxes, list) and 0 < len(boxes) <= 36)
                result = pd.Series(False, index=frame.index)
                for box in boxes:
                    check(isinstance(box, list) and len(box) == 2)
                    result |= interval(numeric(frame, "essdai_total"), validate_interval(box[0])) & interval(
                        numeric(frame, "esspri_total"), validate_interval(box[1]))
                return result
            check(field in reg.FIELDS and field in frame)
            if op in ("evaluable", "unevaluable"):
                mask = reg.baseline.validity_mask(frame, field)
                return mask if op == "evaluable" else ~mask
            if reg.kind(field) != "numeric":
                values = predicate.get("values")
                column = category(frame, field)
                check(op == "in" and isinstance(values, list) and 0 < len(values) <= 30
                      and all(text(value) and value in set(column.dropna()) for value in values))
                return column.isin(values)
        else:
            if field == "timeline":
                visit = predicate.get("visit")
                timeline = self.release.timeline
                check(op == "visit_window" and timeline is not None and type(visit) is int
                      and visit in set(timeline.clinical_visit_number.dropna()))
                mask = timeline.clinical_visit_number.eq(visit) & interval(
                    timeline.elapsed_days, validate_interval(predicate.get("bounds")))
                return frame[PATIENT].isin(timeline.loc[mask, PATIENT])
            if field in reg.GAP_FIELDS:
                check(op == "true")
                return frame[field].eq(True)
            check(field in reg.FOLLOW_FIELDS)
        values = numeric(frame, field)
        if op == "gte":
            threshold = predicate.get("value")
            check(scope == "followup" and number(threshold) and field in {"followup_days", "n_clinical_episodes"})
            return values.ge(threshold)
        check(op == "range")
        return interval(values, validate_interval(predicate.get("bounds")))

    def lab_clause(self, predicate):
        rows, _, categories, heterogeneous = self.release.lab
        field, op = predicate["field"], predicate["op"]
        group, visit = predicate.get("group"), predicate.get("visit")
        check(op in {"lab_category", "lab_range", "lab_visit"} and field in set(rows.lab_id)
              and group in reg.labs.GROUPS and type(visit) is int and visit >= 1)
        check((rows.lab_id.eq(field) & rows.class_group.eq(group)
               & rows.clinical_visit_number.eq(visit)).any())
        if op == "lab_category":
            value = predicate.get("value")
            check(text(value) and value in set(categories.loc[categories.lab_id.eq(field), "category_full"]))
        if op == "lab_range":
            check(field not in heterogeneous, "Numeric filtering requires a comparable unit.")
            validate_interval(predicate.get("bounds"))
        return filter_lab_rows(rows, predicate)

    def for_scope(self, scope):
        native = self.frames[scope]
        relevant = set()
        for source in self.sources:
            modules = {source, scope} - {"baseline"}
            if source == scope or modules.issubset(self.release.linked):
                relevant.add(source)
        active = bool(relevant)
        selected = native
        matched = native
        foreign = relevant - {scope}
        for source in sorted(foreign):
            matched = matched.loc[matched[PATIENT].isin(self.frames[source][PATIENT])]
        if foreign and scope != "baseline":
            matched = matched.loc[matched[PATIENT].isin(self.frames["baseline"][PATIENT])]
        if active:
            wanted = set.intersection(*(self.ids[source] for source in relevant))
            selected = matched.loc[matched[PATIENT].isin(wanted)]
        return selected, {
            "scope": "matched_baseline_subset" if foreign else f"{scope}_native",
            "n_native": int(native[PATIENT].nunique()), "n_matched": int(matched[PATIENT].nunique()),
            "n_unmatched": int(native[PATIENT].nunique() - matched[PATIENT].nunique()),
            "n_selected": int(selected[PATIENT].nunique()),
            "historical": "followup" in foreign or "lab" in foreign or (active and scope != "baseline"),
            "independent": bool(self.sources - relevant),
        }

    def active(self, scope):
        return any(source == scope or ({source, scope} - {"baseline"}).issubset(self.release.linked)
                   for source in self.sources)
