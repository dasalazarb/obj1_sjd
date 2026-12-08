"""Resolve laboratory result pointers using only the selected source observation.

Never search by patient alone, substitute a different analyte, or copy a
different measurement in the same episode. Raw evidence stays upstream.
"""
from __future__ import annotations

from collections import defaultdict
import re

import pandas as pd

from .inventory import CONTEXT_FIELDS, SOURCE_CONTEXT, clean
from .settings import serialize

POINTER = re.compile(
    r"(?:see|refer\s+to)\s+(?:(?:the|attached|following)\s+)?"
    r"(?:notes?|comments?|below|report|(?:separate|other)\s+report|"
    r"interpretation|(?:laboratory|lab)\s+report)"
    r"(?:\s+(?:for\s+(?:results?|details|interpretation)|in\s+(?:the\s+)?(?:chart|report)))?"
    r"[\s.:;\-–—]*", re.I)
TRANSFER = re.compile(
    r"(?:(?:the\s+)?results?\s+(?:(?:was|were|has been|have been|is|are)\s+)?"
    r"(?:transferred|moved|reported|entered|posted|filed|available|located)\s+"
    r"(?:to|in|under|elsewhere(?:\s+in)?)\s*"
    r"(?:(?:the|a|an)\s+)?(?:another\s+(?:location|report|system)|"
    r"(?:separate|other|original|outside|external)\s+(?:report|system|laboratory)|"
    r"(?:patient\s+)?chart|(?:laboratory|lab)\s+report|(?:electronic\s+)?(?:medical|health)\s+record|"
    r"(?:another\s+)?(?:location|section|report|system)|btris|cris|ctdb|elsewhere)"
    r"|results?\s+(?:reported|available|recorded)\s+elsewhere)[\s.:;\-–—]*", re.I)


def is_reference(value):
    """True only for complete pointers/transport statements, not mixed results."""
    if not isinstance(value, str):
        return False
    return bool(POINTER.fullmatch(value.strip()) or TRANSFER.fullmatch(value.strip()))


def usable_note(value):
    return isinstance(value, str) and bool(value.strip()) and not is_reference(value)


def has_note(context):
    return any(usable_note(context.get(name)) for name in ("observation_comment", "observation_note"))


def date_key(value):
    if value is None or pd.isna(value):
        return None
    value = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(value) else value


def literal(value):
    return value.strip() if isinstance(value, str) else None


class SelectedNotes:
    """Exact match on normalized patient, episode, lab, selected timestamp and literal."""
    def __init__(self, source, serology):
        self.rows = defaultdict(dict)
        self.available = source is not None
        self.normalize = serology._normalize_patient_id
        if source is None:
            return
        required = {"patient_id", "matched_clinical_episode_id", "lab_date",
                    "result_raw", "result_text", "result_valid_for_analysis",
                    "episode_match_ambiguous", "canonical_analyte"}
        if not required <= set(source):
            raise ValueError("BTRIS note recovery source lacks required observation fields")
        if not {"observation_comment", "observation_note"} & set(source):
            self.available = False
            return
        rows = serology._add_lab_id(source.loc[serology.eligible_matched_labs(source)])
        patients = self.normalize(rows["patient_id"])
        for pid, row in zip(patients, rows.to_dict("records"), strict=True):
            episode, lab, when = clean(row["matched_clinical_episode_id"]), clean(row["lab_id"]), date_key(row["lab_date"])
            if pd.isna(pid) or episode is None or lab is None or when is None:
                continue
            values = {literal(row.get(field)) for field in ("result_raw", "result_text")}
            values = {v for v in values if is_reference(v)}
            if not values:
                continue
            metadata = dict.fromkeys(CONTEXT_FIELDS)
            metadata.update({key: clean(row.get(field)) if isinstance(field, str)
                             else [clean(row.get(item)) for item in field]
                             for key, field in SOURCE_CONTEXT.items()})
            metadata["source_system"] = "BTRIS"
            signature = serialize(metadata)
            for value in values:
                self.rows[(str(pid), str(episode), str(lab), when, value)][signature] = metadata

    def recover(self, patient, episode, lab, when, value):
        if not self.available:
            return {}, "source_notes_unavailable"
        pid = self.normalize(pd.Series([patient])).iloc[0]
        when = date_key(when)
        if pd.isna(pid) or when is None:
            return {}, "selected_identity_unavailable"
        matches = self.rows.get((str(pid), str(episode), lab, when, literal(value)), {})
        if len(matches) > 1:
            return {}, "ambiguous_source_match"
        if not matches:
            return {}, "no_exact_source_match"
        metadata = next(iter(matches.values()))
        if not has_note(metadata):
            return {}, "matched_without_note"
        return metadata, "exact_source_note"


def load_selected_notes(path):
    from importlib import import_module
    import pyarrow.parquet as pq

    serology = import_module("src.block_A.01_serological_profile")
    if not path.is_file():
        return SelectedNotes(None, serology)
    names = set(pq.read_schema(path).names)
    fields = {"patient_id", "matched_clinical_episode_id", "lab_date", "result_raw", "result_text",
              "result_valid_for_analysis", "episode_match_ambiguous", "canonical_analyte",
              "order_name_original", "cluster_name_original"}
    for field in SOURCE_CONTEXT.values():
        fields.update([field] if isinstance(field, str) else field)
    return SelectedNotes(pd.read_parquet(path, columns=sorted(names & fields)), serology)
