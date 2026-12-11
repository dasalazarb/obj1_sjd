"""Use the authorized study subject number solely in the share export."""
from __future__ import annotations

from collections import defaultdict
from numbers import Real
import math
from pathlib import Path
import re

import pandas as pd

import common
from src._internal.block_A._10_build_integrated_longitudinal_dataset.step10_share import build_share_dataset
from .inventory import check_keys

SUBJECT = "ids__subject_number"
KEYS = ["patient_id", "clinical_episode_id"]
MISSING = {"", "nan", "none", "null", "na", "n/a", "<na>", "nat",
           "unknown", "not available", "not reported", "missing", "not applicable"}
SINGLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
SPACED_ID = re.compile(r"[A-Za-z]+[ \t]+\d[A-Za-z0-9_.-]*")
COMPOUND_SEPARATOR = re.compile(r"\s*(?:\|+|;|,|[\r\n]+|\s+/\s+)\s*")
SLASH_IDS = re.compile(r"[A-Za-z0-9_.-]*\d[A-Za-z0-9_.-]*(?:/[A-Za-z0-9_.-]*\d[A-Za-z0-9_.-]*)+")


def subject_numbers(value):
    """Return (candidate IDs, status); never export unrecognized raw text.

    The longest-ID policy applies to individual codes, not the length of a
    concatenated source cell. Unsupported cells remain auditable as counts.
    """
    if pd.isna(value):
        return (), "missing"
    if isinstance(value, bool):
        return (), "unsupported"
    if isinstance(value, Real):
        if not math.isfinite(value):
            return (), "unsupported"
        if value == int(value):
            value = str(int(value))
    value = str(value).strip()
    if value.casefold() in MISSING:
        return (), "missing"
    parts = COMPOUND_SEPARATOR.split(value)
    # Compact slash syntax is only interpreted as aliases if both sides
    # contain digits. Preserve prefix spacing in a single recognizable ID.
    if len(parts) == 1 and SLASH_IDS.fullmatch(value):
        parts = value.split("/")
    candidates = []
    compound = len(parts) > 1
    for part in parts:
        part = part.strip()
        if part.casefold() in MISSING:
            continue
        if not (SINGLE_ID.fullmatch(part) or SPACED_ID.fullmatch(part)):
            return (), "unsupported"
        if compound and not any(c.isdigit() for c in part):
            return (), "unsupported"
        candidates.append(part)
    if not candidates:
        return (), "missing"
    return tuple(dict.fromkeys(candidates)), "compound" if compound else "single"


def make_subject_map(analytic, spine, *, withhold_missing=False):
    """Select longest nonempty subject ID per patient; fail closed on collisions."""
    check_keys(analytic, "Effective")
    check_keys(spine, "Clinical visit spine")
    if SUBJECT not in spine:
        raise ValueError("Clinical visit spine lacks ids__subject_number")
    # Exact original patient/episode identity; no fuzzy joins.
    if not set(map(tuple, analytic[KEYS].itertuples(index=False, name=None))) <= set(
            map(tuple, spine[KEYS].itertuples(index=False, name=None))):
        raise ValueError("Effective episode keys are absent from the clinical visit spine")
    patients = set(analytic["patient_id"].astype("string"))
    candidates, owners = defaultdict(set), defaultdict(set)
    unsupported_patients, compound_patients = set(), set()
    n_unsupported_cells, n_compound_cells = 0, 0
    for patient, value in spine[["patient_id", SUBJECT]].itertuples(index=False, name=None):
        patient = str(patient)
        values, status = subject_numbers(value)
        if patient in patients:
            if status == "unsupported":
                unsupported_patients.add(patient)
                n_unsupported_cells += 1
            elif status == "compound":
                compound_patients.add(patient)
                n_compound_cells += 1
        for value in values:
            owners[value.casefold()].add(patient)
            if patient in patients:
                candidates[patient].add(value)
    mapping, reserved = {}, set(owners)
    n_alias, n_ties, n_provisional = 0, 0, 0
    for patient in sorted(patients):
        values = candidates[patient]
        if not values:
            continue
        # Deterministic tie-break for equal length: lexical, case-insensitive,
        # then exact spelling. Preserve the selected source value verbatim.
        ordered = sorted(values, key=lambda x: (-len(x), x.casefold(), x))
        chosen = ordered[0]
        n_alias += len(values) > 1
        n_ties += sum(len(v) == len(chosen) for v in values) > 1
        if owners[chosen.casefold()] != {patient}:
            raise ValueError("Selected subject number is shared by distinct patients; review Step 00")
        mapping[patient] = chosen
    next_id = 1
    without_id = patients - set(mapping)
    for patient in sorted(without_id) if not withhold_missing else ():
        while f"provisional{next_id}" in reserved:
            next_id += 1
        chosen = f"PROVISIONAL{next_id}"
        mapping[patient] = chosen
        reserved.add(chosen.casefold())
        n_provisional += 1
        next_id += 1
    if len({v.casefold() for v in mapping.values()}) != len(mapping):
        raise ValueError("Share identifier collision")
    return mapping, {
        "n_patients_with_subject_number": len(patients) - len(without_id),
        **({"n_patients_withheld": len(without_id)} if withhold_missing else {}),
        "n_patients_with_multiple_subject_numbers": n_alias,
        "n_patients_with_equal_length_ties": n_ties,
        "n_patients_with_provisional_id": n_provisional,
        "n_subject_cells_with_compound_ids": n_compound_cells,
        "n_patients_with_compound_subject_cells": len(compound_patients),
        "n_unsupported_subject_cells": n_unsupported_cells,
        "n_patients_with_unsupported_subject_cells": len(unsupported_patients),
        "n_provisional_patients_with_unsupported_subject_cells": len(unsupported_patients & {p for p in patients if not candidates[p]}),
        "unsupported_subject_policy": "withhold unrecognized cell; use other valid IDs or a provisional code; review source locally",
        "subject_number_source": "Step 00 clinical visit spine",
        "subject_number_column": SUBJECT,
        "provisional_stability": "deterministic for an unchanged cohort and source; may change if cohort or source changes",
    }


def build_semantic_share(analytic, cfg):
    paths = cfg["paths"]
    root = Path(paths.get("obj1_root", common.PROJECT_ROOT))
    path = Path(paths.get("share_spine") or root / common.CLINICAL_VISIT_SPINE_PARQUET.relative_to(common.PROJECT_ROOT))
    spine = pd.read_parquet(path, columns=[*KEYS, SUBJECT])
    mapping, audit = make_subject_map(analytic, spine)
    share, qc = build_share_dataset(analytic, patient_id_map=mapping)
    qc.update(audit)
    return share, qc
