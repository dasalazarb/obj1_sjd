"""Use the authorized study subject number solely in the share export."""
from __future__ import annotations

from collections import defaultdict
from numbers import Real
from pathlib import Path
import re

import pandas as pd

import common
from src.block_A._internal.step10_share import build_share_dataset
from .inventory import check_keys

SUBJECT = "ids__subject_number"
KEYS = ["patient_id", "clinical_episode_id"]
MISSING = {"", "nan", "none", "null", "na", "n/a", "<na>", "nat"}


def subject_number(value):
    """Preserve source spelling and leading zeroes in textual identifiers."""
    if pd.isna(value):
        return None
    if isinstance(value, Real) and not isinstance(value, bool) and value == int(value):
        value = str(int(value))
    value = str(value).strip()
    if value.casefold() in MISSING:
        return None
    # Do not export narrative text, spreadsheet formulas or compound IDs.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("Subject number contains unsupported characters; review Step 00")
    return value


def make_subject_map(analytic, spine):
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
    for patient, value in spine[["patient_id", SUBJECT]].itertuples(index=False, name=None):
        patient = str(patient)
        value = subject_number(value)
        if value is None:
            continue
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
    for patient in sorted(patients - set(mapping)):
        while f"provisional{next_id}" in reserved:
            next_id += 1
        chosen = f"PROVISIONAL{next_id}"
        mapping[patient] = chosen
        reserved.add(chosen.casefold())
        n_provisional += 1
        next_id += 1
    if len({v.casefold() for v in mapping.values()}) != len(patients):
        raise ValueError("Share identifier collision")
    return mapping, {
        "n_patients_with_subject_number": len(patients) - n_provisional,
        "n_patients_with_multiple_subject_numbers": n_alias,
        "n_patients_with_equal_length_ties": n_ties,
        "n_patients_with_provisional_id": n_provisional,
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
