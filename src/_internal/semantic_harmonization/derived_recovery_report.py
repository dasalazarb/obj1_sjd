"""Endpoint audit of derived features; never impute or change the clinical table."""
from __future__ import annotations

from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .application import HISTORY_COLUMNS
from .effective_values import encode_value
from .parsers import format_hla_result
from .settings import KEYS, serialize

BASELINE = frozenset("sero__baseline_" + n for n in (
    "anti_ro_ssa", "anti_la_ssb", "ana", "rf", "cryoglobulinemia", "low_c4", "leukopenia"))
DERIVED = BASELINE | frozenset("sero__" + n for n in HISTORY_COLUMNS)
TRANSITIONS = ("recovered_from_null", "recovered_from_empty", "invalidated_to_null",
               "invalidated_to_empty", "value_changed", "missing_state_changed",
               "unchanged_present", "unchanged_missing")


def missing(value):
    return value in ("null", '""')


def transition(raw, final):
    if raw == final:
        return "unchanged_missing" if missing(raw) else "unchanged_present"
    if missing(raw) and missing(final):
        return "missing_state_changed"
    if missing(raw):
        return "recovered_from_null" if raw == "null" else "recovered_from_empty"
    if missing(final):
        return "invalidated_to_null" if final == "null" else "invalidated_to_empty"
    return "value_changed"


def temporal_scope(name):
    if name.endswith("__patient_consensus_value"):
        return "retrospective_all_history"
    if name.endswith("__asof_value") or name.endswith("__ever_positive_through_episode"):
        return "through_episode_measurement_date"
    return "baseline_patient_level"


def hla_source_index(cfg):
    """Read current BTRIS evidence with the same eligible episode join as Step 01.

    This is a deterministic compatibility check, not a replay of LLM inference.
    Source identities are used internally only; no dates or identifiers are exported.
    """
    import common

    path = common.EDA_SJD_ROOT / "data_analytic" / "BTRIS" / "20_btris_lab_records_long.parquet"
    root = Path(cfg["paths"].get("obj1_root", common.PROJECT_ROOT))
    spine_path = root / common.EPISODE_SPINE_PARQUET.relative_to(common.PROJECT_ROOT)
    if not path.is_file() or not spine_path.is_file():
        return None
    serology = import_module("src.block_A.01_serological_profile")
    fields = {"patient_id", "matched_clinical_episode_id", "lab_date", "result_text", "result_raw",
              "result_valid_for_analysis", "episode_match_ambiguous", "canonical_analyte",
              "order_name_original", "cluster_name_original", "lab_family"}
    names = set(pq.read_schema(path).names)
    required = fields - {"order_name_original", "cluster_name_original"}
    if not required <= names:
        return None
    labs = pd.read_parquet(path, columns=sorted(names & fields))
    labs = serology._add_lab_id(labs)
    labs = labs.loc[serology.eligible_matched_labs(labs) &
                    labs.lab_id.isin(["hla_a", "hla_b", "hla_c", "hla_dpb1", "hla_dqb1", "hla_drb1", "hla_drb"]) &
                    labs.lab_family.eq("fixed_genetic")].copy()
    spine = pd.read_parquet(spine_path, columns=KEYS)
    labs["clinical_episode_id"] = labs["matched_clinical_episode_id"]
    for frame in (labs, spine):
        frame["_patient_id_match"] = serology._normalize_patient_id(frame["patient_id"])
    labs = labs.drop(columns="patient_id").merge(
        spine, on=serology.MATCH_KEY, how="left", validate="many_to_one")
    if labs["patient_id"].isna().any():
        return None
    index = defaultdict(list)
    for row in labs.to_dict("records"):
        raw = row["result_text"]
        if not isinstance(raw, str) or not raw.strip():
            raw = row["result_raw"]
        if isinstance(raw, str) and raw.strip():
            index[(row["patient_id"], row["lab_id"])].append(
                (pd.to_datetime(row["lab_date"], errors="coerce"), raw.strip()))
    return index


def hla_evidence(index, patient, anchor, variable, raw, final):
    """Check whether literal BTRIS HLA values explain an endpoint transition."""
    if index is None:
        return "source_unavailable", [], [], 0
    concept = variable.split("__")[1]
    observations = index.get((patient, concept), ())
    if variable.endswith("__asof_value"):
        anchor = pd.to_datetime(anchor, errors="coerce")
        observations = [(date, value) for date, value in observations
                        if pd.notna(anchor) and pd.notna(date) and date <= anchor]
    values = sorted({v.casefold() for _, v in observations})
    formatted = [format_hla_result(v) for _, v in observations]
    canonical = sorted({v.casefold() for v in formatted if v})
    if not observations:
        status = "no_eligible_literal_evidence"
    elif any(v is None for v in formatted):
        status = "requires_narrative_or_other_resolution"
    elif len(canonical) > 1:
        status = "deterministic_conflict_remains"
    elif len(canonical) == 1 and final not in ("null", '""'):
        import json
        value = json.loads(final)
        if isinstance(value, str) and value.casefold() == canonical[0]:
            status = ("format_conflict_reproduced" if raw == "null" and len(values) > 1
                      else "deterministic_result_compatible")
        else:
            status = "endpoint_not_reproduced"
    else:
        status = "endpoint_not_reproduced"
    return status, values, canonical, len(observations)


def build_derived_tables(original, wide, cfg):
    """Counts at cell and distinct-patient grain; evidence is aggregate only."""
    patients = original["patient_id"].to_pylist()
    anchors = (original["clinical_anchor_date"].to_pylist()
               if "clinical_anchor_date" in original.column_names else [None] * len(patients))
    index = hla_source_index(cfg)
    summary, pair_rows, evidence_rows = [], [], []
    global_patients = set()
    for name in sorted(DERIVED & set(original.column_names) & set(wide.column_names)):
        scope = temporal_scope(name)
        counts, affected, pairs, evidence = Counter(), defaultdict(set), defaultdict(list), defaultdict(list)
        raw_col, final_col = original[name], wide[name]
        for i, (a,b) in enumerate(zip(raw_col, final_col, strict=True)):
            raw, final = encode_value(a, raw_col.type), encode_value(b, final_col.type)
            kind = transition(raw, final)
            counts[kind] += 1
            affected[kind].add(patients[i])
            pairs[(raw, final, kind)].append(patients[i])
            if kind.startswith("recovered_"):
                global_patients.add(patients[i])
            if name.startswith("sero__hla_") and kind not in ("unchanged_present",):
                status, source, canonical, n = hla_evidence(index, patients[i], anchors[i], name, raw, final)
                if kind == "unchanged_missing" and status != "deterministic_conflict_remains":
                    continue
                evidence[(raw, final, kind, status, serialize(source), serialize(canonical), n)].append(patients[i])
        recovered = affected["recovered_from_null"] | affected["recovered_from_empty"]
        invalidated = affected["invalidated_to_null"] | affected["invalidated_to_empty"]
        summary.append(dict(variable=name, temporal_scope=scope, episodes=len(patients),
                            **{k: counts[k] for k in TRANSITIONS},
                            recovered_patients=len(recovered), invalidated_patients=len(invalidated)))
        for (raw, final, kind), ids in sorted(pairs.items()):
            pair_rows.append(dict(variable=name, temporal_scope=scope, raw_json=raw, effective_json=final,
                                  transition=kind, occurrences=len(ids), patients=len(set(ids))))
        for (raw, final, kind, status, source, canonical, n), ids in sorted(evidence.items()):
            evidence_rows.append(dict(variable=name, temporal_scope=scope, raw_json=raw, effective_json=final,
                                      transition=kind, evidence_status=status, source_literals=source,
                                      formatted_literals=canonical, source_observations_per_scope=n,
                                      occurrences=len(ids), patients=len(set(ids))))
    text_fields = lambda fields: [(f,pa.string()) for f in fields]
    int_fields = lambda fields: [(f,pa.int64()) for f in fields]
    schemas = (
        pa.schema(text_fields(("variable","temporal_scope")) + int_fields(("episodes",*TRANSITIONS,"recovered_patients","invalidated_patients"))),
        pa.schema(text_fields(("variable","temporal_scope","raw_json","effective_json","transition")) + int_fields(("occurrences","patients"))),
        pa.schema(text_fields(("variable","temporal_scope","raw_json","effective_json","transition","evidence_status","source_literals","formatted_literals")) +
                  int_fields(("source_observations_per_scope","occurrences","patients"))),
        pa.schema([("recovered_patients_any_derived",pa.int64()),("source_status",pa.string())]),
    )
    return {name:pa.Table.from_pylist(rows,schema=schema) for name,rows,schema in zip(
        ("effective_derived_recovery_summary","effective_derived_recovery_pairs","effective_hla_recovery_evidence","effective_derived_recovery_overview"),
        (summary,pair_rows,evidence_rows,[dict(recovered_patients_any_derived=len(global_patients),
          source_status="unavailable" if index is None else "current_BTRIS_deterministic_check")]), schemas,strict=True)}
