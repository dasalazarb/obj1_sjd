"""Apply explicitly reviewed corrections to existing Effective episode cells."""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import pyarrow as pa

SELECTORS = ("patient_id", "clinical_visit_number", "spine__interval_name")
SCORES = {"essdai__total", "esspri__total"}
AUDIT_SCHEMA = pa.schema([
    ("patient_id", pa.string()), ("clinical_episode_id", pa.string()),
    ("clinical_visit_number", pa.int64()), ("spine__interval_name", pa.string()),
    ("variable_to_fix", pa.string()), ("before_json", pa.string()),
    ("after_json", pa.string()), ("reason", pa.string()), ("status", pa.string()),
])


def corrections_path(cfg):
    return (Path(cfg["paths"].get("obj1_root", Path(__file__).resolve().parents[3])) / "src" / "semantic_harmonization"
            / "configs" / "manual_corrections.local.json")


def load_corrections(path, *, required=False):
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Create {path} from manual_corrections.example.json")
        return []
    def reject_constant(value):
        raise ValueError("Use JSON null for missing values; nonfinite numbers are not allowed")
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON object key")
            result[key] = value
        return result
    data = json.loads(path.read_text(encoding="utf-8"),
                      parse_constant=reject_constant, object_pairs_hook=unique_object)
    if not isinstance(data, dict) or set(data) != {"corrections"} or not isinstance(data["corrections"], list):
        raise ValueError("Expected a JSON object containing a corrections list")
    return data["corrections"]


def _target_allowed(name):
    # The episode spine and identifiers are immutable. Clinical values use
    # the exact public namespace; Pop itself is recomputed rather than patched.
    return ("__" in name and not name.startswith(("spine__", "pop__"))
            and not set(re.split(r"[^a-z0-9]+", name.lower())) &
            {"id", "ids", "identifier", "identifiers", "mrn", "uuid", "guid", "dob"}
            and not re.search(r"(?:anchor|baseline|episode)_(?:date|datetime)$", name))


def _typed(value, field):
    t = field.type
    if value is None:
        if not field.nullable:
            raise ValueError("Target is not nullable")
        return None
    if pa.types.is_integer(t):
        valid = type(value) is int
    elif pa.types.is_floating(t):
        valid = type(value) in (int, float) and math.isfinite(value)
    elif pa.types.is_boolean(t):
        valid = type(value) is bool
    elif pa.types.is_string(t) or pa.types.is_large_string(t):
        valid = isinstance(value, str)
    else:
        raise ValueError("Unsupported target Arrow type; use the upstream correction path")
    if not valid:
        raise ValueError("Correction value does not match target Arrow type")
    cast = pa.scalar(value, type=t).as_py()
    if isinstance(cast, float) and not math.isfinite(cast):
        raise ValueError("Correction exceeds target numeric type")
    return cast


def _json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return json.dumps(str(value))
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=str)


def apply_corrections(wide, corrections):
    """Validate the entire batch, preserve schema/order, and return private QC."""
    if not corrections:
        return wide, pa.Table.from_pylist([], schema=AUDIT_SCHEMA)
    from src._internal.block_A._01_pop_distribution.classification import classify_pop

    required = set(SELECTORS) | {"clinical_episode_id"}
    if not required <= set(wide.column_names):
        raise ValueError("Effective is missing required episode selectors")
    keys = wide.select(["patient_id", "clinical_episode_id"]).to_pylist()
    if any(any(v is None for v in k.values()) for k in keys) or len({
            tuple(k.values()) for k in keys}) != len(keys):
        raise ValueError("Effective episode keys are missing or duplicated")

    selectors = wide.select(list(SELECTORS)).to_pylist()
    lookup = defaultdict(list)
    for i, row in enumerate(selectors):
        lookup[tuple(row[k] for k in SELECTORS)].append(i)
    edits = {}
    score_rows = set()
    for n, item in enumerate(corrections, 1):
        try:
            fields = set(SELECTORS) | {"variable_to_fix", "correct_value"}
            if not isinstance(item, dict) or not fields <= set(item) or set(item) - fields - {"reason"}:
                raise ValueError("Missing or unexpected correction fields")
            patient, visit, interval = (item[k] for k in SELECTORS)
            if not isinstance(patient, str) or not patient or type(visit) is not int or (
                    interval is not None and not isinstance(interval, str)):
                raise ValueError("Use exact string patient_id, integer clinical_visit_number and string/null interval")
            name = item["variable_to_fix"]
            if not isinstance(name, str) or name not in wide.column_names or not _target_allowed(name):
                raise ValueError("Unknown or protected target column")
            reason = item.get("reason", "")
            if not isinstance(reason, str):
                raise ValueError("reason must be a string")
            matches = lookup[(patient, visit, interval)]
            if len(matches) != 1:
                raise ValueError("Correction selectors must match exactly one episode")
            i = matches[0]
            value = _typed(item["correct_value"], wide.schema.field(name))
            if name in SCORES and value is not None:
                if (type(value) not in (int, float) or not 0 <= value <=
                        (123 if name == "essdai__total" else 10) or
                        (name == "essdai__total" and value != int(value))):
                    raise ValueError("Invalid clinical score")
            if (i, name) in edits:
                raise ValueError("Duplicate correction target")
            edits[i, name] = (value, reason, "manual")
            if name in SCORES:
                score_rows.add(i)
        except (ValueError, TypeError, OverflowError, pa.ArrowException) as error:
            # No patient identifiers or values in scheduler logs.
            raise ValueError(f"Correction #{n}: {type(error).__name__}: {str(error).splitlines()[0] if type(error) is ValueError else 'Invalid typed value'}") from None

    if score_rows:
        if not (SCORES | {"pop__status"}) <= set(wide.column_names):
            raise ValueError("Cannot update Pop: canonical score/status columns missing")
        for i in sorted(score_rows):
            def final(name):
                return edits.get((i, name), (wide[name][i].as_py(), "", ""))[0]
            status = classify_pop(final("essdai__total"), final("esspri__total"))
            edits[i, "pop__status"] = (_typed(status, wide.schema.field("pop__status")),
                                      "Canonical classification from corrected totals", "derived")

    columns = {}
    audit = []
    for (i, name), (value, reason, kind) in edits.items():
        if name not in columns:
            columns[name] = wide[name].to_pylist()
        before = columns[name][i]
        columns[name][i] = value
        row = selectors[i]
        audit.append(dict(
            patient_id=str(row["patient_id"]), clinical_episode_id=str(keys[i]["clinical_episode_id"]),
            clinical_visit_number=row["clinical_visit_number"], spine__interval_name=row["spine__interval_name"],
            variable_to_fix=name, before_json=_json(before), after_json=_json(value),
            reason=reason, status=("UNCHANGED" if _json(before) == _json(value) else
                                  "RECOMPUTED" if kind == "derived" else "APPLIED")))
    result = wide
    for name, values in columns.items():
        index = wide.schema.get_field_index(name)
        field = wide.schema.field(index)
        result = result.set_column(index, field, pa.array(values, type=field.type))
    if not result.schema.equals(wide.schema, check_metadata=True) or not result.select(
            ["patient_id", "clinical_episode_id"]).equals(wide.select(["patient_id", "clinical_episode_id"])):
        raise ValueError("Correction changed the episode contract")
    return result, pa.Table.from_pylist(audit, schema=AUDIT_SCHEMA)
