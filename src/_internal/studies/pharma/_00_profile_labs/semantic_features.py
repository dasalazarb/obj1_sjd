"""Semantic feature profiling and provenance."""

from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from src.studies.graph._feature_catalog import semantic_baseline_smoke
from .inputs import lab_stem
from .quality import _coverage, _support


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def profile_semantic_features(master, manifest, registry):
    """Audit typed candidate coverage and compatibility through the manifest contract."""
    import pyarrow as pa
    from src._internal.semantic_harmonization.settings import serialize

    entries = pd.read_parquet(manifest).to_dict("records")
    names = [entry["name"] for entry in entries]
    if len(set(names)) != len(names) or any(
        name not in master or entry["source"] not in master or not name.startswith("harm__" + entry["source"])
        for entry, name in zip(entries, names, strict=True)
    ):
        raise ValueError("Semantic feature manifest disagrees with the candidate")
    baseline_mask = master.is_clinical_baseline.fillna(False).astype(bool)
    baseline = master.loc[baseline_mask]
    graph = semantic_baseline_smoke(baseline, [
        entry for entry in entries if lab_stem(entry["source"])
    ])
    rows = []
    for entry in entries:
        name, field = entry["name"], entry["kind"]
        assay = registry["assays"].get(lab_stem(entry["source"]), {})
        raw = master[name]
        observed = raw.notna()
        representation = ("numeric" if field == "exact_value" else "categorical" if field == "qualitative_result" else
                          "censored" if field in {"limit_value", "range_low", "range_high"} else
                          "ordinal" if field in {"ordinal_grade", "ordinal_score"} else
                          "multilabel" if field == "pattern_terms" else "entity_indicator" if
                          pd.api.types.is_bool_dtype(raw) else "other")
        support = _coverage(master, observed, baseline_mask)
        distinct = int(raw[observed].map(lambda value: serialize(value.tolist() if isinstance(value, np.ndarray) else value)).nunique())
        approved = (assay.get("approval_status") == "approved" and all(assay.get(key) for key in
                    ("decision_id", "reviewer", "evidence")))
        reason = ("no_variability" if distinct < 2 else
                  "consumer_encoding_unavailable" if representation not in {"numeric", "categorical"} else
                  "insufficient_representation_support" if not _support(support, registry["thresholds"], representation) else
                  "assay_approval_unavailable" if not approved or not assay.get(
                      "numeric_approved" if representation == "numeric" else "binary_approved") else
                  "requires_verified_time_and_consumer_selection")
        rows.append(dict(feature_name=name, study="Pharma", encoding=representation,
                         baseline_episodes=int((observed & baseline_mask).sum()), encoded_baseline_episodes=None,
                         encoded_distinct=distinct, baseline_fraction=(float((observed & baseline_mask).sum()) /
                             len(baseline) if len(baseline) else None), smoke_eligible=False, reason=reason))
    schema = pa.schema([
        ("feature_name", pa.string()), ("study", pa.string()), ("encoding", pa.string()),
        ("baseline_episodes", pa.int64()), ("encoded_baseline_episodes", pa.int64()), ("encoded_distinct", pa.int64()),
        ("baseline_fraction", pa.float64()), ("smoke_eligible", pa.bool_()), ("reason", pa.string()),
    ])
    return pa.Table.from_pylist([*rows, *graph], schema=schema)
