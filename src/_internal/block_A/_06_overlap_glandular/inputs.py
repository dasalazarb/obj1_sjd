"""Input reading and validation."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from src.derivations.overlap_flags import (
    derive_extraglandular_flags,
    derive_glandular_flags,
    derive_overlap_flags,
    EXTRAGLANDULAR_DOMAINS,
)


SPINE_COLUMNS = [
    "patient_id",
    "clinical_episode_id",
    "clinical_anchor_date",
    "clinical_visit",
    "clinical_visit_number",
    "clinical_baseline_episode_id",
    "clinical_baseline_date",
    "is_clinical_baseline",
    "time_since_clinical_baseline_days",
    "time_since_clinical_baseline_years",
]


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_parquet(path)


def normalize_spine(source: pd.DataFrame) -> pd.DataFrame:
    """Select clinical episodes without changing the upstream episode spine."""
    work = source.copy()
    if "patient_id" not in work and "ids__patient_record_number" in work:
        work["patient_id"] = work["ids__patient_record_number"]
    missing = [c for c in SPINE_COLUMNS if c not in work]
    if missing:
        raise ValueError(
            "Authoritative clinical visit spine columns missing: " + ", ".join(missing)
        )
    work["clinical_anchor_date"] = pd.to_datetime(
        work["clinical_anchor_date"], errors="coerce"
    )
    work["clinical_baseline_date"] = pd.to_datetime(
        work["clinical_baseline_date"], errors="coerce"
    )
    clinical = work["clinical_visit"].eq(True).fillna(False)  # noqa: E712
    return work.loc[clinical].copy()


def validate_spine(episodes: pd.DataFrame) -> None:
    keys = ["patient_id", "clinical_episode_id"]
    assert not episodes.duplicated(keys).any(), (
        "Duplicate patient/clinical episode rows"
    )
    baseline = episodes[episodes["is_clinical_baseline"].eq(True)]  # noqa: E712
    assert baseline.groupby("patient_id").size().le(1).all(), (
        "Multiple clinical baselines for a patient"
    )
    assert baseline["clinical_visit"].eq(True).all(), (
        "A baseline row is not a clinical visit"
    )  # noqa: E712
    assert (
        baseline["clinical_episode_id"]
        .eq(baseline["clinical_baseline_episode_id"])
        .all()
    ), "Baseline episode mismatch"
    assert (
        baseline["clinical_anchor_date"].eq(baseline["clinical_baseline_date"]).all()
    ), "Baseline date mismatch"
    # Visit numbers index all clinical episodes, including episodes preceding
    # the official eligible baseline. Never redefine the upstream baseline.
    numbers = episodes["clinical_visit_number"]
    assert numbers.notna().all() and numbers.ge(1).all() and numbers.mod(1).eq(0).all(), (
        "Clinical visit number must be a positive integer"
    )
    for column in ("time_since_clinical_baseline_days", "time_since_clinical_baseline_years"):
        assert baseline[column].eq(0).fillna(False).all(), (
            f"Official clinical baseline must have zero elapsed time: {column}"
        )
    for _, group in episodes.groupby("patient_id", sort=False):
        ordered = group.sort_values(
            ["clinical_visit_number", "clinical_anchor_date"], kind="stable"
        )
        assert ordered["clinical_visit_number"].is_monotonic_increasing, (
            "Clinical visit number is not monotonic"
        )
        assert not ordered["clinical_visit_number"].duplicated().any(), (
            "Clinical visit number does not increase strictly"
        )
        assert ordered["clinical_anchor_date"].is_monotonic_increasing, (
            "Clinical anchor date is not monotonic"
        )


def derive_episode_level(source: pd.DataFrame) -> pd.DataFrame:
    episodes = normalize_spine(source)
    validate_spine(episodes)
    flags = pd.concat(
        [derive_glandular_flags(episodes), derive_extraglandular_flags(episodes)],
        axis=1,
    )
    out = pd.concat([episodes, flags], axis=1)
    out = derive_overlap_flags(out)
    out["overlap_status"] = out["overlap_status"].replace(
        "insufficient_info", "unclassifiable"
    )
    for key, meta in EXTRAGLANDULAR_DOMAINS.items():
        # Friendly domain columns accompany the derivation module's audit columns.
        out[key.upper() if key in {"pns", "cns"} else key] = out[meta["active_col"]]
    return out
