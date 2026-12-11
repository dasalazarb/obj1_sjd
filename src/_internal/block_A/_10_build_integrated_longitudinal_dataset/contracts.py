"""Analysis contracts and shared definitions."""

from dataclasses import dataclass
from typing import Iterable
import pandas as pd
from src._internal.block_A.baseline_time import validate_signed_baseline_time


KEYS = ["patient_id", "clinical_episode_id"]
STRUCTURAL_COLUMNS = [
    "patient_id", "clinical_episode_id", "clinical_anchor_date",
    "clinical_visit_number", "clinical_visit", "visit_type",
    "episode_start_date", "episode_end_date", "clinical_baseline_episode_id",
    "clinical_baseline_date", "is_clinical_baseline",
    "time_since_clinical_baseline_days", "time_since_clinical_baseline_years",
]
DATE_COLUMNS = {
    "clinical_anchor_date", "episode_start_date", "episode_end_date",
    "clinical_baseline_date", "visit_date", "visit_date_clean", "event_date", "baseline_date",
    "observed_baseline_date", "row_date_original", "row_date_min", "row_date_max",
}
DATASET_CONTRACT_VERSION = "clinical_episode_curated_v2"
INTEGRATION_BUILD_VERSION = "v9_ordered_share_candidate"


class CurationContractError(AssertionError):
    """Raised when a new or invalid upstream variable violates the contract."""


@dataclass
class CuratedBuild:
    analytic: pd.DataFrame
    context: pd.DataFrame
    coverage: pd.DataFrame
    registry: pd.DataFrame
    source_summaries: list[dict]
    key_mismatches: list[dict]
    structural_discrepancies: list[dict]
    redundancy_audit: pd.DataFrame


def require_columns(frame: pd.DataFrame, columns: Iterable[str], source: str) -> None:
    missing = [column for column in columns if column not in frame]
    if missing:
        raise AssertionError(f"{source} is missing required columns: {missing}")


def _normalise_structure(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in DATE_COLUMNS & set(frame.columns):
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
    for column in ["patient_id", "clinical_episode_id", "clinical_baseline_episode_id"]:
        if column in frame:
            frame[column] = frame[column].astype("string")
    return frame


def _different(left: pd.Series, right: pd.Series) -> pd.Series:
    """Return null-safe semantic inequality (including aligned date values)."""
    return left.isna().ne(right.isna()) | (
        left.notna() & right.notna() & ~left.eq(right)
    )


def validate_spine(spine: pd.DataFrame) -> pd.DataFrame:
    require_columns(spine, STRUCTURAL_COLUMNS, "clinical_spine")
    spine = _normalise_structure(spine)
    if "ids__interval_name" in spine:
        # Source labels are authoritative: only trim whitespace and preserve NA.
        # Step 10 deliberately does not infer intervals from dates.
        interval = spine["ids__interval_name"].astype("string").str.strip()
        spine["ids__interval_name"] = interval.mask(interval.eq(""), pd.NA)
    if spine.duplicated(KEYS).any():
        raise AssertionError("clinical_spine has duplicate patient_id + clinical_episode_id keys")
    if not spine["clinical_visit"].fillna(False).astype(bool).all():
        raise AssertionError("clinical_spine contains non-clinical visits")
    if spine["clinical_visit_number"].isna().any() or spine["clinical_visit_number"].lt(1).any():
        raise AssertionError("clinical_visit_number must be >= 1")
    ordered = spine.sort_values(
        ["patient_id", "clinical_anchor_date", "clinical_visit_number", "clinical_episode_id"]
    )
    groups = ordered.groupby("patient_id", sort=False)
    if groups["clinical_visit_number"].diff().dropna().le(0).any():
        raise AssertionError("clinical_visit_number must be strictly increasing within patient")
    if any(not group["clinical_anchor_date"].is_monotonic_increasing for _, group in groups):
        raise AssertionError("clinical_anchor_date must increase monotonically within patient")
    baseline = spine["is_clinical_baseline"].fillna(False).astype(bool)
    if baseline.groupby(spine["patient_id"]).sum().gt(1).any():
        raise AssertionError("a patient has more than one clinical baseline")
    if (spine.loc[baseline, "clinical_episode_id"] != spine.loc[baseline, "clinical_baseline_episode_id"]).any():
        raise AssertionError("clinical baseline episode identity is inconsistent")
    if _different(spine.loc[baseline, "clinical_anchor_date"], spine.loc[baseline, "clinical_baseline_date"]).any():
        raise AssertionError("clinical baseline date is inconsistent")
    # The first eligible clinical baseline need not be the first clinical episode.
    # Preserve every upstream key; only inconsistent elapsed times are invalid.
    try:
        validate_signed_baseline_time(spine)
    except ValueError as exc:
        raise AssertionError(str(exc)) from exc
    return spine


def validate_source(spine: pd.DataFrame, source: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict, list[dict], list[dict]]:
    """Validate a complete one-to-one episode product without curating columns."""
    source = _normalise_structure(source)
    require_columns(source, KEYS, name)
    duplicates = int(source.duplicated(KEYS).sum())
    spine_keys = set(map(tuple, spine[KEYS].itertuples(index=False, name=None)))
    source_keys = set(map(tuple, source[KEYS].itertuples(index=False, name=None)))
    missing, extra = spine_keys - source_keys, source_keys - spine_keys
    mismatches = (
        [{"source": name, **dict(zip(KEYS, key)), "mismatch": "missing_from_source"} for key in sorted(missing)]
        + [{"source": name, **dict(zip(KEYS, key)), "mismatch": "extra_in_source"} for key in sorted(extra)]
    )
    discrepancies: list[dict] = []
    shared = [c for c in STRUCTURAL_COLUMNS if c not in KEYS and c in source]
    compared = spine[KEYS + shared].merge(source[KEYS + shared], on=KEYS, suffixes=("_spine", "_source"))
    for column in shared:
        mask = _different(compared[f"{column}_spine"], compared[f"{column}_source"])
        for row in compared.loc[mask, KEYS + [f"{column}_spine", f"{column}_source"]].itertuples(index=False, name=None):
            discrepancies.append({"source": name, **dict(zip(KEYS, row[:2])), "variable": column,
                                  "spine_value": row[2], "source_value": row[3]})
    inherited = sorted((set(source.columns) & set(spine.columns)) - set(KEYS))
    summary = {
        "source": name, "n_rows": len(source), "n_columns": len(source.columns),
        "n_patients": source.patient_id.nunique(),
        "n_unique_patient_episode": len(source_keys), "n_duplicates": duplicates,
        "n_missing_spine_keys": len(missing), "n_extra_keys": len(extra),
        "structural_discrepancies": len(discrepancies),
        "n_inherited_spine_columns": len(inherited),
    }
    if duplicates or missing or extra or discrepancies:
        raise AssertionError(f"{name} violates clinical-spine contract: {summary}")
    return source, summary, mismatches, discrepancies


def _normalise_sex(values: pd.Series) -> pd.Series:
    mapped = values.astype("string").str.strip().str.casefold().replace({
        "f": "female", "female": "female", "mujer": "female",
        "m": "male", "male": "male", "hombre": "male",
    })
    return mapped.mask(mapped.eq(""), pd.NA)


def validate_overlap_contract(overlap: pd.DataFrame) -> None:
    """Fail closed on upstream tri-state contradictions; never repair phenotypes."""
    errors: list[str] = []
    active_cols = [c for c in overlap if c.startswith("eg_") and c.endswith("_active")]
    for active_col in active_cols:
        stem = active_col[:-len("_active")]
        evaluable_col = f"{stem}_evaluable"
        # The ESSDAI glandular score is not the aggregate glandular phenotype.
        score_col = ("eg_glandular_ordinal_score" if stem == "eg_glandular_domain"
                     else f"{stem}_ordinal_score")
        if evaluable_col not in overlap:
            errors.append(f"{active_col}: missing paired evaluability")
            continue
        active = overlap[active_col].astype("boolean")
        evaluable = overlap[evaluable_col].astype("boolean")
        if (evaluable.eq(False) & active.notna()).any() or (evaluable.eq(True) & active.isna()).any():
            errors.append(f"{stem}: active/evaluable contradiction")
        if score_col in overlap:
            score = pd.to_numeric(overlap[score_col], errors="coerce")
            if (evaluable.eq(False) & score.notna()).any() or (evaluable.eq(True) & ~score.isin([0, 1, 2, 3])).any():
                errors.append(f"{stem}: ordinal/evaluable contradiction")
            if (evaluable.eq(True) & active.ne(score.gt(0))).any():
                errors.append(f"{stem}: ordinal/active contradiction")
    required = {"glandular_active", "extraglandular_active", "overlap_active", "overlap_evaluable", "overlap_status"}
    if required <= set(overlap):
        g = overlap.glandular_active.astype("boolean")
        e = overlap.extraglandular_active.astype("boolean")
        expected_eval = g.notna() & e.notna()
        expected_active = g & e
        expected_status = pd.Series("unclassifiable", index=overlap.index)
        expected_status.loc[expected_eval & g.eq(True) & e.eq(True)] = "overlap"
        expected_status.loc[expected_eval & g.eq(True) & e.eq(False)] = "glandular_only"
        expected_status.loc[expected_eval & g.eq(False) & e.eq(True)] = "extraglandular_only"
        expected_status.loc[expected_eval & g.eq(False) & e.eq(False)] = "neither"
        if _different(overlap.overlap_evaluable.astype("boolean"), expected_eval.astype("boolean")).any():
            errors.append("overlap_evaluable contradicts axis availability")
        if _different(overlap.overlap_active.astype("boolean"), expected_active.astype("boolean")).any():
            errors.append("overlap_active contradicts Kleene AND")
        if _different(overlap.overlap_status.astype("string"), expected_status.astype("string")).any():
            errors.append("overlap_status contradicts tri-state matrix")
    if errors:
        raise CurationContractError("overlap semantic contract failed: " + "; ".join(errors))
