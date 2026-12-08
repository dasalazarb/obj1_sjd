"""Construction of analysis datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from src.derivations.pro_scoring import PRO_PRIMARY_MEASURES, score_all_pros


AGE_CANDIDATES = ("age_baseline", "ids__age_at_visit", "age_at_visit", "demographics__age_at_visit")
SEX_CANDIDATES = ("sex", "ids__sex", "demographics__sex", "gender", "ids__gender")
POP_LEVELS = ("Pop1", "Pop2", "Pop3")
OVERLAP_DEFINITION = "1=overlap_status == 'overlap'; 0=evaluable non-overlap; NA=unclassifiable/not evaluable"
SPINE_COLUMNS = [
    "patient_id", "clinical_episode_id", "clinical_anchor_date",
    "clinical_visit_number", "is_clinical_baseline",
    "clinical_baseline_episode_id", "clinical_baseline_date",
    "time_since_clinical_baseline_days", "time_since_clinical_baseline_years",
]
PROTOCOL_COLUMNS = ("parent_protocol", "protocol", "protocol_parent", "source_protocol")


def read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported input: {path}")


def load_spine(path: Path) -> pd.DataFrame:
    spine = read(path)
    missing = set(SPINE_COLUMNS) - set(spine)
    if missing:
        raise KeyError(f"Clinical spine lacks {sorted(missing)}")
    optional = [c for c in (*PROTOCOL_COLUMNS, "baseline_pop") if c in spine]
    spine = spine[SPINE_COLUMNS + optional].copy()
    for c in ("clinical_anchor_date", "clinical_baseline_date"):
        spine[c] = pd.to_datetime(spine[c], errors="coerce")
    keys = ["patient_id", "clinical_episode_id"]
    if spine[keys].isna().any().any() or spine.duplicated(keys).any():
        raise ValueError("Clinical spine violates patient + clinical episode identity")
    base = spine.loc[spine.is_clinical_baseline.eq(True)]
    if base.patient_id.duplicated().any():
        raise ValueError("More than one clinical baseline for a patient")
    if not base.clinical_episode_id.astype("string").eq(base.clinical_baseline_episode_id.astype("string")).all():
        raise ValueError("Clinical baseline episode mismatch")
    if not base.clinical_anchor_date.eq(base.clinical_baseline_date).all():
        raise ValueError("Clinical baseline date mismatch")
    return spine


def attach_baseline_pop(spine: pd.DataFrame, pop_path: Path) -> pd.DataFrame:
    if "baseline_pop" in spine:
        return spine
    if not pop_path.exists():
        spine["baseline_pop"] = pd.NA
        return spine
    pop = read(pop_path)
    candidate = next((c for c in ("baseline_pop", "baseline_pop_status", "pop_baseline_status") if c in pop), None)
    if candidate is None:
        spine["baseline_pop"] = pd.NA
        return spine
    values = pop[["patient_id", candidate]].dropna(subset=[candidate]).drop_duplicates()
    if values.patient_id.duplicated().any():
        raise ValueError("Upstream baseline Pop is not patient-constant")
    return spine.merge(values.rename(columns={candidate: "baseline_pop"}), on="patient_id", how="left", validate="many_to_one")


def attach_parent_protocol(spine: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """Attach canonical upstream protocol metadata by episode identity."""
    spine_candidate = next((column for column in PROTOCOL_COLUMNS if column in spine), None)
    if spine_candidate is not None and spine_candidate != "parent_protocol":
        spine = spine.rename(columns={spine_candidate: "parent_protocol"})
    if "parent_protocol" in spine and spine["parent_protocol"].notna().all():
        return spine
    candidate = next((column for column in PROTOCOL_COLUMNS if column in source), None)
    if candidate is None:
        if "parent_protocol" not in spine:
            spine["parent_protocol"] = pd.NA
        return spine
    keys = ["patient_id", "clinical_episode_id"]
    protocol = source[keys + [candidate]].dropna(subset=keys).copy()
    conflicting = protocol.dropna(subset=[candidate]).groupby(keys)[candidate].nunique().gt(1)
    if conflicting.any():
        raise ValueError("Upstream parent protocol is not unique by patient + clinical episode")
    protocol = protocol.drop_duplicates(keys).rename(columns={candidate: "_upstream_parent_protocol"})
    result = spine.merge(protocol, on=keys, how="left", validate="one_to_one")
    if "parent_protocol" in result:
        result["parent_protocol"] = result["parent_protocol"].fillna(result.pop("_upstream_parent_protocol"))
    else:
        result = result.rename(columns={"_upstream_parent_protocol": "parent_protocol"})
    return result


def attach_baseline_covariates(spine: pd.DataFrame, source: pd.DataFrame,
                               overlap_path: Path) -> pd.DataFrame:
    """Attach canonical baseline covariates without matching or deriving by date."""
    keys = ["patient_id", "clinical_episode_id"]
    age_col = next((c for c in AGE_CANDIDATES if c in source), None)
    sex_col = next((c for c in SEX_CANDIDATES if c in source), None)
    base_keys = spine.loc[spine.is_clinical_baseline.eq(True), keys]
    covars = base_keys.copy()
    for source_col, target in ((age_col, "age_baseline"), (sex_col, "sex")):
        if source_col is None:
            covars[target] = pd.NA
            continue
        values = source[keys + [source_col]].dropna(subset=keys).drop_duplicates()
        conflicts = values.dropna(subset=[source_col]).groupby(keys)[source_col].nunique().gt(1)
        if conflicts.any():
            raise ValueError(f"Upstream {target} is not unique within the clinical baseline episode")
        values = (values.groupby(keys, as_index=False, dropna=False)[source_col]
                  .agg(lambda x: x.dropna().iloc[0] if x.notna().any() else np.nan)
                  .rename(columns={source_col: target}))
        covars = covars.merge(values, on=keys, how="left", validate="one_to_one")
    if not overlap_path.exists():
        covars["overlap_baseline"] = np.nan
    else:
        overlap = read(overlap_path)
        required = {*keys, "is_clinical_baseline", "overlap_status"}
        if not required.issubset(overlap.columns):
            raise KeyError(f"Canonical overlap product lacks {sorted(required-set(overlap.columns))}")
        evaluable_col = next((c for c in ("overlap_evaluable", "is_overlap_evaluable") if c in overlap), None)
        keep = keys + ["overlap_status"] + ([evaluable_col] if evaluable_col else [])
        overlap = overlap.loc[overlap.is_clinical_baseline.eq(True), keep]
        if overlap.duplicated(keys).any():
            raise ValueError("Canonical overlap product has duplicate baseline episode keys")
        status = overlap.overlap_status.astype("string").str.strip().str.lower()
        unclassifiable = status.isna() | status.isin({"unclassifiable", "insufficient_info", "unknown", "not_evaluable"})
        if evaluable_col:
            unclassifiable |= ~overlap[evaluable_col].eq(True)
        overlap["overlap_baseline"] = np.where(unclassifiable, np.nan, status.eq("overlap").astype(float))
        covars = covars.merge(overlap[keys + ["overlap_baseline"]], on=keys, how="left", validate="one_to_one")
    patient_covars = covars.drop(columns="clinical_episode_id")
    if patient_covars.patient_id.duplicated().any():
        raise ValueError("More than one canonical clinical baseline covariate row per patient")
    return spine.merge(patient_covars, on="patient_id", how="left", validate="many_to_one")


def instrument_columns(instrument: str, scored: pd.DataFrame) -> list[str]:
    prefix = {"ESSPRI": "esspri_", "SF-36": "sf36_", "PROFAD": "profad_", "MDAFS": "mdafs_"}[instrument]
    return [c for c in scored if c.startswith(prefix)]


def canonical_episode_data(raw: pd.DataFrame, spine: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    keys = ["patient_id", "clinical_episode_id"]
    missing = set(keys) - set(raw)
    if missing:
        raise KeyError("PRO responses require upstream episode assignment: " + ", ".join(sorted(missing)))
    raw = raw.copy()
    raw["_raw_row"] = np.arange(len(raw))
    known = spine[keys].drop_duplicates().assign(_mapped=True)
    mapped = raw.merge(known, on=keys, how="left", validate="many_to_one")
    outside_spine = mapped["_mapped"].isna()
    valid_identity = mapped[keys].notna().all(axis=1)
    should_be_clinical = mapped.get("clinical_visit", pd.Series(False, index=mapped.index)).eq(True)
    nonclinical = outside_spine & valid_identity & ~should_be_clinical
    true_failure = outside_spine & should_be_clinical
    analysis_raw = mapped.loc[~outside_spine].drop(columns="_mapped").copy()
    scored = score_all_pros(analysis_raw)
    violations = pd.DataFrame(scored.attrs.get("pro_range_violations", []))
    episode = spine.copy()
    conflicts: list[dict[str, Any]] = []
    duplicate_groups = 0
    for instrument, primary in PRO_PRIMARY_MEASURES.items():
        cols = instrument_columns(instrument, scored)
        stem = instrument.lower().replace("-", "")
        selected = []
        for key, group in scored.groupby(keys, dropna=False, sort=False):
            has_any = group[f"{stem}_any_item_present"]
            relevant = group.loc[has_any]
            if relevant.empty:
                continue
            if len(relevant) > 1:
                duplicate_groups += 1
            valid = relevant.loc[relevant[primary].notna()]
            values = valid[primary].dropna().unique()
            conflict = len(values) > 1
            if conflict:
                conflicts.append({"patient_id": key[0], "clinical_episode_id": key[1], "instrument": instrument,
                                  "n_rows": len(relevant), "n_valid": len(valid), "distinct_valid_scores": "|".join(map(str, values)),
                                  "resolution": "scores_set_missing"})
                chosen = relevant.iloc[0].copy()
                chosen[cols] = np.nan
            else:
                chosen = (valid.iloc[0] if len(valid) else relevant.iloc[0]).copy()
            record = {keys[0]: key[0], keys[1]: key[1], **{c: chosen[c] for c in cols}}
            record[f"{stem}_available"] = True
            record[f"{stem}_complete"] = bool(not conflict and pd.notna(chosen[primary]))
            record[f"{stem}_conflict"] = conflict
            selected.append(record)
        if selected:
            episode = episode.merge(pd.DataFrame(selected), on=keys, how="left", validate="one_to_one")
        for suffix in ("available", "complete", "conflict"):
            col = f"{stem}_{suffix}"
            if col not in episode:
                episode[col] = False
            episode[col] = episode[col].fillna(False).astype(bool)
    # Public names requested by the specification.
    episode = episode.rename(columns={"sf36_available": "sf36_available", "sf36_complete": "sf36_complete"})
    episode = episode.sort_values(["patient_id", "clinical_anchor_date", "clinical_episode_id"]).reset_index(drop=True)
    mapping = pd.DataFrame([{
        "n_source_episode_rows": len(raw),
        "n_source_unique_episodes": int(mapped.loc[valid_identity, keys].drop_duplicates().shape[0]),
        "n_clinical_episodes_included": int(mapped.loc[~outside_spine, keys].drop_duplicates().shape[0]),
        "n_nonclinical_episodes_excluded": int(mapped.loc[nonclinical, keys].drop_duplicates().shape[0]),
        "n_true_episode_mapping_failures": int(true_failure.sum()),
        "n_rows_with_patient_id": int(raw.patient_id.notna().sum()),
        "n_rows_with_episode_id": int(raw.clinical_episode_id.notna().sum()),
        "n_multiple_rows_same_patient_episode_instrument": duplicate_groups,
        "n_conflicts_same_patient_episode_instrument": len(conflicts),
    }])
    return episode, pd.DataFrame(conflicts), violations, {**mapping.iloc[0].to_dict()}
