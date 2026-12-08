"""As-of serology evidence and history."""

from __future__ import annotations

from typing import Any
import pandas as pd
from .harmonization import _reference_status, _text
from .schema import _column, KEY


def _status_is_positive(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    if value == "positive":
        return True
    if value == "negative":
        return False
    return pd.NA


def _hla_consensus(evidence: pd.DataFrame, harmonized: bool) -> tuple[Any, bool]:
    values = {}
    for _, row in evidence.iterrows():
        text = _text(row, "result_text")
        if not text and (not harmonized or pd.isna(row.get("result_text"))):
            text = _text(row, "result_raw")
        if text:
            key = text.casefold()
            values.setdefault(key, text if harmonized else key)
    if harmonized and not values and _column(evidence, "_effective_result_removed", False).any():
        return "", False
    return (next(iter(values.values())) if len(values) == 1 else pd.NA, len(values) > 1)


def derive_serology_history(
    spine: pd.DataFrame, selected: pd.DataFrame, usable: pd.DataFrame, *, harmonized: bool = False
) -> dict[str, pd.Series]:
    """Compute Step 01 history at each anchor and retrospective HLA consensus."""
    # Include analytes observed only in nonclinical episodes: their dynamic
    # episode value stays missing, but dated stable/genetic history may still
    # legitimately become known at a later clinical visit.
    families = (
        usable.groupby("lab_id")["lab_family"].first()
        if not usable.empty
        else pd.Series(dtype="object")
    )
    wide_index = spine.index
    anchors = pd.to_datetime(spine["clinical_anchor_date"], errors="coerce")
    lab_dates = pd.to_datetime(usable["lab_date"], errors="coerce")
    derived_columns: dict[str, pd.Series] = {}
    selected_groups = dict(tuple(selected.groupby("lab_id", sort=False))) if not selected.empty else {}
    evidence_groups = dict(tuple(usable.groupby("lab_id", sort=False))) if not usable.empty else {}
    for analyte, family in families.items():
        part = selected_groups.get(analyte, selected.iloc[0:0])
        if part.empty:
            status_series = pd.Series(pd.NA, index=wide_index, dtype="string")
        else:
            status_series = (
                part.set_index(KEY)["selected_reference_status"]
                .reindex(wide_index)
                .astype("string")
            )
        derived_columns[f"{analyte}__episode_status"] = status_series
        if pd.isna(family) or family not in {"stable_autoimmune", "fixed_genetic"}:
            continue
        evidence = evidence_groups[analyte].copy()
        evidence["_date"] = lab_dates.reindex(evidence.index)
        if family == "stable_autoimmune":
            evidence["_status"] = evidence.apply(
                lambda r: pd.NA if harmonized and r.get("_effective_result_removed", False)
                else _status_is_positive(_reference_status(r)), axis=1
            )
            if evidence["_status"].notna().any():
                dated = evidence.loc[evidence["_status"].notna() & evidence["_date"].notna()]
                first_known = dated.groupby("patient_id")["_date"].min()
                first_positive = dated.loc[dated["_status"].eq(True)].groupby("patient_id")["_date"].min()
                values = []
                for (pid, _), date in zip(wide_index, anchors):
                    known = first_known.get(pid, pd.NaT)
                    positive = first_positive.get(pid, pd.NaT)
                    values.append(pd.NA if pd.isna(date) or pd.isna(known) or known > date
                                  else bool(pd.notna(positive) and positive <= date))
                derived_columns[f"{analyte}__ever_positive_through_episode"] = pd.Series(
                    pd.array(values, dtype="boolean"), index=wide_index
                )
        if pd.notna(family) and family == "fixed_genetic":
            consensus, consensus_conflict = {}, {}
            by_patient = dict(tuple(evidence.groupby("patient_id")))
            for pid, patient in by_patient.items():
                consensus[pid], consensus_conflict[pid] = _hla_consensus(patient, harmonized)
            derived_columns[f"{analyte}__patient_consensus_value"] = pd.Series(
                [consensus.get(pid, pd.NA) for pid, _ in wide_index],
                index=wide_index,
                dtype="string",
            )
            derived_columns[f"{analyte}__patient_consensus_conflict"] = pd.Series(
                pd.array(
                    [consensus_conflict.get(pid, False) for pid, _ in wide_index],
                    dtype="boolean",
                ),
                index=wide_index,
            )
            # Preserve input order within each patient (including equal dates),
            # but avoid scanning other patients and recomputing the prior subset.
            known, asof_values = [], []
            empty = evidence.iloc[0:0]
            for (pid, _), date in zip(wide_index, anchors):
                patient = by_patient.get(pid, empty)
                prior = patient.loc[patient._date.notna() & patient._date.le(date)]
                known.append(bool(len(prior)))
                asof_values.append(_hla_consensus(prior, harmonized)[0])
            derived_columns[f"{analyte}__known_through_episode"] = pd.Series(
                pd.array(known, dtype="boolean"), index=wide_index
            )
            derived_columns[f"{analyte}__asof_value"] = pd.Series(
                asof_values, index=wide_index, dtype="string"
            )
    return derived_columns
