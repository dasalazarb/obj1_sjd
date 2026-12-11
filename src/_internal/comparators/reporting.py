"""Aggregate patient-level availability using comparator group and protocol."""

from __future__ import annotations
import pandas as pd

from .artifacts import KEYS

COVERAGE_COLUMNS = ["group", "protocol", "modality", "variable", "patients",
                    "observed", "records", "applicability"]


def episodes_by_scope(episodes: pd.DataFrame, membership: pd.DataFrame):
    """Yield admitted patients and episode keys under the report's linked filters."""
    protocols = episodes.protocols.astype("string").fillna("Unknown").str.split(r"\s*\|\s*")
    for group, members in membership.groupby("cohort_group", sort=True):
        group_episodes = episodes.loc[episodes.patient_id.isin(members.patient_id)]
        for protocol in ("All", "11D", "15D", "Unknown"):
            scoped = (group_episodes if protocol == "All" else
                      group_episodes.loc[protocols.loc[group_episodes.index].map(lambda items: protocol in items)])
            patients = set(members.patient_id if protocol == "All" else scoped.patient_id)
            if patients:
                yield group, protocol, patients, scoped[KEYS]


def coverage_rows(episodes, membership, modalities, *, include_pop=False):
    """Count observed patient-episode rows and unique patients by filter selection."""
    prepared = []
    for modality, (frame, availability_flags) in modalities.items():
        values = frame.set_index(KEYS)
        present = values.eq(True).fillna(False) if availability_flags else values.notna()
        prepared.append((modality, present))
    rows = []
    for group, protocol, patients, scope in episodes_by_scope(episodes, membership):
        keys = pd.MultiIndex.from_frame(scope)
        for modality, present in prepared:
            local = present.loc[present.index.isin(keys)]
            episodes_observed = local.sum()
            patients_observed = local.groupby(level="patient_id").any().sum()
            rows.extend(dict(group=group, protocol=protocol, modality=modality, variable=variable,
                             patients=len(patients), observed=int(patients_observed[variable]),
                             records=int(episodes_observed[variable]), applicability="applicable")
                        for variable in present)
        if include_pop:
            rows.append(dict(group=group, protocol=protocol, modality="Integration", variable="POP",
                             patients=len(patients), observed=None, records=None, applicability="not_applicable"))
    return rows
