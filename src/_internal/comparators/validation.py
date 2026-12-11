"""Check published comparator grain, reference anchors, and privacy."""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
import pyarrow.parquet as pq

from src._internal.block_A._08_build_medications.contracts import key_set
from src._internal.block_A._10_build_integrated_longitudinal_dataset.contracts import _different
from src._internal.semantic_harmonization.effective_values import EFFECTIVE
from src._internal.semantic_harmonization.inventory import protected
from .artifacts import CONTEXT, INTEGRATION, KEYS, MASTER, MEMBERS, SEMANTIC, Blocked, PhaseContext, hash_file
from .clinical_features import BASELINE, FEATURE_FILES, MRN, SUBJECT
from .integration import compare_schema


def validate_effective(original, effective, cfg):
    """Require exact episode keys, structural values and shared physical types."""
    if not original.select(KEYS).equals(effective.select(KEYS), check_metadata=False):
        raise ValueError("Effective changed Step 10 episode keys or order")
    for field in original.schema:
        name = field.name
        if name in effective.column_names and effective.schema.field(name).type != field.type:
            raise ValueError(f"Effective changed the dtype of {name}")
        if protected(name, cfg) and (name not in effective.column_names or
                                     not original[name].equals(effective[name])):
            raise ValueError(f"Effective changed protected Step 10 data in {name}")
    if [name for name in effective.column_names if name.startswith("pop__") and
            effective[name].null_count != len(effective)]:
        raise ValueError("Effective populated a comparator POP value")


def validate_population(source, membership, episodes, master, context):
    """Reconcile every admitted patient, episode and reference anchor."""
    if membership.patient_id.isna().any() or membership.patient_id.duplicated().any():
        raise ValueError("Published comparator membership has invalid patient keys")
    admitted = source.loc[source.selection_status.eq("comparator")].set_index("patient_id")
    released = membership.set_index("patient_id")
    if set(admitted.index) != set(released.index) or set(admitted.index) != set(episodes.patient_id):
        raise ValueError("Published membership differs from the admitted Step 12 population")
    original = admitted.loc[released.index]
    for column in ["cohort_group", *BASELINE]:
        if _different(original[column].astype(released[column].dtype), released[column]).any():
            raise ValueError(f"Comparator patient registry changed {column}")
    observed = episodes.loc[episodes.clinical_visit.eq(True)]
    if key_set(master) != key_set(observed) or key_set(context) != key_set(observed):
        raise ValueError("Published Step 10 episode coverage differs from the dated clinical view")
    if not released.clinical_episode_count.eq(
            master.groupby("patient_id").size().reindex(released.index, fill_value=0)).all():
        raise ValueError("Clinical episode counts in the comparator patient registry are inconsistent")
    for frame in (master, context):
        pop = [c for c in frame if c.startswith("pop__")]
        if frame[pop].notna().any().any():
            raise ValueError("Comparator POP values must remain null")
    if released.pop_applicable.ne(False).any() or context.pop_applicable.ne(False).any():
        raise ValueError("POP applicability must be false for every comparator")
    reference = observed[KEYS + BASELINE + ["is_reference_baseline", "baseline_provenance"]]
    actual = master[[*KEYS, "clinical_baseline_episode_id", "clinical_baseline_date", "is_clinical_baseline"]].merge(
        reference, on=KEYS, validate="one_to_one")
    published_context = context[reference.columns].set_index(KEYS)
    expected_context = reference.set_index(KEYS).reindex(published_context.index)
    if any(_different(published_context[c], expected_context[c]).any() for c in expected_context):
        raise ValueError("Published comparator context differs from the Step 12 reference metadata")
    for canonical, comparator in (("clinical_baseline_episode_id", BASELINE[0]),
                                  ("clinical_baseline_date", BASELINE[1]),
                                  ("is_clinical_baseline", "is_reference_baseline")):
        if _different(actual[canonical], actual[comparator]).any():
            raise ValueError("Step 10 baseline compatibility aliases differ from Step 12")
    baseline = episodes.loc[episodes.is_reference_baseline.eq(True)]
    if baseline.patient_id.duplicated().any() or not baseline.clinical_visit.eq(True).all():
        raise ValueError("The comparator reference baselines are not unique clinical episodes")
    with_reference = released.loc[released[BASELINE[0]].notna()]
    if set(with_reference.index) != set(baseline.patient_id):
        raise ValueError("A patient reference baseline has no matching episode")
    joined = episodes.merge(released[[*BASELINE, "baseline_provenance"]].reset_index(), on="patient_id",
                            suffixes=("", "_member"), validate="many_to_one")
    if any(_different(joined[name], joined[f"{name}_member"]).any()
           for name in [*BASELINE, "baseline_provenance"]):
        raise ValueError("Episode reference metadata differs from the patient registry")
    if (_different(baseline.clinical_anchor_date, baseline[BASELINE[1]]).any()
            or _different(baseline.clinical_episode_id, baseline[BASELINE[0]]).any()):
        raise ValueError("Reference baseline does not match its episode key and anchor date")
    source_dates = pd.to_datetime(episodes.clinical_anchor_date)
    elapsed = (source_dates - episodes.reference_baseline_date).dt.days
    if _different(elapsed, episodes.time_since_clinical_baseline_days).any():
        raise ValueError("Baseline-relative days do not reconcile with canonical dates")


def validate_share(share: pd.DataFrame, mapping: dict[str, str], original: pd.DataFrame,
                   source: pd.DataFrame, sjd_share: pd.DataFrame) -> None:
    """Reject unsafe identifiers, cross-population collisions and noncanonical exports."""
    actual = set(share.patient_id.astype(str))
    if actual != set(mapping.values()) or len(share) != int(original.patient_id.isin(mapping).sum()):
        raise ValueError("Share export differs from authorized episode coverage")
    if set(value.casefold() for value in actual) & set(sjd_share.patient_id.str.casefold()):
        raise ValueError("Comparator share identifier collides with the published SjD share")
    if {"clinical_episode_id", SUBJECT, MRN} & set(share):
        raise ValueError("Share export includes an original identifier column")
    raw = set()
    for column in [*KEYS, MRN]:
        if column in source:
            raw.update(value.strip().casefold() for value in source[column].dropna().astype(str) if value.strip())
    if raw.intersection(value.casefold() for value in actual):
        raise ValueError("An approved subject number matches an original patient, episode or MRN identifier")
    # The canonical exporter masks labeled identifiers. Also reject unlabelled
    # exact tokens in its text fields, ignoring very short numeric measurements.
    tokens = sorted((value for value in raw if len(value) >= 4 or not value.isdecimal()), key=len, reverse=True)
    if tokens:
        pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, tokens)) + r")(?!\w)", re.I)
        for column in share.select_dtypes(include=["object", "string", "category"]).columns.difference(["patient_id"]):
            if share[column].astype("string").str.contains(pattern, na=False).any():
                raise ValueError(f"Share export contains an original identifier in {column}")


def run(ctx: PhaseContext) -> tuple[dict, list[Path]]:
    """Verify analytical availability against current, protected canonical products."""
    for name in ("sjd_master", "sjd_context", "sjd_effective", "sjd_spine", "sjd_share"):
        if not ctx.inputs[name].is_file():
            raise Blocked(f"Canonical SjD validation input is missing: {ctx.inputs[name]}")
    master_path = ctx.root / INTEGRATION / MASTER
    context_path = ctx.root / INTEGRATION / CONTEXT
    effective_path = ctx.root / SEMANTIC / EFFECTIVE
    source = pd.read_parquet(ctx.inputs["membership"])
    member = pd.read_parquet(ctx.root / INTEGRATION / MEMBERS)
    episodes = pd.read_parquet(ctx.root / FEATURE_FILES["episodes"])
    master, context = pd.read_parquet(master_path), pd.read_parquet(context_path)
    validate_population(source, member, episodes, master, context)
    sjd_ids = set(pd.read_parquet(ctx.inputs["sjd_spine"], columns=["patient_id"]).patient_id.astype("string"))
    if set(member.patient_id.astype("string")) & sjd_ids:
        raise ValueError("Comparator patient IDs overlap the canonical SjD population")
    if not set(source.loc[source.selection_status.eq("sjd"), "patient_id"].astype("string")) <= sjd_ids:
        raise ValueError("Published SjD spine does not cover the Step 12 SjD roster")

    from .semantic_harmonization import authorized_share_ids, comparator_config

    config = comparator_config(ctx)
    validate_effective(pq.read_table(master_path), pq.read_table(effective_path), config)
    effective = pd.read_parquet(effective_path)
    mapping, _, original_ids, sjd_share = authorized_share_ids(ctx, effective)
    share = pd.read_csv(ctx.root / SEMANTIC / "to_share.csv", dtype="string", keep_default_na=False)
    validate_share(share, mapping, effective, original_ids, sjd_share)
    schema = {name: compare_schema(pq.read_schema(path), ctx.inputs[reference]) for name, path, reference in [
        ("analytic", master_path, "sjd_master"), ("context", context_path, "sjd_context"),
        ("effective", effective_path, "sjd_effective"),
    ]}
    if any(report["status"] != "compatible" for report in schema.values()):
        raise ValueError("Shared comparator schemas differ from the published SjD schemas")
    return {
        "counts": dict(admitted_patients=len(member), clinical_episodes=len(master),
                       effective_episodes=len(effective), share_rows=len(share),
                       patients_without_eligible_clinical_episode=int(member.clinical_episode_count.eq(0).sum())),
        "schema": schema, "effective": str(effective_path),
        "canonical_sjd_before": ctx.protected,
        "canonical_sjd_after": {name: hash_file(Path(name)) for name in ctx.protected},
        "population_overlap": 0, "pop_applicable": False,
    }, []
