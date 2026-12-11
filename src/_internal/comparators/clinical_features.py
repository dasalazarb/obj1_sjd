"""Derive only the shared producers' inputs to the comparator Step 10 build."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
import secrets

import pandas as pd

from src.derivations.overlap_flags import EXTRAGLANDULAR_DOMAINS
from src.derivations.pro_scoring import PRO_PRIMARY_MEASURES

from src._internal.block_A._06_overlap_glandular.inputs import derive_episode_level
from src._internal.block_A._06_overlap_glandular.sensitivity import add_sensitivity_phenotypes
from src._internal.block_A._08_build_medications import documentation, source_inputs
from src._internal.block_A._08_build_medications.contracts import key_set
from src._internal.block_A._08_build_medications.episode_features import build as medication_features
from src._internal.block_A._08_build_medications.episode_linkage import match
from src._internal.block_A._09_pros_longitudinal import datasets as pros
from src._internal.block_A._09_pros_longitudinal.qc import range_violations
from src._internal.block_A._10_build_integrated_longitudinal_dataset.contracts import STRUCTURAL_COLUMNS
from .artifacts import Blocked, FEATURES, KEYS, QC, SOURCE_BASELINE, VIEW_METADATA, PhaseContext, read_json
from .reporting import COVERAGE_COLUMNS, coverage_rows

PRODUCERS = ("clinical_spine", "pop", "labs", "overlap", "pros", "extended_clinical")
SUBJECT = "ids__subject_number"
MRN = "ids__patient_record_number"
BASELINE = ["reference_baseline_episode_id", "reference_baseline_date"]
REFERENCE = "Step 12 first dated clinical episode (reference baseline)"
COVERAGE = QC / "clinical_features" / "clinical_feature_coverage.csv"
FEATURE_FILES = {
    name: FEATURES / f"{name}.parquet"
    for name in (*PRODUCERS, "episodes", "medications", "clinical_quality")
}


def prepare_spines(source: pd.DataFrame, history: pd.DataFrame,
                   membership: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain the original Step 12 references and create the Step 00 input view."""
    key_set(source)
    key_set(history)
    source = source.copy()
    for key in KEYS:
        source[key] = source[key].astype("string")
    if not key_set(source) <= key_set(history):
        raise ValueError("Comparator episodes are absent from Step 12 classification history")
    protocols = history[KEYS + ["protocols"]].astype("string")
    source = source.merge(protocols, on=KEYS, how="left", validate="one_to_one")
    groups = membership[["patient_id", "cohort_group"]].astype("string")
    source = source.merge(groups, on="patient_id", how="left", validate="many_to_one")
    if source.cohort_group.isna().any():
        raise ValueError("Comparator episodes are missing an admitted cohort group")
    for column in SOURCE_BASELINE:
        source[f"source_{column}"] = source[column]
    source["reference_baseline_date"] = pd.to_datetime(source["reference_baseline_date"], errors="raise")
    source["reference_baseline_episode_id"] = source["reference_baseline_episode_id"].astype("string")
    source["is_reference_baseline"] = source["is_reference_baseline"].astype("boolean")
    source = source.assign(
        clinical_baseline_episode_id=source["reference_baseline_episode_id"],
        clinical_baseline_date=source["reference_baseline_date"],
        is_clinical_baseline=source["is_reference_baseline"],
        baseline_provenance=REFERENCE, pop_applicable=False,
    )
    step00 = import_module("src.00_build_visit_spine")
    eligible = source.clinical_visit.eq(True) & source.clinical_anchor_date.notna()
    # Step 10 needs a dated, ordered anchor. Undated episodes stay in the full view.
    source["clinical_visit"] = eligible.fillna(False).astype("boolean")
    all_episodes, clinical, _, _ = step00.build_episode_spines(source)
    ordered = all_episodes.sort_values(["patient_id", "episode_start_date", "clinical_episode_id"])
    reached = ordered.groupby("patient_id")["is_reference_baseline"].cummax()
    all_episodes["is_pre_clinical_baseline"] = ~reached & ordered.reference_baseline_episode_id.notna()
    clinical["is_pre_clinical_baseline"] = all_episodes.loc[clinical.index, "is_pre_clinical_baseline"]
    return all_episodes, clinical


def observed_activity(spine: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep documented activity and observed scores with nullable POP placeholders."""
    scores = import_module("src.block_A.01_essdai_esspri")
    sources = [scores.ESSDAI_TOTAL_COL, *scores.ESSPRI_COMPONENTS]
    frame = spine.reindex(columns=KEYS + sources).copy()
    frame, invalid_essdai = scores.derive_essdai_total(frame)
    frame, invalid_esspri = scores.derive_esspri_total(frame)
    columns = ["essdai_total", *scores.ESSPRI_COMPONENTS.values(), "esspri_total"]
    frame[columns] = frame[columns].astype("float64")
    frame = frame[KEYS + columns].copy()
    for column in ("pop_status", "pop_status_detailed", "pop_missingness_label"):
        frame[column] = pd.Series(pd.NA, index=frame.index, dtype="string")
    return frame, {"essdai_out_of_range": invalid_essdai, "esspri_items_out_of_range": invalid_esspri}


def build_medications(ctx: PhaseContext, all_episodes: pd.DataFrame, clinical: pd.DataFrame):
    """Run the Step 08 linkage on verified comparator EHR and episode sources."""
    crosswalk = read_json(ctx.inputs["mrn_linkage"])
    by_normalized = {}
    for mrn, patient in crosswalk.items():
        key, quality = documentation.serology_patient_id_match(mrn)
        if not key or quality == "unsafe_numeric_mrn" or key in by_normalized:
            raise Blocked("The comparator MRN crosswalk is ambiguous under Step 08 normalization")
        by_normalized[key] = patient
    frames = {}
    for protocol in source_inputs.SOURCES:
        path = ctx.inputs[f"medications:{protocol}"]
        frame = pd.read_csv(path, dtype="string", keep_default_na=False)
        required = {"MRN", "Medication Name", "Drug Ingredient", *source_inputs.DATE_FIELDS.values()}
        if not frame.columns.is_unique or not required.issubset(frame):
            raise Blocked(f"Comparator medication schema is incomplete for {protocol}")
        keys = frame["MRN"].map(lambda value: documentation.serology_patient_id_match(value)[0])
        if not keys.isin(by_normalized).all():
            raise Blocked(f"Unverified medication MRN in the filtered comparator extract for {protocol}")
        frames[protocol] = frame
    visits = pd.read_parquet(ctx.inputs["ctdb"])
    if not any(c in visits for c in documentation.CTDB_RX_NAMES):
        raise Blocked("CTDB comparator source lacks the Step 08 current medication name fields")
    row_map = pd.read_parquet(ctx.inputs["row_map"])
    # Step 08 uses the key for in-memory joins. Only canonical episode name
    # features leave this process, with their original analytical join keys.
    key = secrets.token_bytes(32)
    catalog, qc = source_inputs.build_catalog(
        frames, visits, row_map, all_episodes, set(all_episodes.patient_id), {
            "mode": "serology_normalized_id", "normalized_mapping": by_normalized,
            "ambiguous_mrns": set(), "n_btris_rows_outside_eligibility": 0,
        }, key,
    )
    links = match(catalog, clinical, key)
    features = medication_features(clinical, links)
    return features, {
        "documented_btris_orders": qc["n_btris"],
        "documented_ctdb_mentions": qc["n_ctdb"],
        "unmapped_or_uncertain_documents": qc["n_unmapped_or_uncertain"],
        "consent_only_review_relations": int(links.evidence_level.eq("consent_only_review").sum()),
    }


def clinical_inputs(ctx: PhaseContext, membership: pd.DataFrame):
    """Assemble episode features and capture QC without running study analyses."""
    source = pd.read_parquet(ctx.inputs["comparator"])
    history = pd.read_parquet(ctx.inputs["history"])
    episodes, clinical = prepare_spines(source, history, membership)
    if set(episodes.patient_id) != set(membership.patient_id):
        raise ValueError("The Step 12 spine does not cover all admitted patients")

    labs = pd.read_parquet(ctx.inputs["labs"])
    baseline = pd.read_parquet(ctx.inputs["baseline_wide"])
    selected = pd.read_parquet(ctx.inputs["baseline_long"])
    if (set(baseline.patient_id) != set(membership.patient_id)
            or set(selected.patient_id) != set(membership.patient_id)
            or not set(labs.patient_id) <= set(membership.patient_id)):
        raise ValueError("Step 20/20b patient coverage differs from Step 12")

    original = source.set_index(KEYS).clinical_visit
    episodes["source_clinical_visit"] = original.reindex(pd.MultiIndex.from_frame(episodes[KEYS])).to_numpy()
    serology = import_module("src.block_A.01_serological_profile").compute_episode_features(
        episodes.assign(clinical_visit=episodes.source_clinical_visit), clinical, labs, baseline)
    clinical_step10 = clinical.drop(columns=VIEW_METADATA)
    domain_columns = [domain["col"] for domain in EXTRAGLANDULAR_DOMAINS.values()]
    missing_domains = [column for column in domain_columns if column not in clinical_step10]
    overlap_source = clinical_step10.assign(**{
        column: pd.Series(pd.NA, index=clinical_step10.index, dtype="Float64") for column in missing_domains
    })
    overlap = add_sensitivity_phenotypes(derive_episode_level(overlap_source)).drop(columns=missing_domains)
    extended = import_module("src.block_A.01_extended_clinical_phenotype")
    phenotypes, invalid, conflicts = extended.build_extended_clinical_longitudinal(clinical)
    observed, score_qc = observed_activity(clinical)
    pro_spine = pros.attach_parent_protocol(clinical[pros.SPINE_COLUMNS], clinical)
    # Baseline covariates are the only extras from the Step 09 model setup that
    # Step 10 consumes. The overlap and POP annotations are downstream-derived.
    pro_spine = pros.attach_baseline_covariates(pro_spine, clinical, ctx.work / "unused_overlap.parquet")
    pro, pro_conflicts, _, mapping = pros.canonical_episode_data(episodes, pro_spine)
    if mapping["n_true_episode_mapping_failures"] or range_violations(pro):
        raise ValueError("Step 09 comparator scoring or episode mapping failed")
    for name in PRO_PRIMARY_MEASURES.values():
        if name not in pro:
            pro[name] = pd.Series(float("nan"), index=pro.index, dtype="float64")
    # Both producers target the same ESSPRI fields. Use the observed Step 01
    # contract as the canonical owner, as Step 10's alias rules require.
    med, medication_qc = build_medications(ctx, episodes, clinical)

    frames = dict(clinical_spine=clinical_step10, pop=observed, labs=serology.wide,
                  overlap=overlap, pros=pro, extended_clinical=phenotypes)
    episode_fields = [*STRUCTURAL_COLUMNS, *VIEW_METADATA, SUBJECT]
    # Retain both the source marker and the eligibility of the dated Step 10 view.
    frames["episodes"] = episodes.reindex(columns=[*episode_fields, "source_clinical_visit"])
    frames["episodes"][SUBJECT] = frames["episodes"][SUBJECT].astype("string")
    frames["medications"] = med
    quality_sources = {"labs": serology.wide, "extended_clinical": phenotypes, "pros": pro}
    quality = clinical[KEYS].copy()
    for modality, frame in quality_sources.items():
        columns = [c for c in frame if c.endswith(("_conflict", "__episode_status", "__selection_status"))]
        quality = quality.merge(frame[KEYS + columns].rename(
            columns={c: f"{modality}::{c}" for c in columns}), on=KEYS, validate="one_to_one")
    frames["clinical_quality"] = quality

    adjudication = [c for c in selected if "conflict" in c or "discord" in c]
    flags = {
        feature: {column: int(values[column].eq(True).sum()) for column in adjudication}
        for feature, values in selected.groupby("baseline_feature", sort=True)
    }
    linked = labs.loc[labs.matched_clinical_episode_id.notna(),
                       ["patient_id", "matched_clinical_episode_id"]]
    clinical_matches = pd.MultiIndex.from_frame(linked).isin(pd.MultiIndex.from_frame(clinical[KEYS]))

    qc = {
        "admitted_patients": len(membership), "episodes": len(episodes),
        "clinical_episodes": len(clinical), "nonclinical_or_undated_episodes": len(episodes)-len(clinical),
        "patients_without_eligible_clinical_episode": len(membership)-clinical.patient_id.nunique(),
        "raw_lab_records": len(labs),
        "raw_lab_records_without_episode": int(labs.matched_clinical_episode_id.isna().sum()),
        "raw_lab_records_linked_to_eligible_clinical_episode": int(clinical_matches.sum()),
        "lab_episode_result_conflicts": int(serology.selected_all.result_conflict.sum()),
        "lab_episode_unit_conflicts": int(serology.selected_all.unit_conflict.sum()),
        "pro_conflicts": len(pro_conflicts), "extended_invalid_values": len(invalid),
        "extended_conflicts": len(conflicts), "baseline_lab_true_flags": flags,
        **score_qc, **medication_qc,
    }
    return frames, qc


def run(ctx: PhaseContext) -> tuple[dict, list[Path]]:
    """Stage the compact Step 10 inputs and the full episode-key view."""
    member = pd.read_parquet(ctx.inputs["membership"])
    member = member.loc[member.selection_status.eq("comparator")].copy()
    frames, counts = clinical_inputs(ctx, member)
    episodes = frames["episodes"]
    evidence = episodes[KEYS].assign(
        eligible_clinical_episode=episodes.clinical_visit,
        reference_baseline=episodes.is_reference_baseline,
    )
    activity = frames["pop"][KEYS + ["essdai_total", "esspri_total"]]
    flags = frames["clinical_quality"]
    conflicts = flags[KEYS + [c for c in flags if c.endswith("_conflict")]]
    rows = coverage_rows(episodes, member, {
        "Clinical views": (evidence, True), "Observed ESSDAI and ESSPRI": (activity, False),
        "Clinical conflict flags": (conflicts, True),
    })
    pd.DataFrame(rows, columns=COVERAGE_COLUMNS).to_csv(ctx.staged(COVERAGE), index=False)
    for name, frame in frames.items():
        frame.to_parquet(ctx.staged(FEATURE_FILES[name]), index=False)
    return {"counts": counts, "baseline_provenance": REFERENCE, "pop_applicable": False}, [*FEATURE_FILES.values(), COVERAGE]
