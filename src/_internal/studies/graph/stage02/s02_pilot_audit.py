"""Read-only Full inputs, historical replay and post-freeze Graph03 descriptions."""

import json
from dataclasses import replace
from importlib import import_module
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.metrics.pairwise import nan_euclidean_distances

from src.studies.graph._baseline_preparation import FORBIDDEN, _flag
from src.studies.graph._pipeline import digest, load_pipeline

from .s02_contracts import NODE_FILES, resolve_sources, safe_artifact, validate_release
from .s02_demography_ablation import exclude_demography
from .s02_pilot_topology import availability_auc
from .s02_reconstruction_data import encode_completed, fingerprint
from .s02_reconstruction_run import MANIFEST, PARQUETS, TABLES

scaling = import_module("src.studies.graph.02_graph_observed_scaling")
support = scaling.support
require = support.require
CANDIDATE = "fca9485757c3f64ff4570f1c"
FOCAL = ("cube11_cluster0", "cube15_cluster0")


class FullRelease(support.Release):
    """Use the shared checksum reader without importing Screen identity pins."""

    def __init__(self, path):
        if not (path / support.GRAPH03_MANIFEST).is_file():
            raise ValueError("MISSING_FULL_RELEASE")
        self.path = path
        self.compatibility, _ = validate_release(path)
        self.verified, self.unhashed = set(), set()
        self.hashes = self.compatibility["node_release"]["sha256_by_artifact"].copy()
        self.hashes[MANIFEST] = self.compatibility["reconstruction_v2"]["sha256"]
        self.manifest = self.read(MANIFEST)
        m = self.manifest
        require(
            m["profile"] == "full"
            and m["stage"] == "release"
            and m["pipeline_complete"]
            and m["scientific_status"] == "EXPLORATORY"
            and self.compatibility["node_release"]["profile"] == "full"
            and m["n_patients"] == self.compatibility["n_patients"],
            "INVALID_FULL_RELEASE",
        )
        self.hashes.update(m["sha256_by_artifact"])
        self.effective = resolve_sources(load_pipeline())["integrated"]
        require(
            digest(self.effective)
            == m["source_input_hash"]
            == m["source_input_sha256"]["integrated"]
            == self.compatibility["source_inputs"]["integrated"]["sha256"],
            "EFFECTIVE_HASH_MISMATCH",
        )

    def read(self, name, **options):
        safe_artifact(self.path, name)
        result = super().read(name, **options)
        require(name in self.verified, "UNVERIFIED_FULL_INPUT")
        return result


def verify_cohort(ids, manifest, row):
    require(
        len(ids) == len(set(ids)) == row.n_eligible == manifest["n_patients"]
        and fingerprint(list(ids)) == manifest["cohort_id"] == row.cohort_id,
        "FULL_COHORT_MISMATCH",
    )


def selected(frame):
    return frame.loc[frame.scenario_id.eq(CANDIDATE)]


def clinical_pilot_panel(frozen):
    """Apply the approved demographic exclusion to the actual Full COMMON panel.

    The original ablation counts belong to a historical NATIVE panel. Keep
    its approved source identities and lineage checks, not its old counts.
    """
    plan = json.loads(scaling.ABLATION.read_text())["ablation"]
    meta = frozen.bundle.metadata
    excluded = meta.index[meta.domain.eq(plan["exclude_domain"])]
    expected = set(plan["exclude_sources"]) & set(meta.index)
    require(set(excluded) == expected, "UNEXPECTED_DEMOGRAPHIC_SOURCES")
    scoped = dict(
        plan,
        exclude_sources=sorted(expected),
        retained_source_constructs=len(meta) - len(expected),
    )
    clinical = exclude_demography(frozen, scoped)
    require(
        len(clinical.bundle.metadata) >= 2
        and clinical.bundle.values.index.equals(frozen.bundle.values.index),
        "INVALID_CLINICAL_PILOT_PANEL",
    )
    return clinical, sorted(expected)


def preflight(path):
    release = FullRelease(path)
    m = release.manifest
    attempts = release.read(TABLES["attempts"])
    candidate = attempts.loc[attempts.experiment_id.eq(CANDIDATE)]
    require(
        len(candidate) == 1 and CANDIDATE in release.compatibility["node_release"]["scenario_ids"],
        "MISSING_OR_AMBIGUOUS_FULL_CANDIDATE",
    )
    row = candidate.iloc[0]
    require(
        (row.kind, row.representation, row.method, row.panel, row.draw, row.status)
        == ("values", "R0", "I0", "COMMON", 0, "PASS")
        and row.feature_set_id == m["feature_set_id"],
        "FULL_CANDIDATE_CONTRACT_MISMATCH",
    )
    require(
        fingerprint(
            m["run_id"],
            m["cohort_id"],
            "values",
            {"representation": "R0", "method": "I0", "panel": "COMMON", "draw": 0},
            row.feature_set_id,
        )[:24]
        == CANDIDATE,
        "CANDIDATE_FINGERPRINT_MISMATCH",
    )
    features = release.read(TABLES["features"], dtype={"levels": "string", "encoded": "string"})
    panel = features.loc[features.panel.eq("COMMON")].set_index("feature")
    panel = panel.loc[_flag(panel.eligible, "COMMON eligible")].sort_index()
    encoded = [name for entry in panel.encoded for name in entry.split("|")]
    require(
        panel.index.is_unique
        and panel.feature_set_id.eq(row.feature_set_id).all()
        and len(set(encoded)) == len(encoded)
        and len(panel) > 1
        and not any(FORBIDDEN.search(k) for k in [*panel.index, *encoded]),
        "INVALID_COMMON_PANEL",
    )
    mask = release.read(PARQUETS["observed"])
    mask = mask.loc[mask.feature.isin(panel.index)]
    matrices = [
        mask.pivot(index="patient_id", columns="feature", values=k)
        for k in ("observed", "applicability", "collection_opportunity", "missing_reason")
    ]
    obs = support.Observation(features, {}, *matrices)
    require(
        obs.observed.shape == (m["n_patients"], len(panel)) and obs.observed.notna().all().all(),
        "INCOMPLETE_COMMON_MASK",
    )
    _, selection = support.baseline_reassignment(release, obs.observed.index)
    ref = SimpleNamespace(row=row)
    log = support.Results()
    frozen = support.frozen_panel(release, obs, ref, panel, encoded, selection, log)
    # Retain current I2 clinical bounds even when they were absent in Screen.
    metadata = frozen.bundle.metadata.copy()
    for key in ("valid_lower", "valid_upper"):
        if key in panel:
            metadata[key] = panel[key]
    require(metadata.construct.notna().all(), "MISSING_CONSTRUCT_LINEAGE")
    frozen = replace(frozen, bundle=replace(frozen.bundle, metadata=metadata))
    ids = frozen.bundle.values.index
    verify_cohort(ids, m, row)
    geometry = selected(release.read(NODE_FILES["geometry"]))
    comparison = release.read(NODE_FILES["comparison"])
    require(len(geometry) == len(selected(comparison)) == 1, "AMBIGUOUS_FROZEN_GEOMETRY")
    geometry = geometry.iloc[0]
    method = selected(comparison).iloc[0]
    require(
        list(geometry.patient_order) == list(ids)
        and method.n_processed == len(ids)
        and set(json.loads(method.source_columns)) == set(panel.index)
        and method.cluster_space == "PCA"
        and np.isclose(geometry.epsilon, method.epsilon)
        and json.loads(geometry.mapper) == frozen.config["mapper"],
        "CANDIDATE_GEOMETRY_MISMATCH",
    )
    lens = support.reference_lens(release, ref, ids)
    imputer, space, _, _ = support.replay(frozen, ref, lens, log)
    with np.load(BytesIO(geometry.arrays), allow_pickle=False) as arrays:
        require(
            np.allclose(arrays["lens"], lens.loc[ids])
            and np.allclose(arrays["distance"], space.distance, rtol=support.RTOL, atol=support.ATOL),
            "FROZEN_DISTANCE_OR_LENS_MISMATCH",
        )
    completion = imputer.transform(frozen.bundle)
    membership = selected(release.read(NODE_FILES["membership"]))
    membership = membership.loc[_flag(membership.retained, "retained")]
    require(
        set(membership.patient_id) <= set(ids)
        and membership.patient_id.nunique() == method.n_covered
        and membership.clinical_episode_id.astype(str)
        .eq(membership.patient_id.map(selection).astype(str))
        .all(),
        "NODE_COHORT_MISMATCH",
    )
    nodes = {name: set(ids.get_indexer(group.patient_id)) for name, group in membership.groupby("node_id")}
    edges = selected(release.read(NODE_FILES["edges"]))
    edges = {tuple(sorted((r.node_a, r.node_b))): r.n_shared for r in edges.itertuples()}
    require(
        len(nodes) == method.n_nodes
        and len(edges) == method.n_edges
        and all(len(nodes[a] & nodes[b]) == n for (a, b), n in edges.items()),
        "FROZEN_NERVE_MISMATCH",
    )
    require(
        not membership.duplicated(["node_id", "patient_id"]).any()
        and all(len(group) >= frozen.config["mapper"]["minimum_node_support"] for group in nodes.values()),
        "INVALID_NODE_SUPPORT",
    )
    sha = digest(path / MANIFEST)
    diagnosis = compatible_diagnosis(sha, panel.index)
    info = audit_geometry(frozen, space, completion, nodes, edges, diagnosis)
    info["scaling_source"] = "verified_diagnosis" if diagnosis is not None else "full_replay"
    info.update(
        candidate=CANDIDATE,
        manifest_sha256=sha,
        effective_sha256=m["source_input_hash"],
        cohort_id=m["cohort_id"],
        feature_set_id=row.feature_set_id,
        sources=list(panel.index),
        constructs=metadata.construct.nunique(),
        encoded=encoded,
        mapper=frozen.config["mapper"],
        seed=m["seed"],
        experiment_seed=row.seed,
        n=len(ids),
        cluster_space=method.cluster_space,
        coverage=method.coverage,
        fragmentation=method.fragmentation,
        epsilon=geometry.epsilon,
        historical_pcs=space.cluster.shape[1],
    )
    neighbors = comparison.loc[
        comparison.representation.eq("R0")
        & comparison.imputation.eq("I0")
        & comparison.analysis_role.isin(["values", "parameter"])
    ]
    info["neighbors"] = neighbors[
        ["scenario_id", "panel", "parameters", "epsilon", "n_nodes", "n_edges", "coverage", "fragmentation"]
    ].to_dict("records")
    correction = info["scaling"]["n_material"] > 0 or info["iqr_collapsed"] > 0
    info["paired_scaling"] = "observed" if correction else "historical"
    # Preserve the historical replay and audit above, but use one clinical
    # panel for every pilot representation, including the encoder.
    clinical, excluded = clinical_pilot_panel(frozen)
    info["pilot_panel"] = {
        "policy": "COMMON_WITH_APPROVED_DEMOGRAPHY_EXCLUDED",
        "excluded_sources": excluded,
        "n_source_before": len(frozen.bundle.metadata),
        "n_source_after": len(clinical.bundle.metadata),
        "n_encoded_after": len(clinical.encoded),
        "feature_set_id": fingerprint(clinical.bundle.metadata.to_dict("index")),
    }
    if not correction:
        return release, clinical, info, None
    review = scaling.load_review(scaling.DEFAULT_REVIEW)
    require(review["domain_gate"]["approved"], "SCALER_REVIEW_REQUIRED")
    return release, clinical, info, {
        k: v for k, v in review["sources"].items() if k in clinical.bundle.metadata.index
    }


def compatible_diagnosis(manifest_sha, sources):
    folder = scaling.OUTPUT
    descriptor = folder / scaling.MANIFEST
    csv = folder / scaling.diagnosis.CSV
    if not descriptor.is_file() or not csv.is_file():
        return None
    try:
        manifest = json.loads(descriptor.read_text())
        if (
            manifest["source_release_sha256"] == manifest_sha
            and manifest["source_experiment"] == CANDIDATE
            and manifest["status"] == "PASS"
            and manifest["artifact_sha256"][csv.name] == digest(csv)
        ):
            frame = pd.read_csv(csv)
            if set(frame.loc[frame.row_type.eq("source"), "source"]) == set(sources):
                return frame
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return None
    return None


def audit_geometry(panel, space, completion, nodes, edges, diagnosis=None):
    bundle = panel.bundle
    fractions = bundle.observed.mean(axis=1).to_numpy()
    if diagnosis is None:
        diagnosis = scaling.diagnosis.audit_panel(
            bundle,
            completion,
            panel.encoded,
            space.legacy_rep.fitted_blocks,
            allow_unknown=panel.protocol.settings["allow_unknown"],
        )
    sources = diagnosis.loc[diagnosis.row_type.eq("source")]
    observed = encode_completed(bundle, bundle.values, panel.encoded)
    filled = encode_completed(bundle, completion.values, panel.encoded)
    medians = observed.median()
    before_mass = observed.eq(medians).sum().sum() / observed.count().sum()
    after_mass = filled.eq(medians).to_numpy().mean()
    # RMS-equivalent distances on shared axes vs completed, in identical
    # historical units and with the exact fitted family/construct weights.
    complete = space.legacy_rep.pca_input(filled)
    raw = complete.where(observed.notna())
    upper = np.triu_indices(len(raw), 1)
    before = nan_euclidean_distances(raw)[upper]
    valid = np.isfinite(before)
    after = pdist(complete)[valid]
    lens_radius = np.linalg.norm(space.lens - space.lens.mean(0), axis=1)
    auc = {k: availability_auc(fractions, nodes[k]) for k in FOCAL if k in nodes}
    alert = any(v["auc"] is not None and v["auc"] >= 0.70 for v in auc.values())
    sufficient = (
        len(auc) == 2
        and all(v["auc"] is not None for v in auc.values())
        and valid.any()
        and np.ptp(fractions) > 0
        and np.ptp(lens_radius) > 0
    )
    contraction = bool(
        valid.any() and np.median(after) < np.median(before[valid]) and after_mass > before_mass
    )
    label = (
        "INCONCLUSIVE"
        if not sufficient
        else "ARTIFACT_SUSPECTED"
        if alert and contraction
        else "BASELINE_NO_ARTIFACT_DETECTED"
    )
    domains = {
        k: {"observed": int(bundle.observed[g].sum().sum()), "cells": len(g) * len(raw)}
        for k, g in bundle.metadata.groupby("domain").groups.items()
    }
    return {
        "baseline": label,
        "focal": auc,
        "alert": alert,
        "contraction": contraction,
        "focal_edge": FOCAL in edges,
        "shared": edges.get(FOCAL, 0),
        "domains": domains,
        "distance_pairs": len(after),
        "median_distance_before": np.median(before[valid]) if valid.any() else None,
        "median_distance_after": np.median(after) if valid.any() else None,
        "median_mass_before": before_mass,
        "median_mass_after": after_mass,
        "lens_radius_q10_q50_q90": np.quantile(lens_radius, [0.1, 0.5, 0.9]).tolist(),
        "lens_central_fraction": float(np.mean(lens_radius <= 0.1 * lens_radius.max())),
        "scaling": scaling.diagnosis.universe_summary(diagnosis),
        "iqr_collapsed": int(sources.scale_status.eq("COLLAPSED_AFTER_IMPUTATION").sum()),
    }


def describe(release, panel, groups):
    """Only frozen candidates may trigger temporal support checks."""
    import pyarrow.parquet as pq

    from ..stage03.s03_episode_audit import resolve_endpoint_episodes
    from ..stage03.s03_episode_followup import episode_observations
    from ..stage03.s03_topology import SUMMARY, clinical_snapshot, profile_engine
    from ..stage03.s03_topology_context import clinical_roles
    from .s02_contracts import CURRENT_ARTIFACTS

    validation = load_pipeline()["validation"]
    dai, pri, pop = "essdai__total", "esspri__total", validation["pop_column"]
    # Explicit descriptive Pop request. No changes to Graph03's analysis settings.
    endpoint_listed = dai in validation["longitudinal_endpoints"]
    validation = dict(validation, compare_populations=True, longitudinal_endpoints=[])
    policy = validation["temporal_resolution"]["endpoint_policies"].get(dai, {})
    wanted = {
        "patient_id",
        "clinical_episode_id",
        "clinical_anchor_date",
        "clinical_visit",
        "is_clinical_baseline",
        dai,
        pri,
        pop,
        policy.get("date_field"),
        *policy.get("episode_key_fields", []),
        *policy.get("provenance_fields", []),
    }
    wanted.update(s + t for s in (dai, pri, pop) for t in ("__measurement_date", "_measurement_date"))
    require(digest(release.effective) == release.manifest["source_input_hash"], "EFFECTIVE_CHANGED")
    master = pd.read_parquet(
        release.effective, columns=[k for k in pq.read_schema(release.effective).names if k in wanted]
    )
    keys = ["patient_id", "clinical_episode_id"]
    master[keys] = master[keys].astype("string")
    base = release.read(
        CURRENT_ARTIFACTS["baseline_raw"],
        dtype={"clinical_episode_id": "string"},
        usecols=[*keys, "clinical_anchor_date"],
    )
    require(list(base.patient_id) == list(panel.bundle.values.index), "CLINICAL_COHORT_MISMATCH")
    checks = base.merge(master[keys + ["clinical_anchor_date"]], on=keys, validate="one_to_one")
    require(
        len(checks) == len(base)
        and pd.to_datetime(checks.clinical_anchor_date_x, utc=True).equals(
            pd.to_datetime(checks.clinical_anchor_date_y, utc=True)
        ),
        "CLINICAL_INDEX_MISMATCH",
    )
    snap = clinical_snapshot(master, base, validation).reindex(columns=[dai, pri, pop])
    snap[pop] = snap[pop].where(snap[pop].isin(["Pop1", "Pop2", "Pop3"]))
    frames = {
        "baseline_raw": base.join(panel.bundle.values, on="patient_id"),
        "clinical_registry": panel.registry,
        "feature_sets": release.read(CURRENT_ARTIFACTS["feature_sets"]),
        "clinical_snapshot": snap,
        "not_applicable": {
            s: set(col.index[col.eq("NOT_APPLICABLE")]) for s, col in panel.bundle.applicability.items()
        },
    }
    summarize, columns = profile_engine(frames, {}, validation)
    roles = clinical_roles(
        {"source_columns": json.dumps(list(panel.bundle.values)), "experiment_family": "clinical_values"},
        pd.DataFrame(),
        columns.sources,
        columns.paths,
        validation,
    )
    profiles, temporal = [], []
    cohort = set(base.patient_id)

    def add(group, ids):
        for context, stats in zip(columns(roles), summarize(ids), strict=True):
            _, name, domain, _, role, level, stat = context
            profiles.append(
                dict(
                    group=group,
                    source=name,
                    domain=domain,
                    role=role,
                    level=level,
                    statistic=stat,
                    **dict(zip(SUMMARY, stats, strict=True)),
                )
            )

    add("COMMON", cohort)
    if groups:
        resolved = resolve_endpoint_episodes(master, base, dai, validation)
        episodes, _ = episode_observations(master.drop(columns=[pri], errors="ignore"), base, validation)
        visits = episodes.loc[episodes.endpoint.eq(dai) & episodes.day_from_index.gt(0)]
        for (rep, config), candidates in groups.items():
            for name, indices in candidates.items():
                group = f"{rep}/{config}/{name}"
                ids = set(base.patient_id.iloc[sorted(indices)])
                add(group, ids)
                add(group + "/outside", cohort - ids)
                contrasts = {}
                for endpoint in (dai, pri):
                    inside = snap.loc[sorted(ids), endpoint].dropna()
                    outside = snap.loc[sorted(cohort - ids), endpoint].dropna()
                    contrasts[endpoint + "_median_delta"] = (
                        inside.median() - outside.median() if min(len(inside), len(outside)) >= 5 else None
                    )
                baseline = snap.loc[sorted(ids), dai].dropna()
                post = visits.loc[visits.patient_id.isin(baseline.index)]
                risk = baseline[baseline.lt(5)].index
                tracked = post.loc[post.patient_id.isin(risk)]
                first = tracked.loc[tracked.value.ge(5)].groupby("patient_id").day_from_index.min()
                last = tracked.groupby("patient_id").day_from_index.max()
                authorized = (
                    endpoint_listed
                    and resolved.status == "RECONCILED"
                    and validation["independent_anchors"]
                    and roles[dai]["tier"] == "N3_CANDIDATE"
                )
                followup = post.groupby("patient_id").day_from_index
                temporal.append(
                    dict(
                        **contrasts,
                        group=group,
                        endpoint=dai,
                        role=roles[dai]["role"],
                        authorization=authorized,
                        temporal_review=resolved.date_review,
                        n_baseline=len(baseline),
                        n_followed=post.patient_id.nunique(),
                        n_below_5=len(risk),
                        n_at_risk_followed=len(last),
                        n_first_ge5=len(first),
                        n_censored=len(last) - len(first),
                        n_no_followup=len(risk) - len(last),
                        median_last_day=last.median(),
                        median_day_first_ge5=first.median(),
                        median_first_followup_day=followup.min().median(),
                        n_repeated_followup=int(followup.size().gt(1).sum()),
                        sufficient_at_risk=len(last) >= validation["minimum_model_patients"],
                        sufficient_events=len(first) >= validation["minimum_rare_event_count"],
                        minimum_model_patients=validation["minimum_model_patients"],
                        sufficient_followed=post.patient_id.nunique() >= validation["minimum_model_patients"],
                        fixed_window="NO_APPROVED_FIXED_WINDOW",
                        model="NOT_ESTIMABLE",
                        reason=resolved.reason or "NO_PILOT_SPECIFIC_MODEL_APPROVAL",
                    )
                )
    return profiles, temporal
