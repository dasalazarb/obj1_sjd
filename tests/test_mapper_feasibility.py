"""Pilot gates and synthetic execution, without a historical study run."""

import json
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src._internal.studies.graph.stage02 import s02_pilot_audit as audit
from src._internal.studies.graph.stage02 import s02_pilot_topology as topo
from src._internal.studies.graph.stage02.s02_reconstruction_data import (
    fingerprint,
    make_bundle,
)
from src._internal.studies.graph.stage02.s02_reconstruction_run import load_protocol
from src.studies.graph._pipeline import digest, load_pipeline

pilot = import_module("src.studies.graph.02_graph_mapper_feasibility")


@pytest.fixture
def panel():
    rng = np.random.default_rng(37)
    values = pd.DataFrame(
        rng.normal(size=(50, 8)),
        columns=list("abcdefgh"),
        index=pd.Index([f"subject_{i}" for i in range(50)], name="patient_id"),
    )
    values["h"] = (values.a > 0).astype(float)
    values.iloc[::4, 1] = np.nan
    values.iloc[::3, 2] = np.nan
    meta = pd.DataFrame(
        [
            {
                "kind": "binary" if name == "h" else "continuous",
                "levels": (0.0, 1.0) if name == "h" else (),
                "encoded": (name,),
                "encoding": (),
                "construct": name,
                "family": "LAB",
                "domain": "IMMUNOLOGY",
                "role": "discovery_candidate",
                "units": "unit",
                "subdomain": "synthetic",
            }
            for name in values
        ],
        index=values.columns,
    )
    registry = pd.DataFrame(
        [
            {
                "feature": name,
                "source_column": name,
                "family": "LAB",
                "technical_family": "LAB",
                "clinical_domain": row.domain,
                "subdomain": "synthetic",
                "derivation_group": name,
                "role": row.role,
                "threshold": 0.3,
                "category": None,
                "unit": "unit",
                "encoding": row.kind,
            }
            for name, row in meta.iterrows()
        ]
    )
    return audit.support.FrozenPanel(
        make_bundle(values, meta),
        list(values),
        registry,
        dict.fromkeys(values, "LAB"),
        load_pipeline()["sensitivity"],
        load_protocol(profile="full"),
    )


def test_pilot_panel_excludes_approved_demography_without_changing_patients(panel):
    source = "demo__age_at_baseline"
    values = panel.bundle.values.assign(**{source: np.arange(len(panel.bundle.values), dtype=float)})
    meta = panel.bundle.metadata.copy()
    meta.loc[source] = dict(meta.loc["a"], encoded=(source,), construct=source,
                            family="CLINICAL", domain="DEMOGRAPHY", subdomain="demography")
    registry = panel.registry.copy()
    row = dict(registry.iloc[0], feature=source, source_column=source, family="CLINICAL",
               technical_family="CLINICAL", clinical_domain="DEMOGRAPHY",
               derivation_group=source, subdomain="demography")
    registry = pd.concat([registry, pd.DataFrame([row])], ignore_index=True)
    families = {r.feature: audit.support.legacy.family_name(r.family) for r in registry.itertuples()}
    frozen = replace(panel, bundle=make_bundle(values, meta), encoded=list(values),
                     registry=registry, families=families)
    clinical, excluded = audit.clinical_pilot_panel(frozen)
    assert excluded == [source]
    assert clinical.encoded == panel.encoded
    assert source not in clinical.registry.feature.tolist()
    pd.testing.assert_frame_equal(clinical.bundle.values, panel.bundle.values)
    pd.testing.assert_frame_equal(clinical.bundle.observed, panel.bundle.observed)
    topo.ObservedScaler.fit(clinical.bundle, panel.protocol.settings, {})


def test_encoder_metrics_are_visible(capsys):
    pilot.print_encoder_metrics(dict(
        status="FAIL", seeds=[dict(mae_i0=.7, mae_e2=.8, accuracy_i0=.8, accuracy_e2=.7)],
        mean_gain=-.14, mean_accuracy_drop=.10, mean_coverage=1.0,
        k5_jaccard=.3, mean_r2=.5,
    ))
    output = capsys.readouterr().out
    assert "MAE I0" in output and "0.7000" in output
    assert "Availability R2" in output and "< 0.25" in output
    assert "Encoder: FAIL" in output


def test_permutations_preserve_mask_blocks_and_marginals(panel):
    bundle = panel.bundle
    for block in (False, True):
        if block:
            meta = bundle.metadata.copy()
            meta.at["h", "construct"] = "a"
            bundle = replace(bundle, metadata=meta)
        null = topo.permute(bundle, 123)
        pd.testing.assert_frame_equal(null.observed, bundle.observed)
        for name in bundle.values:
            assert sorted(null.values[name].dropna()) == sorted(bundle.values[name].dropna())
        assert not null.values.a.equals(bundle.values.a)
        assert (null.values.a.gt(0) == null.values.h).all() == block
        pd.testing.assert_frame_equal(null.values, topo.permute(bundle, 123).values)


def test_encoder_hides_targets_and_excludes_natural_missingness(panel):
    torch = pytest.importorskip("torch")
    from src._internal.studies.graph.stage02 import s02_pilot_encoder as enc

    torch.set_num_threads(1)
    codec = enc.Codec(panel.bundle)
    net = enc.Encoder(codec).eval()
    x, visible = codec.tensors(panel.bundle, "cpu")
    hidden = torch.zeros_like(visible)
    hidden[0, 0] = hidden[1, -1] = True
    inp = visible & ~hidden
    z, preds = net(x, inp)
    other_z, other_preds = net(x.masked_fill(~inp, 999), inp)
    assert torch.equal(z, other_z) and torch.equal(preds, other_preds)
    assert torch.equal(
        net.loss(x, visible, hidden), net.loss(x.masked_fill(~visible, 99), visible, hidden | ~visible)
    )
    with pytest.raises(ValueError, match="NO_OBSERVED_TARGETS"):
        net.loss(x, visible, ~visible)
    net.loss(x, visible, hidden).backward()
    result = enc.gate(panel.bundle, panel.protocol.settings, panel.protocol.seed)
    assert result["seeds"][0]["categorical"] == 2
    assert len(result["seeds"]) == 5
    assert result["split"] == [30, 10, 10]
    assert len({r["paired"] for r in result["seeds"]}) == 1


def test_recovery_requires_distinct_endpoints_and_shared_support():
    nodes = {"a": {1, 2, 3, 4}, "b": {3, 4, 5, 6}}
    base = (nodes, {("a", "b")}, {})
    sample = set(range(1, 7))
    settings = {"match_jaccard": 0.5, "minimum_match_patients": 3}
    assert dict(topo.matches(base, base, sample, settings))[("a", "b")] == 1
    merged = ({"x": sample}, set(), {})
    assert dict(topo.matches(base, merged, sample, settings))[("a", "b")] == 0
    assert ("a", "b") not in dict(topo.matches(base, base, {1, 2, 5, 6}, settings))
    assert topo.pilot_gate(topo.summarize([1, 0.8, 0.8, 0.8, 0.4], 5), 0.75) == "PASS"
    assert topo.pilot_gate(topo.summarize([1, 0.8, 0.8, 0.8, 0.4], 5), 0.8) == "FAIL"
    assert topo.pilot_gate(topo.summarize([1, 0.9, 0.7, 0.4, 0.4], 5), 0.1) == "FAIL"
    assert topo.pilot_gate(topo.summarize([1] * 4, 4), 0.5) == "INCONCLUSIVE"
    assert topo.pilot_gate(topo.summarize([1] * 3, 5), 0.5) == "INCONCLUSIVE"
    assert topo.pilot_gate(topo.summarize([1] * 5, 5), None) == "INCONCLUSIVE"


def test_null_requires_all_permutations_and_successes():
    rows = [
        {
            "permutation": p,
            "kind": "node",
            "method": "classic_bootstrap",
            "stratum": "le10",
            "success": 5,
            "evaluable": 4,
            "mean": p / 10.0,
        }
        for p in range(1, 6)
    ]
    assert topo.null_maxima(rows[:-1], set()) == {}
    assert topo.null_maxima(rows, {"classic_bootstrap"}) == {}
    assert list(topo.null_maxima([*rows, dict(rows[0], mean=0.9)], set()).values()) == [0.9]


def test_cohort_preflight_requires_exact_identity_and_order():
    m = {"n_patients": 2, "cohort_id": fingerprint(["a", "b"])}
    row = SimpleNamespace(n_eligible=2, cohort_id=m["cohort_id"])
    audit.verify_cohort(["a", "b"], m, row)
    for mismatch in [["a", "a"], ["b", "a"], ["a", "c"]]:
        with pytest.raises(ValueError, match="COHORT_MISMATCH"):
            audit.verify_cohort(mismatch, m, row)


def test_synthetic_mapper_all_nulls_and_bootstraps(panel):
    a, b = list(topo.plan(50, 37)), list(topo.plan(50, 37))
    assert len(a) == 10 and all(np.array_equal(x[-1], y[-1]) for x, y in zip(a, b))
    log, comparisons = [], []
    results, groups = topo.evaluate(panel, "E0", {}, None, log, comparisons, "ARTIFACT_SUSPECTED")
    assert len(log) == 6 * 11 * 3
    assert len(results) == 3 and not groups and all(r["status"] == "CONTROL_ONLY" for r in results)
    assert all(r["n"] < 50 for r in log if r["method"] == "classic_bootstrap")
    assert {r["permutation"] for r in comparisons} == set(range(6))
    assert all(len(r["hausdorff"]) == 5 for r in log)


def test_missing_release_atomic_and_no_overwrite(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    sentinel = release / "02_graph_baseline_raw.csv"
    sentinel.write_text("untouched")
    cfg = {"_reconstruction": SimpleNamespace(profile="pilot")}
    result = pilot.run(cfg, release_path=release, output=tmp_path / "outputs")
    assert result["decision"] == "INCONCLUSIVE" and sentinel.read_text() == "untouched"
    assert len(pd.read_csv(next(tmp_path.rglob("summary.csv")))) == 9
    assert "MISSING_FULL_RELEASE" in next(tmp_path.rglob("index.html")).read_text()
    with pytest.raises(ValueError, match="OVERLAPS_RELEASE"):
        pilot.run(cfg, release_path=release, output=release)


def test_clinical_profiles_after_freeze(tmp_path, panel):
    ids = panel.bundle.values.index
    base = pd.DataFrame(
        {"patient_id": ids, "clinical_episode_id": ids + "b", "clinical_anchor_date": "2023-01-01"}
    )
    master = base.assign(essdai__total=3.0, esspri__total=4.0, pop__status="Pop1", clinical_visit=True)
    later = master.assign(clinical_episode_id=ids + "f", clinical_anchor_date="2024-01-01", essdai__total=5.0)
    path = tmp_path / "test.parquet"
    pd.concat([master, later]).to_parquet(path, index=False)
    release = SimpleNamespace(
        effective=path,
        manifest={"source_input_hash": digest(path)},
        read=lambda name, **kwargs: base if "baseline" in name else panel.registry,
    )
    profiles, temporal = audit.describe(release, panel, {("E1", "central"): {"node": set(range(10))}})
    assert {"N1", "N2"} <= {r["role"] for r in profiles}
    assert temporal[0]["n_first_ge5"] == 10 and not temporal[0]["authorization"]
    assert "subject_" not in json.dumps(profiles, default=str)


def test_verified_common_replay_and_effective_hash(panel, tmp_path, monkeypatch):
    """Small frozen artifacts, independent of Screen counts and unverified diagnoses."""
    from src._internal.studies.graph.stage02 import s02_contracts as contracts
    from src._internal.studies.graph.stage02.s02_reconstruction_data import child_seed
    from src._internal.studies.graph.stage02.s02_reconstruction_run import (
        ReconstructionStudy,
    )
    from src._internal.studies.graph.stage02.s02_topology import packed

    cfg = load_pipeline()
    panel.config["random_seed"] = seed = panel.protocol.seed
    bundle = panel.bundle
    fid = ReconstructionStudy.feature_id(bundle)
    ids = bundle.values.index
    ep = ids + "b"
    cohort = fingerprint(ids.tolist())
    key = child_seed(seed, "values", fid, "I0", 0, "")
    _, space = audit.support.fit_r0(panel, bundle, key, retain_transform=True)
    sid = fingerprint(
        "synthetic",
        cohort,
        "values",
        {"representation": "R0", "method": "I0", "panel": "COMMON", "draw": 0},
        fid,
    )[:24]
    monkeypatch.setattr(audit, "CANDIDATE", sid)
    attempts = pd.DataFrame(
        [
            {
                "experiment_id": sid,
                "kind": "values",
                "representation": "R0",
                "method": "I0",
                "panel": "COMMON",
                "draw": 0,
                "status": "PASS",
                "feature_set_id": fid,
                "cohort_id": cohort,
                "n_eligible": len(ids),
                "seed": key,
            }
        ]
    )
    features = bundle.metadata.assign(
        panel="COMMON",
        eligible=True,
        feature_set_id=fid,
        feature=bundle.values.columns,
        encoded=bundle.values.columns,
        levels=[pd.NA] * 7 + ["0.0|1.0"],
    )
    mask = pd.DataFrame(
        [
            {
                "patient_id": pid,
                "feature": name,
                "observed": bundle.observed.at[pid, name],
                "applicability": "APPLICABLE",
                "collection_opportunity": True,
                "missing_reason": bundle.reasons.at[pid, name],
            }
            for pid in ids
            for name in bundle.values
        ]
    )
    selection = pd.DataFrame(
        {
            "patient_id": ids,
            "eligible": True,
            "baseline_reassigned": False,
            "original_baseline_episode_id": ep,
            "selected_baseline_episode_id": ep,
        }
    )
    comparison = pd.DataFrame(
        [
            {
                "scenario_id": sid,
                "representation": "R0",
                "imputation": "I0",
                "panel": "COMMON",
                "n_processed": 50,
                "source_columns": json.dumps(list(bundle.values)),
                "cluster_space": "PCA",
                "epsilon": 0.5,
                "analysis_role": "values",
                "parameters": "{}",
                "n_nodes": 2,
                "n_edges": 1,
                "coverage": 0.6,
                "n_covered": 30,
                "fragmentation": 0.5,
            }
        ]
    )
    lens = pd.DataFrame(
        {"patient_id": ids, "experiment_id": sid, "lens_1": space.lens[:, 0], "lens_2": space.lens[:, 1]}
    )
    geometry = pd.DataFrame(
        [
            {
                "scenario_id": sid,
                "patient_order": ids.tolist(),
                "epsilon": 0.5,
                "mapper": json.dumps(panel.config["mapper"]),
                "arrays": packed(lens=space.lens, distance=space.distance),
            }
        ]
    )
    members = pd.DataFrame(
        [
            {
                "patient_id": ids[i],
                "clinical_episode_id": ep[i],
                "node_id": node,
                "scenario_id": sid,
                "retained": True,
            }
            for node, start in zip(audit.FOCAL, [0, 10])
            for i in range(start, start + 20)
        ]
    )
    edges = pd.DataFrame(
        [{"scenario_id": sid, "node_a": audit.FOCAL[0], "node_b": audit.FOCAL[1], "n_shared": 10}]
    )
    artifacts = {
        audit.TABLES["attempts"]: attempts,
        audit.TABLES["features"]: features,
        audit.PARQUETS["observed"]: mask,
        "02_baseline_selection.csv": selection,
        "02_graph_clinical_domain_registry.csv": panel.registry,
        "02_graph_baseline_raw.csv": bundle.values.assign(clinical_episode_id=ep).reset_index(),
        audit.NODE_FILES["comparison"]: comparison,
        audit.NODE_FILES["geometry"]: geometry,
        audit.PARQUETS["lens"]: lens,
        audit.NODE_FILES["membership"]: members,
        audit.NODE_FILES["edges"]: edges,
    }
    for name, frame in artifacts.items():
        if name.endswith(".csv"):
            frame.to_csv(tmp_path / name, index=False)
        else:
            frame.to_parquet(tmp_path / name, index=False)
    effective = tmp_path / "effective.parquet"
    lens.to_parquet(effective)
    sha = digest(effective)
    m = {
        "run_id": "synthetic",
        "profile": "full",
        "stage": "release",
        "pipeline_complete": True,
        "scientific_status": "EXPLORATORY",
        "seed": seed,
        "feature_set_id": fid,
        "cohort_id": cohort,
        "config_sha256": panel.protocol.sha256,
        "n_patients": 50,
        "source_input_hash": sha,
        "source_input_sha256": {"integrated": sha},
        "sha256_by_artifact": {name: digest(tmp_path / name) for name in artifacts},
    }
    (tmp_path / audit.MANIFEST).write_text(json.dumps(m))
    companion = {
        "n_patients": 50,
        "config_sha256": cfg["_config_sha256"],
        "source_inputs": {"integrated": {"sha256": sha}},
        "node_release": {"sha256_by_artifact": {}, "scenario_ids": [sid], "profile": "full"},
        "reconstruction_v2": {"sha256": digest(tmp_path / audit.MANIFEST)},
    }
    (tmp_path / contracts.MANIFEST).write_text(json.dumps(companion))
    monkeypatch.setattr(audit, "validate_release", lambda path: (companion, path))
    monkeypatch.setattr(audit, "resolve_sources", lambda cfg: {"integrated": effective})
    _, frozen, info, _ = audit.preflight(tmp_path)
    assert info["focal_edge"] and info["shared"] == 10
    assert info["constructs"] == 8 and info["focal"][audit.FOCAL[0]]["n_out"] == 30
    assert frozen.bundle.values.index.tolist() == ids.tolist()
    effective.write_bytes(b"changed")
    with pytest.raises(ValueError, match="EFFECTIVE_HASH_MISMATCH"):
        audit.preflight(tmp_path)


@pytest.mark.parametrize("connected,expected", [(True, "GO_TOPOLOGY"), (False, "GO_LOCAL")])
def test_two_pilot_nodes_and_endpoint_evidence(panel, monkeypatch, connected, expected):
    def scenario(panel, rep, reviews, epochs, permutation, audit_rows):
        nodes = {"a": set(range(20)), "b": set(range(10, 30))}
        edges = {("a", "b")} if connected else set()
        ref, rows = {}, []
        for config in topo.CONFIGS:
            ref[config] = (nodes, edges, {"configuration": config, "coverage": 0.6, "fragmentation": 0.5})
            for name, size in [("a", 20), ("b", 20), ("a|b", 10)]:
                for method in topo.METHODS:
                    rows.append(
                        dict(
                            configuration=config,
                            permutation=permutation,
                            item=name,
                            kind="edge" if "|" in name else "node",
                            method=method,
                            stratum=topo.node_size_stratum(size),
                            **topo.summarize([0.6 if permutation else 0.86] * 5, 5),
                        )
                    )
        return ref, rows, set()

    monkeypatch.setattr(topo, "experiment", scenario)
    rows, groups = topo.evaluate(panel, "E1", {}, None, [], [], "ARTIFACT_SUSPECTED")
    assert pilot.decision(rows) == expected and len(groups) == 3
    assert all(row["pilot_coverage"] == 0.6 for row in rows)
