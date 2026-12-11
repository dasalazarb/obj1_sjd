"""Synthetic comparator checks at the shared clinical and publication boundaries."""

from __future__ import annotations

from shutil import copyfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src._internal.comparators import clinical_features, integration, pipeline
from src._internal.comparators.artifacts import FEATURES, INTEGRATION, KEYS, PhaseContext
from src._internal.comparators.validation import validate_population, validate_share
from src._internal.semantic_harmonization.share_ids import make_subject_map


@pytest.fixture
def spines():
    date = pd.Timestamp("2022-01-01")
    ids = pd.Series(["cmp-test-a", "cmp-test-b"], dtype="string")
    eid = pd.Series(["episode-test-a", "episode-test-b"], dtype="string")
    source = pd.DataFrame({
        "patient_id": ids, "clinical_episode_id": eid, "clinical_anchor_date": [date, date],
        "episode_start_date": [date, date], "episode_end_date": [date, date],
        "clinical_visit": [True, False], "visit_type": ["clinical", "research"],
        "clinical_baseline_episode_id": [pd.NA, pd.NA], "clinical_baseline_date": [pd.NaT, pd.NaT],
        "is_clinical_baseline": [False, False],
        "reference_baseline_episode_id": pd.Series([eid[0], pd.NA], dtype="string"), "reference_baseline_date": [date, pd.NaT],
        "is_reference_baseline": [True, False], "ids__subject_number": ["SUB-A101", pd.NA],
        "ids__patient_record_number": ["991233", "991234"],
        "essdai__essdai_total_score": [4, pd.NA],
    })
    member = source[["patient_id", *clinical_features.BASELINE]].assign(
        cohort_group=["HV", "Other"], selection_status="comparator", clinical_episode_count=[1, 0],
        pop_applicable=False, baseline_provenance=clinical_features.REFERENCE,
    )
    history = source[KEYS].assign(protocols=["11D | 15D", "15D"])
    return source, history, member


def test_reference_and_missing_modalities_do_not_remove_patients(spines):
    source, history, member = spines
    episodes, clinical = clinical_features.prepare_spines(source, history, member)
    assert clinical.clinical_episode_id.tolist() == ["episode-test-a"]
    assert clinical.clinical_visit_number.tolist() == [1]
    assert clinical.clinical_baseline_episode_id.tolist() == ["episode-test-a"]
    assert clinical.source_clinical_baseline_episode_id.isna().all()
    assert len(episodes) == len(member) == 2

    observed, _ = clinical_features.observed_activity(clinical)
    assert observed.essdai_total.tolist() == [4.]
    assert observed.esspri_total.isna().all()
    assert observed.pop_status.isna().all()
    assert str(observed.pop_status.dtype) == "string"
    context = clinical[KEYS + [*clinical_features.BASELINE, "is_reference_baseline",
                               "baseline_provenance", "pop_applicable"]].assign(pop__status=observed.pop_status)
    validate_population(member, member, episodes, clinical, context)

    evidence = clinical[KEYS].assign(has_btris=False)
    rows = integration.coverage_rows(episodes, member, {"EHR": (evidence, True)}, include_pop=True)
    index = {(r["group"], r["protocol"], r["variable"]): r for r in rows}
    assert index["Other", "15D", "has_btris"]["patients"] == 1
    assert index["Other", "15D", "has_btris"]["observed"] == 0
    assert index["HV", "11D", "POP"]["observed"] is None
    assert index["HV", "15D", "POP"]["applicability"] == "not_applicable"


def test_duplicate_episode_keys_fail_before_join(spines):
    source, history, member = spines
    with pytest.raises(ValueError, match="duplicate episode keys"):
        clinical_features.prepare_spines(pd.concat([source, source]), history, member)


def test_shared_schema_lossless_cast_and_distinct_collections(tmp_path):
    sjd = tmp_path / INTEGRATION.parent / integration.MASTER
    sjd.parent.mkdir(parents=True)
    pq.write_table(pa.table({"count": pa.array([3], type=pa.int32())}), sjd)
    frame = pd.DataFrame({"count": [2], "comparator_column": ["test"]})
    table, audit = integration._harmonize_storage(frame, sjd)
    assert audit["status"] == "compatible"
    assert audit["comparator_only"] == ["comparator_column"]
    assert table.schema.field("count").type == pa.int32()
    with pytest.raises(ValueError, match="Incompatible shared Step 10"):
        integration._harmonize_storage(frame.assign(count=2.5), sjd)
    assert tmp_path / INTEGRATION / integration.MASTER != sjd


def test_share_withholds_missing_ids_and_checks_sjd_and_original_ids(spines):
    source, _, _ = spines
    sjd = pd.DataFrame({"patient_id": ["sjd-test"], "clinical_episode_id": ["sjd-episode"],
                        "ids__subject_number": ["SJ-2201"]})
    combined = pd.concat([source[KEYS + ["ids__subject_number"]], sjd], ignore_index=True)
    mapping, audit = make_subject_map(source, combined, withhold_missing=True)
    assert mapping == {"cmp-test-a": "SUB-A101"}
    assert audit["n_patients_withheld"] == 1
    export = pd.DataFrame({"patient_id": ["SUB-A101"], "lab__test__text": ["negative"]})
    sjd_export = pd.DataFrame({"patient_id": ["SJ-2201"]}, dtype="string")
    validate_share(export, mapping, source, source, sjd_export)
    with pytest.raises(ValueError, match="collides with the published SjD share"):
        validate_share(export, mapping, source, source, sjd_export.assign(patient_id="sub-a101"))
    with pytest.raises(ValueError, match="contains an original identifier"):
        validate_share(export.assign(lab__test__text="Result for cmp-test-a"), mapping, source, source, sjd_export)
    with pytest.raises(ValueError, match="shared by distinct patients"):
        make_subject_map(source, combined.assign(ids__subject_number=["SUB-A101", pd.NA, "sub-a101"]),
                         withhold_missing=True)


def test_stage_reuse_compares_content_and_only_its_dependencies(tmp_path, monkeypatch):
    obj1, temp = tmp_path / "obj1", tmp_path / "staged"
    ctx = PhaseContext(obj1, tmp_path / "eda", temp, "clinical_features", {}, {})
    data, code = tmp_path / "input", tmp_path / "producer"
    data.write_text("version one")
    code.write_text("producer")
    monkeypatch.setattr(pipeline, "_inputs", lambda _: ({"relevant": data}, {"feature": code}))
    relative = FEATURES / "test.parquet"

    def build(context):
        context.staged(relative).write_bytes(b"result")
        return {"counts": {"patients": 1}}, [relative]

    monkeypatch.setattr(clinical_features, "run", build)
    result = pipeline.run(ctx)
    assert result["status"] == "EXECUTED"
    for name in result["publish"]:
        destination = obj1 / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(temp / name, destination)
    (tmp_path / "other_phase.py").write_text("unrelated edit")
    assert pipeline.run(ctx)["status"] == "REUSED"
    data.write_text("version two")
    assert pipeline.run(ctx)["status"] == "EXECUTED"
    (obj1 / relative).write_bytes(b"tampered")
    data.write_text("version one")
    assert pipeline.run(ctx)["status"] == "EXECUTED"


def test_semantic_runtime_identity_ignores_lazy_finders_but_detects_package_changes(tmp_path, monkeypatch):
    import sys
    from src._internal.comparators import semantic_harmonization as semantic

    site = tmp_path / "site"
    metadata = site / "synthetic_package-1.0.dist-info" / "METADATA"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("Name: synthetic-package\nVersion: 1.0\n")
    monkeypatch.setattr(semantic, "_RUNTIME_PATHS", (str(site),))
    monkeypatch.setattr(semantic, "verify", lambda *a, **k: {"resources": {}})
    monkeypatch.setattr(semantic, "build_identity", lambda *a: {
        "source": "source-hash", "config": "config-hash",
        "resources": {"model": {"sha256": "model-hash"}},
        "dependencies": {"synthetic-package": "dynamic"},
        "execution_environment": {"container_sha256": "container-hash",
                                  "runtime_sha256": str(sys.path)},
    })
    _, before = semantic.semantic_identity(None, {})
    assert before["dependencies"]["synthetic-package"] == "1.0"

    # Lazy imports may add search paths, including duplicate paths.
    monkeypatch.setattr(sys, "path", [str(site), *sys.path, str(site)])
    _, after = semantic.semantic_identity(None, {})
    assert before == after
    assert semantic.digest(before) == semantic.digest(after)

    metadata.write_text("Name: synthetic-package\nVersion: 2.0\n")
    _, changed = semantic.semantic_identity(None, {})
    assert semantic.digest(before) != semantic.digest(changed)
    assert semantic.changed_identity_components(before, changed) == [
        "dependencies.synthetic-package", "execution_environment.runtime_sha256"]


def test_semantic_resource_change_blocks_staged_publication(tmp_path, monkeypatch):
    from src._internal.comparators import semantic_harmonization as semantic

    ctx = PhaseContext(tmp_path / "obj1", tmp_path / "eda", tmp_path / "work",
                       "semantic_harmonization", {}, {})
    source = tmp_path / "input"
    source.write_text("unchanged input")
    monkeypatch.setattr(pipeline, "_inputs", lambda _: ({"source": source}, {}))
    monkeypatch.setattr(semantic, "comparator_config", lambda _: {})
    identities = iter([{"resources": {"model": "before"}}, {"resources": {"model": "after"}}])
    monkeypatch.setattr(semantic, "semantic_identity", lambda *a: ({}, next(identities)))
    relative = INTEGRATION / "test.parquet"

    def build(context, *args):
        context.staged(relative).write_bytes(b"staged result")
        return {}, [relative]

    monkeypatch.setattr(semantic, "run", build)
    with pytest.raises(ValueError, match=r"Semantic identity changed.*resources\.model"):
        pipeline.run(ctx)
    assert not (ctx.root / relative).exists()
    assert not (ctx.work / ctx.manifest).exists()
