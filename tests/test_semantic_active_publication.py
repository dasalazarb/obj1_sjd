"""Regression tests for the canonical Effective publication."""
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import common
from src._internal.semantic_harmonization import active_publication
from src.semantic_harmonization import run_pipeline as pipeline
from src.semantic_harmonization import study_input


def test_canonical_resolver_ignores_newer_historical_runs(tmp_path):
    base = tmp_path / "semantic_harmonization"
    historical = base / ("a" * 64) / common._EFFECTIVE_FILENAME
    historical.parent.mkdir(parents=True)
    historical.touch()
    canonical = base / common._EFFECTIVE_FILENAME
    assert common.resolve_effective_longitudinal_input(base / "*" / canonical.name) == canonical
    assert common.resolve_effective_longitudinal_input(canonical) == canonical
    assert common.step10_sidecar_base(canonical) == tmp_path / common.INTEGRATED_LONGITUDINAL_PARQUET.relative_to(common.ANALYTIC_DATA_DIR)


def test_operational_studies_ignore_legacy_selection(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Historical selection must not redirect operational studies")

    monkeypatch.setattr(study_input, "selection_id", forbidden)
    assert study_input.active_study_input() is None


def test_promote_existing_exports_share_from_effective(tmp_path, monkeypatch):
    base = tmp_path / "semantic_harmonization"
    qc = tmp_path / "qc"
    run_id = "a" * 64
    historical = base / run_id / common._EFFECTIVE_FILENAME
    historical.parent.mkdir(parents=True)
    original_path = tmp_path / "original.parquet"
    original = pa.table({
        "patient_id": ["private-1", "private-1"],
        "clinical_episode_id": ["private-a", "private-b"],
        "clinical_visit_number": [1, 2],
        "clinical_anchor_date": pd.to_datetime(["2020-01-01", "2020-01-11"]),
        "lab__test__text": ["old", "old"],
    })
    wide = original.set_column(original.schema.get_field_index("lab__test__text"),
                               "lab__test__text", pa.array(["negative", "positive"]))
    pq.write_table(original, original_path)
    pq.write_table(wide, historical)
    spine = tmp_path / "spine.parquet"
    pq.write_table(original.select(["patient_id", "clinical_episode_id"]).append_column(
        "ids__subject_number", pa.array(["2440", "PATH2440"])), spine)
    cfg = {"paths": {"analytic": str(base), "output": str(qc), "integrated": str(original_path),
                     "share_spine": str(spine)}}
    monkeypatch.setattr(active_publication, "_active_review", lambda *args: {})
    monkeypatch.setattr(active_publication, "_write_active_html", lambda path, *args: path.write_text("fixture"))
    canonical = pipeline.promote_existing(cfg, run_id)
    assert canonical == base / common._EFFECTIVE_FILENAME
    assert pq.read_table(canonical).equals(wide)
    assert pq.read_table(historical).equals(wide)
    share = pd.read_csv(base / "to_share.csv")
    assert share.patient_id.tolist() == ["PATH2440", "PATH2440"]
    assert "ids__subject_number" not in share
    assert share.lab__test__text.tolist() == ["negative", "positive"]
    assert "clinical_episode_id" not in share
    dates = pd.to_datetime(share.clinical_anchor_date)
    assert (dates.iloc[1] - dates.iloc[0]).days == 10
    assert dates.iloc[0].year >= 2119
    audit = json.loads((qc / "10_to_share_privacy_audit.json").read_text())
    assert audit["status"] == "PSEUDONYMIZED_REVIEW_ONLY_NOT_ANONYMIZED"
    assert (base / canonical.with_suffix(".csv").name).is_file()
    assert not (qc / run_id).exists()
    with pytest.raises(FileExistsError):
        pipeline.promote_existing(cfg, run_id)


def test_subject_number_selection_and_share_only(tmp_path):
    from src._internal.semantic_harmonization.share_ids import make_subject_map
    from src._internal.semantic_harmonization.settings import file_hash

    spine = pd.DataFrame({"patient_id":["a","a","b","b","c","d","e"],
                          "clinical_episode_id":["1","2","1","2","1","1","1"],
                          "ids__subject_number":["2440","PATH2440",None,"  ","0007","PROVISIONAL1","ZZ"]})
    analytic = spine.drop(columns="ids__subject_number")
    mapping, counts = make_subject_map(analytic, spine)
    assert mapping == {"a":"PATH2440","b":"PROVISIONAL2","c":"0007","d":"PROVISIONAL1","e":"ZZ"}
    assert counts["n_patients_with_provisional_id"] == 1
    assert counts["n_patients_with_multiple_subject_numbers"] == 1
    assert make_subject_map(analytic.iloc[::-1], spine.iloc[::-1])[0] == mapping
    conflict = spine.copy()
    conflict.loc[conflict.patient_id.eq("e"),"ids__subject_number"] = "PATH2440"
    with pytest.raises(ValueError, match="shared by distinct patients"):
        make_subject_map(analytic, conflict)
    base, qc = tmp_path / "semantic", tmp_path / "qc"
    base.mkdir()
    target, source = base / common._EFFECTIVE_FILENAME, tmp_path / "spine.parquet"
    analytic.to_parquet(target, index=False)
    spine.to_parquet(source, index=False)
    before = file_hash(target)
    cfg = {"paths":{"analytic":str(base),"output":str(qc),"share_spine":str(source)}}
    share = pd.read_csv(pipeline.share_active(cfg),dtype={"patient_id":"string"})
    assert share.patient_id.tolist() == [mapping[x] for x in analytic.patient_id]
    assert file_hash(target) == before
    audit = json.loads((qc / "10_to_share_privacy_audit.json").read_text())
    assert audit["n_patients_with_provisional_id"] == 1
    assert "PATH2440" not in json.dumps(audit)


def test_compound_subject_numbers_and_unsupported_fallback():
    from src._internal.semantic_harmonization.share_ids import make_subject_map, subject_numbers

    for value in ("2440 | PATH2440", "2440;PATH2440", "2440, PATH2440",
                  "2440/PATH2440", "2440 / PATH2440", "2440\nPATH2440"):
        assert subject_numbers(value) == (("2440", "PATH2440"), "compound")
    assert subject_numbers("PATH 2440") == (("PATH 2440",), "single")
    assert subject_numbers("0007") == (("0007",), "single")
    assert subject_numbers(2440.0) == (("2440",), "single")
    assert subject_numbers("n/a") == ((), "missing")
    for value in ("=1+1", "result moved to another location", "2440 | unexpected prose"):
        assert subject_numbers(value) == ((), "unsupported")
    spine = pd.DataFrame({"patient_id":["a","a","b","c"],
                          "clinical_episode_id":["1","2","1","1"],
                          "ids__subject_number":["2440 | PATH2440","unrecognized prose","=1+1","0007"]})
    analytic = spine.drop(columns="ids__subject_number")
    mapping, qc = make_subject_map(analytic, spine)
    assert mapping == {"a":"PATH2440","b":"PROVISIONAL1","c":"0007"}
    assert qc["n_subject_cells_with_compound_ids"] == 1
    assert qc["n_unsupported_subject_cells"] == 2
    assert qc["n_provisional_patients_with_unsupported_subject_cells"] == 1
    assert "unrecognized prose" not in json.dumps(qc)
    spine.loc[spine.patient_id.eq("c"), "ids__subject_number"] = "123 | PATH2440"
    with pytest.raises(ValueError, match="shared by distinct patients"):
        make_subject_map(analytic, spine)
