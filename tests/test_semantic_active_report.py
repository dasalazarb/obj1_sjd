"""Synthetic endpoint reconciliation and report-only regression."""
from pathlib import Path
import os
import shutil
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq

from src.semantic_harmonization import run_pipeline as pipeline
from src._internal.semantic_harmonization.active_report import OUTCOMES
from src._internal.semantic_harmonization.settings import pipeline_config, file_hash


def test_ordered_report_only(tmp_path):
    cfg = pipeline_config()
    analytic, qc = tmp_path / "analytic", tmp_path / "qc"
    analytic.mkdir()
    original_path = tmp_path / "step10.parquet"
    cfg["paths"].update(analytic=str(analytic), output=str(qc), report=str(tmp_path / "reports"),
                        integrated=str(original_path))
    original = pa.table({
        "patient_id": ["synthetic", "synthetic"],
        "clinical_episode_id": ["a", "b"],
        "lab__albumin__text": ["4.2", None],
        "lab__anti_sm__text": ["not done", "<5"],
        "lab__urine_color__text": ["yellow", "<script>bad</script>"],
        "sero__baseline_ana": [False, False],
    })
    wide = original.drop(["lab__albumin__text"])
    wide = wide.set_column(wide.schema.get_field_index("lab__anti_sm__text"),
                           "lab__anti_sm__text", pa.array(["", "<5"]))
    wide = wide.set_column(wide.schema.get_field_index("sero__baseline_ana"),
                           "sero__baseline_ana", pa.array([True, False]))
    target = analytic / pipeline.EFFECTIVE
    pq.write_table(original, original_path)
    pq.write_table(wide, target)
    share = analytic / "to_share.csv"
    share.write_text("unchanged fixture")
    before = {path: file_hash(path) for path in (target, original_path, share)}
    html = pipeline.report_active(cfg)
    assert before == {path: file_hash(path) for path in before}
    assert html.parent == tmp_path / "reports"
    text = html.read_text()
    ids = ("redundant", "literal", "nonresult", "hla", "narrative", "concise", "history", "baseline", "control")
    positions = [text.index("id='"+key+"'") for key in ids]
    assert positions == sorted(positions)
    assert "Outcome matrix" in text and "Paired distinct value counts" in text
    assert "&lt;script&gt;bad&lt;/script&gt;" in text and "<script>bad</script>" not in text
    audit = pq.read_table(qc / "effective_stage_value_audit.parquet").to_pylist()
    summary = pq.read_table(qc / "effective_stage_variable_summary.parquet").to_pylist()
    assert sum(row["occurrences"] for row in audit) == sum(sum(row[k] for k in OUTCOMES) for row in summary)
    assert any(row["stage"] == "nonresult" and row["outcome"] == "new_empty" for row in audit)
    assert any(row["stage"] == "redundant" and row["outcome"] == "removed" for row in audit)
    assert any(row["stage"] == "baseline" and row["outcome"] == "changed" for row in audit)
    assert not list(qc.glob("*/semantic_harmonization_final.html"))

    assert "data-pick-variable=" in text and "aria-sort='none'" in text
    assert "data-flow-stage=" in text and "class='variable-select'" in text
    browser_js = Path(__file__).with_name("semantic_active_report_browser.cjs")
    node = shutil.which("node")
    browser = shutil.which("chromium") or shutil.which("google-chrome")
    if node and browser and subprocess.run([node, "-p", "require.resolve('playwright')"],
                                          capture_output=True, cwd=browser_js.parent).returncode == 0:
        env = os.environ | {"XDG_CONFIG_HOME": str(tmp_path / "browser-config"),
                            "XDG_CACHE_HOME": str(tmp_path / "browser-cache")}
        checked = subprocess.run([node, str(browser_js), str(html), browser],
                                 env=env, capture_output=True, timeout=30, text=True)
        assert checked.returncode == 0, checked.stderr


def test_derived_recovery_counts_and_hla_evidence(monkeypatch):
    from src._internal.semantic_harmonization import derived_recovery_report as recovery
    from src._internal.semantic_harmonization.active_report import outcome, change_class
    import pandas as pd

    name = "sero__hla_a__patient_consensus_value"
    original = pa.table({"patient_id":["a","a","b","c"], "clinical_episode_id":["1","2","1","1"],
                         name:[None,None,"03,04",None]})
    wide = original.set_column(2,name,pa.array(["01,02","01,02",None,None]))
    monkeypatch.setattr(recovery,"hla_source_index",lambda cfg:{
        ("a","hla_a"):[(pd.Timestamp("2020-01-01"),"01, 02"),(pd.Timestamp("2021-01-01"),"01,02")],
        ("c","hla_a"):[(pd.Timestamp("2020-01-01"),"01,02"),(pd.Timestamp("2021-01-01"),"03,04")],
    })
    result = recovery.build_derived_tables(original,wide,{})
    row = result["effective_derived_recovery_summary"].to_pylist()[0]
    assert row["recovered_from_null"] == 2 and row["recovered_patients"] == 1
    assert row["invalidated_to_null"] == 1 and row["unchanged_missing"] == 1
    assert sum(row[k] for k in recovery.TRANSITIONS) == 4
    evidence = result["effective_hla_recovery_evidence"].to_pylist()
    assert any(r["evidence_status"] == "format_conflict_reproduced" and r["patients"] == 1 for r in evidence)
    assert any(r["evidence_status"] == "deterministic_conflict_remains" for r in evidence)
    pair = dict(variable=name,raw_json="null",effective_json='"01,02"',effective_origin="derived_recomputed")
    assert outcome(pair) == "new_value" and change_class(pair) == "derived_value_recovery"
    assert all("patient_id" not in t.column_names for t in result.values())
