"""Use only synthetic artifacts, written with the official summary builders."""
import json
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pytest

from src._internal.reports.baseline import artifacts, registry as reg, summaries
from src.reports.baseline.app import ReportServer, parse_args
from src._internal.reports.baseline.filters import BadQuery, Selection


def write_fixture(root, linked=True, mixed_units=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    p = {key: root / filename for key, (_, filename) in artifacts.FILES.items()}
    for key, filename in {"baseline": "baseline.parquet", "provenance": "baseline.provenance.json",
                          "visit_sequence": "effective.parquet", "lab_rows": "lab.parquet",
                          "approval": "reviewed.json"}.items():
        p[key] = root / filename
    ids = [f"{i:04d}" for i in range(48)]
    i = np.arange(len(ids))
    df = pd.DataFrame({field: (i % 10).astype(float) for field in reg.FIELDS if reg.kind(field) == "numeric"})
    df["essdai_total"] = np.select([i % 4 == 0, i % 4 == 3], [i % 25 + 5, np.nan], default=i % 5)
    df["esspri_total"] = np.select([i % 4 == 1, i % 4 == 3], [i % 5 + 5, np.nan], default=i % 5)
    df["patient_id"] = ids
    df["clinical_episode_id"] = "01"
    df["clinical_baseline_episode_id"] = "01"
    df["clinical_anchor_date"] = df["clinical_baseline_date"] = pd.Timestamp("2013-04-13")
    df["is_clinical_baseline"] = df["clinical_visit"] = True
    df["integration_version"] = "fixture-v1"
    df["pop_status"] = [reg.baseline.POP_ORDER[k % 4] for k in i]
    df["age_at_baseline"] = 36 + (i * 11 % 57)
    df["age_at_diagnosis"] = df.age_at_baseline - 8
    df["sex"] = np.where(i % 5 == 0, "Male", "Female")
    df["race"] = [("Group alpha", "Group beta", "Unknown")[k % 3] for k in i]
    df["ethnicity"] = np.where(i % 3 == 0, "Category one", "Category two")
    df["sjogren_class_norm"] = np.where(i % 3 == 0, "Class A", "Class B")
    df["overlap_status"] = [("Glandular only", "Overlap", "Unclassifiable")[k % 3] for k in i]
    for field in reg.BINARY:
        df[field] = [("yes", "no", "positive", None, "not interpretable")[k % 5] for k in i]
    df["sf36_pcs"] = (i * 9 % 92).astype(float)
    df["sf36_pcs_valid"] = True
    df["sf36_scoring_valid"] = i % 3 != 0
    df.loc[1, "sf36_pcs"] = None
    df.loc[4, "esspri_fatigue"] = 12.
    df["baseline_private_note"] = "fixture-secret-note"
    df.to_parquet(p["baseline"], index=False)
    p["provenance"].write_text(json.dumps({"n_patients": len(df), "input_integration_version": ["fixture-v1"],
        "baseline_definition": "is_clinical_baseline == True", "run_date": "2026-12-01",
        "input_file": "/private/fixture-secret-path"}))
    overall, by_pop = reg.baseline.build_table1(df)
    for name, frame in {"overall": overall, "by_pop": by_pop, "availability": reg.baseline.variable_availability(df),
                        "structural": reg.baseline.structural_qc(df, df), "variable_qc": reg.baseline.variable_qc(df),
                        "dictionary": pd.DataFrame({"variable": list(df),
                            "include_in_table1": [col in reg.FIELDS for col in df],
                            "is_canonical": [col in reg.FIELDS for col in df]})}.items():
        frame.to_csv(p[name], index=False)

    rows = []
    for n, patient in enumerate([*ids[1:], "0099"]):
        for visit, days in enumerate([0, 181 + 50 * n, 731 + 91 * n][: 1 + n % 3], 1):
            rows.append({"patient_id": patient, "clinical_episode_id": f"{visit:02}",
                         "clinical_visit_number": visit, "clinical_visit": True,
                         "clinical_anchor_date": pd.Timestamp("2013-04-13") + pd.Timedelta(days=int(days)),
                         "clinical_baseline_date": pd.Timestamp("2013-04-13")})
    rows.append({**rows[0], "clinical_episode_id": "98", "clinical_visit_number": 4, "clinical_anchor_date": pd.NaT})
    rows.append({**rows[0], "clinical_episode_id": "99", "clinical_visit_number": 5,
                 "clinical_anchor_date": pd.Timestamp("2012-04-13")})
    spine = pd.DataFrame(rows)
    spine.to_parquet(p["visit_sequence"], index=False)
    episodes, audit = reg.followup.prepare_longitudinal_clinical_episodes(spine)
    metrics = reg.followup.build_patient_followup_metrics(episodes)
    gaps = reg.followup.build_intervisit_gaps(episodes)
    follow = reg.followup.build_followup_summary(metrics, gaps)[0]
    retention = reg.followup.build_retention_table({"Overall": metrics})
    for key, frame in {"episode_audit": audit, "metrics": metrics, "gaps": gaps,
                       "followup_summary": follow, "retention": retention}.items():
        frame.to_csv(p[key], index=False)

    laboratory = []
    for row in rows[:-2]:
        patient = int(row["patient_id"])
        visit = row["clinical_visit_number"]
        for lab_no, (lab, unit) in enumerate([("anti_ro_ssa", None), ("complement_c4", "mg/dL"), ("igg", "mg/dL"),
                                               ("rheumatoid_factor", "IU/mL"), ("wbc", "10^3/uL")]):
            status = ("documented_nonnumeric" if lab_no == 0 else
                      ("not_measured" if patient % 9 == 0 else "censored_numeric" if patient % 11 == 0 else
                       "noncomparable_or_conflict" if patient % 13 == 0 else "valid_numeric"))
            laboratory.append({**row, "lab_id": lab, "class_group": "ABC"[patient % 3],
                               "value_status": status, "plot_value": float(4 * lab_no + patient % 11 + visit) if status == "valid_numeric" else np.nan,
                               "plot_unit": ("g/L" if mixed_units and patient == 4 and lab == "igg" else unit),
                               "display_label": {"anti_ro_ssa": "Anti-Ro/SSA", "wbc": "WBC",
                                   "igg": "IgG", "rheumatoid_factor": "Rheumatoid factor"}.get(lab, "Complement C4"),
                               "raw_selected_value": ("Positive elevated" if patient % 2 else "Positive equivocal")
                               if lab_no == 0 else pd.NA})
    lab_rows = pd.DataFrame(laboratory)
    lab_rows.to_parquet(p["lab_rows"], index=False)
    reg.labs.summarize_observed_by_group_visit(lab_rows, reps=20, seed=31).to_csv(p["lab_numeric"], index=False)
    reg.labs.summarize_categorical_by_group_visit(lab_rows).to_csv(p["lab_category"], index=False)
    pd.DataFrame({"lab_id": lab_rows.lab_id.unique(), "png_path": "/private/fixture-secret-path"}).to_csv(
        p["lab_manifest"], index=False)
    if linked:
        p["approval"].write_text(json.dumps({"schema": 1, "source_version": "synthetic-v1",
            "key_namespace": "canonical-patient-id", "linked_modules": ["followup", "lab"],
            "sha256": artifacts.fingerprints(p)}))
    return p


@pytest.fixture
def sources(tmp_path):
    return write_fixture(tmp_path)


def slot(chart, field=None, mode=None):
    return {"id": chart, "chart": chart, **({"field": field} if field else {}), **({"mode": mode} if mode else {})}


def pred(scope, field, op, **values):
    return summaries.predicate(scope, field, op, **values)


def test_source_reconciliation_and_native_profiles(sources):
    before = artifacts.fingerprints(sources)
    catalog = artifacts.Catalog(sources)
    release, state, message = catalog.snapshot()
    assert state == "ready", message
    assert release.availability == {"followup": "ready", "lab": "ready", "timeline": "ready"}
    selection = Selection(release, {})
    for view in ["overall", "by_pop", "followup"]:
        output = summaries.table(release, selection, view)
        expected = artifacts.csv(sources["followup_summary" if view == "followup" else view], text=True)
        pd.testing.assert_frame_equal(pd.DataFrame([r["cells"] for r in output["rows"]]), expected)
    result = summaries.query(release, {"slots": [slot("retention"), slot("timeline"),
        slot("lab_numeric", "complement_c4"), slot("lab_category", "anti_ro_ssa")]})
    retention, timeline, numeric, category = result["plots"]
    expected = pd.read_csv(sources["retention"])
    assert [p["event"] for p in retention["data"]] == expected.n_retained.tolist()
    assert all(p["denominator"] == 48 for p in retention["data"])
    assert sum(p["value"] for p in timeline["data"]) == release.follow[0].n_dated_clinical_episodes.sum()
    assert timeline["coverage"]["missing"] == 1
    assert summaries.describe(release.frame.iloc[[4]], "esspri_fatigue")["median"] == 12
    assert summaries.describe(release.frame.iloc[[4]], "esspri_fatigue")["sd"] is None
    assert any(row["check"] == "range violation" for row in release.qc)
    expected = pd.read_csv(sources["lab_numeric"]).query("lab_id == 'complement_c4'")
    assert numeric["unit"] == "mg/dL"
    np.testing.assert_allclose([item["value"] for item in numeric["data"]], expected["mean"])
    np.testing.assert_allclose([item["high"] for item in numeric["data"]], expected.ci95_high)
    assert {p["label"] for p in category["data"]} == {"Positive elevated", "Positive equivocal"}
    assert artifacts.fingerprints(sources) == before


def test_linked_filters_and_temporal_selection(sources):
    release = artifacts.load(sources)
    pop2 = pred("baseline", "pop_status", "in", values=["Pop2"])
    igg_slot = slot("lab_numeric", "igg")
    result = summaries.query(release, {"filters": [pop2],
        "slots": [slot("activity", "esspri_fatigue"), slot("pro", "sf36_pcs"), igg_slot]})
    fatigue, sf36, igg = result["plots"]
    assert result["n_selected"] == 12
    assert fatigue["coverage"]["valid"] == 12
    assert sf36["coverage"]["observed"] == 11 and sf36["coverage"]["invalid"] == 4
    assert igg["scope"] == "matched_baseline_subset" and igg["n_selected"] == 12
    assert all(mark["low"] is None and mark["high"] is None for mark in igg["data"])
    retained = pred("followup", "followup_days", "gte", value=730)
    outcome = summaries.query(release, {"filters": [retained], "slots": [slot("coverage"), slot("retention")]})
    expected = release.frame.patient_id.isin(release.follow[0].loc[release.follow[0].followup_days.ge(730), "patient_id"])
    assert outcome["n_selected"] == expected.sum()
    assert outcome["baseline"]["n_unmatched"] == 1 and outcome["baseline"]["historical"]
    lab = pred("lab", "anti_ro_ssa", "lab_category", group="A", visit=1, value="Positive elevated")
    output = summaries.query(release, {"filters": [lab], "slots": [slot("serology"), slot("crosswalk")]})
    assert output["n_selected"] > 0 and output["baseline"]["historical"]
    assert output["plots"][1]["matched_baseline"] == output["n_selected"]
    second = pred("lab", "complement_c4", "lab_visit", group="A", visit=2)
    all_visit_1 = pred("lab", "anti_ro_ssa", "lab_visit", group="A", visit=1)
    assert not Selection(release, {"filters": [all_visit_1, second]}).ids["lab"]
    assert Selection(release, {"filters": [all_visit_1, second], "lab_join": "any_episode"}).ids["lab"]


def test_filters_denominators_and_empty_cohorts(sources):
    release = artifacts.load(sources)
    frame = release.frame
    pops = pred("baseline", "pop_status", "in", values=["Pop1", "Pop3"])
    antibody = next(iter(reg.BINARY))
    positive = pred("baseline", antibody, "in", values=["Positive"])
    result = summaries.query(release, {"filters": [pops, positive],
        "slots": [slot("population"), slot("joint"), slot("serology", antibody), slot("demographics", "age_at_baseline", "Histogram")]})
    expected = frame.loc[frame.pop_status.isin(["Pop1", "Pop3"]) & frame[antibody].isin(["yes", "positive"])]
    assert result["n_selected"] == len(expected)
    assert result["plots"][1]["coverage"]["valid"] == expected[["essdai_total", "esspri_total"]].dropna().shape[0]
    assert result["plots"][2]["coverage"]["observed"] == len(expected)
    histogram = result["plots"][3]
    assert sum(item["value"] for item in histogram["data"]) == len(expected)
    assert sum(item["reference"] for item in histogram["data"]) == len(frame)
    # Union of rectangles avoids creating unintended cross-pairs.
    rectangle = pred("baseline", "essdai_esspri", "rectangles", boxes=[
        [[0, 5, False], [5, 12, False]], [[5, 40, False], [0, 5, False]]])
    selected, _ = Selection(release, {"filters": [rectangle]}).for_scope("baseline")
    direct = frame.loc[(frame.essdai_total.lt(5) & frame.esspri_total.ge(5)) |
                       (frame.essdai_total.ge(5) & frame.esspri_total.lt(5))]
    assert set(selected.patient_id) == set(direct.patient_id)
    none = pred("baseline", "age_at_baseline", "range", bounds=[-5, -1, False])
    selection = Selection(release, {"filters": [none]})
    selected, _ = selection.for_scope("baseline")
    assert summaries.describe(selected, "age_at_baseline")["sd"] is None
    assert summaries.ratio(0, 0) is None
    rows = summaries.table(release, selection, "overall")["rows"]
    assert rows[0]["cells"]["Summary"] == "0"
    assert next(row for row in rows if row["field"] == antibody)["cells"]["Summary"] == "NA"


def test_unreviewed_independence_and_mixed_units(tmp_path):
    release = artifacts.load(write_fixture(tmp_path, linked=False, mixed_units=True))
    pop = pred("baseline", "pop_status", "in", values=["Pop2"])
    result = summaries.query(release, {"filters": [pop],
        "slots": [slot("retention"), slot("lab_numeric", "igg"), slot("crosswalk")]})
    assert result["plots"][0]["independent"] and result["plots"][0]["n_selected"] == 48
    assert all(plot["status"] == "unavailable" for plot in result["plots"][1:])
    assert "units" in result["plots"][1]["reason"]
    with pytest.raises(BadQuery):
        Selection(release, {"filters": [pop, pred("followup", "followup_days", "gte", value=730)]})


@pytest.mark.parametrize("problem", ["duplicate", "null", "no_flag", "wrong_flag", "provenance", "wrong_table"])
def test_structural_failures_keep_last_valid_snapshot(sources, problem):
    catalog = artifacts.Catalog(sources)
    original, state, message = catalog.snapshot()
    assert state == "ready", message
    path = sources["baseline"]
    df = pd.read_parquet(path)
    if problem == "duplicate":
        pd.concat([df, df.iloc[:1]], ignore_index=True).to_parquet(path, index=False)
    elif problem == "null":
        df.loc[0, "patient_id"] = None
        df.to_parquet(path, index=False)
    elif problem == "no_flag":
        df.drop(columns="is_clinical_baseline").to_parquet(path, index=False)
    elif problem == "wrong_flag":
        df.loc[0, "is_clinical_baseline"] = False
        df.to_parquet(path, index=False)
    elif problem == "provenance":
        text = json.loads(sources["provenance"].read_text())
        text["n_patients"] += 1
        sources["provenance"].write_text(json.dumps(text))
    else:
        path = sources["overall"]
        path.write_text(path.read_text().replace("; n=48", "; n=49", 1))
    previous, state, _ = catalog.refresh()
    assert state == "stale" and original is previous
    assert artifacts.Catalog(sources).snapshot()[1] == "blocked"


def test_missing_optional_and_changed_approval(sources):
    sources["approval"].unlink()
    sources["lab_category"].unlink()
    release = artifacts.load(sources)
    assert release.follow and release.lab is None
    assert "--make-longitudinal-plots" in release.availability["lab"]
    assert not release.linked
    sources["approval"].write_text('{"schema":1,"key_namespace":"canonical-patient-id","source_version":"v1","linked_modules":[],"sha256":{}}')
    release = artifacts.load(sources)
    assert not release.linked and "artifact hashes" in release.linkage


def test_linked_refresh_rejects_changed_source_bytes(sources):
    catalog = artifacts.Catalog(sources)
    original = catalog.snapshot()[0]
    path = sources["lab_manifest"]
    path.write_text(path.read_text().replace("/private/fixture-secret-path", "/private/revised-path"))
    release, state, message = catalog.refresh()
    assert release is original and state == "stale"
    assert "artifact hashes" in message


def test_file_changes_while_reading(sources, monkeypatch):
    original = artifacts.load_baseline

    def change_after_read(paths, hashes):
        result = original(paths, hashes)
        paths["provenance"].write_text(paths["provenance"].read_text() + "\n")
        return result

    sources["approval"].unlink()
    monkeypatch.setattr(artifacts, "load_baseline", change_after_read)
    with pytest.raises(artifacts.InvalidRelease, match="changed during validation"):
        artifacts.load(sources)


@pytest.fixture
def service(sources):
    with ReportServer(("127.0.0.1", 0), artifacts.Catalog(sources)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def test_http_privacy_limits_release_and_export(service):
    manifest = json.load(urlopen(service + "/api/manifest"))
    headers = {"Content-Type": "application/json", "X-Report-CSRF": manifest["csrf"]}

    def post(route, data, extra=None):
        body = json.dumps({"release": manifest["release"], **data}).encode()
        return urlopen(Request(service + "/api/" + route, data=body, headers={**headers, **(extra or {})}))

    assert "fixture-secret" not in json.dumps(manifest)
    with urlopen(service) as page:
        assert b"fixture-secret" not in page.read() and page.headers["Cache-Control"] == "no-store"
    with post("query", {"slots": [slot("timeline"), slot("lab_numeric", "wbc")], "revision": 4}) as result:
        text = result.read().decode()
        assert all(word not in text for word in ["patient_id", "clinical_episode_id", "2013-04-13", "fixture-secret"])
        assert json.loads(text)["request_revision"] == 4
    for route, data, code in [
        ("query", {"slots": [dict(slot("coverage"), id=str(i)) for i in range(11)]}, 400),
        ("query", {"slots": [slot("population")], "filters": [pred("baseline", "patient_id", "in", values=["0001"])]}, 400),
        ("query", {"slots": [slot("population")], "release": "old"}, 409),
        ("export", {"view": "../../data/raw"}, 400)]:
        with pytest.raises(HTTPError) as error:
            post(route, data)
        assert error.value.code == code
    for extra in [{"Origin": "https://elsewhere.invalid"}, {"X-Report-CSRF": "wrong"}, {"Host": "elsewhere.invalid"}]:
        with pytest.raises(HTTPError, match="403"):
            post("table", {}, extra)
    with pytest.raises(HTTPError, match="404"):
        urlopen(service + "/baseline.parquet")
    filters = [pred("baseline", "pop_status", "in", values=["Pop2"])]
    result = json.load(post("table", {"view": "overall", "filters": filters}))
    exported = post("export", {"view": "overall", "filters": filters}).read().decode()
    assert result["title"] == "Filtered descriptive summary"
    assert "N patients,12,0,12" in exported


def test_default_paths():
    sources = artifacts.paths(parse_args([]))
    assert sources["baseline"].name == "11_integrated_baseline_patient_level.parquet"
    assert sources["provenance"] == sources["baseline"].with_suffix(".provenance.json")
