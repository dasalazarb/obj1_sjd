"""Synthetic recovery of exact laboratory result pointers."""
from types import SimpleNamespace
import json

import pandas as pd
import pyarrow as pa
import pytest

from src._internal.semantic_harmonization.effective_values import EffectiveText, update_effective
from src._internal.semantic_harmonization.note_recovery import SelectedNotes, is_reference
from src._internal.semantic_harmonization.settings import pipeline_config


def test_pointers_are_not_results():
    for value in ("See note.", "SEE COMMENTS:", "See report", "Result transferred to another report"):
        assert is_reference(value)
    for value in ("See note: IgG lambda detected", "Negative", "<5", "Results transferred to another report; RF positive"):
        assert not is_reference(value)


def test_recover_original_pointer_from_exact_observation():
    cfg = pipeline_config()
    lab = "cbc_diff__macrocytosis_blood"
    variable = f"lab__{lab}__text"
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    source = pd.DataFrame({
        "patient_id": ["p1", "p1", "p2", "p1", "p1"],
        "matched_clinical_episode_id": ["a", "b", "a", "c", "c"],
        "lab_date": [dates[0], dates[0], dates[0], dates[2], dates[2]],
        "canonical_analyte": [lab]*5,
        "result_raw": ["See note"]*5, "result_text": ["See note"]*5,
        "result_valid_for_analysis": [True]*5, "episode_match_ambiguous": [False]*5,
        "observation_note": ["Macrocytosis: few", "Macrocytosis: many", "Macrocytosis: moderate", "few", "many"],
    })
    serology = SimpleNamespace(_normalize_patient_id=lambda s: s.astype("string"),
                              _add_lab_id=lambda f: f.assign(lab_id=f.canonical_analyte),
                              eligible_matched_labs=lambda f: f.result_valid_for_analysis & ~f.episode_match_ambiguous)
    notes = SelectedNotes(source, serology)
    original = pa.table({"patient_id":["p1"]*3, "clinical_episode_id":["a","b","c"],
                         variable:["See note"]*3})
    active = original.set_column(2, variable, pa.array(["", "See note", "See note"]))
    context = pd.DataFrame({"patient_id":["p1"]*3,"clinical_episode_id":["a","b","c"],
                            f"lab__{lab}__measurement_date":dates})
    calls = []
    def extract(rows):
        calls.extend(rows)
        return ["few"]*len(rows)
    audit = []
    result = update_effective(original, active, context, EffectiveText(cfg, extract),
                              selected_notes=notes, reference_audit=audit)
    assert result[variable].to_pylist() == ["few","",""]
    assert len(calls) == 1
    assert json.loads(calls[0]["context_json"])["observation_note"] == "Macrocytosis: few"
    assert [row[1] for row in audit] == ["exact_source_note","no_exact_source_match","ambiguous_source_match"]
    with pytest.raises(ValueError, match="Unresolved laboratory pointer"):
        update_effective(original, active, context, EffectiveText(cfg, lambda rows: ["See note"]*len(rows)),
                         selected_notes=notes)


def test_final_lowercase_preserves_clinical_notation_and_schema():
    from src._internal.semantic_harmonization.effective_values import lowercase_lab_results

    original = pa.table({
        "patient_id": ["PT-A", "PT-B", "PT-C", "PT-D"],
        "lab__urine_protein__text": ["Negative", "MODERATE", "", None],
        "lab__rheumatoid_factor__text": ["Less Than 10 IU/mL", "5 mM", None, "POSITIVE"],
        "lab__hla_a__text": ["A*02:01G", None, "", "A*03:01"],
        "lab__rheumatoid_factor__unit": ["IU/mL", "mM", None, None],
        "lab__rheumatoid_factor__value": [1., 2., None, 4.],
    })
    final = lowercase_lab_results(original)
    assert final.schema.equals(original.schema, check_metadata=True)
    assert final["lab__urine_protein__text"].to_pylist() == ["negative", "moderate", "", None]
    assert final["lab__rheumatoid_factor__text"].to_pylist() == ["less than 10 IU/mL", "5 mM", None, "positive"]
    for name in ("patient_id", "lab__hla_a__text", "lab__rheumatoid_factor__unit", "lab__rheumatoid_factor__value"):
        assert final[name].equals(original[name])
    assert lowercase_lab_results(final).equals(final)


def test_effective_rebases_on_current_step10_and_reuses_exact_inference():
    cfg = pipeline_config()
    name = "lab__custom__text"
    numeric = "lab__custom__value"
    narrative = "A lengthy clinical narrative requiring extraction. The result is positive."
    old = pa.table({"patient_id": ["p1", "p1"], "clinical_episode_id": ["a", "b"],
                    name: ["stale", "stale"], numeric: [1., 9.]})
    current = pa.table({"patient_id": ["p1", "p1", "p2"],
                        "clinical_episode_id": ["b", "c", "a"],
                        name: [narrative, None, narrative],
                        numeric: [42., None, 7.],
                        "lab__new__value": [3., 4., 5.]})
    dates = pd.to_datetime(["2020-01-01", "2020-02-01", "2020-01-01"])
    ctx = current.select(["patient_id", "clinical_episode_id"]).to_pandas()
    ctx["lab__custom__measurement_date"] = dates
    calls = []
    def extract(rows):
        calls.extend(rows)
        return ["positive"] * len(rows)
    cache = {}
    first = update_effective(current, old, ctx, EffectiveText(cfg, extract, inference_cache=cache))
    assert first[numeric].to_pylist() == [42., None, 7.]
    assert first["lab__new__value"].to_pylist() == [3., 4., 5.]
    assert first["clinical_episode_id"].to_pylist() == ["b", "c", "a"]
    assert first[name].to_pylist() == ["positive", None, "positive"]
    assert len(calls) == 1
    calls.clear()
    second = update_effective(current, first, ctx, EffectiveText(cfg, extract, inference_cache=cache))
    assert second.equals(first)
    assert not calls
    ctx.loc[0, "lab__custom__measurement_date"] = pd.Timestamp("2020-03-01")
    update_effective(current, first, ctx, EffectiveText(cfg, extract, inference_cache=cache))
    assert len(calls) == 1


def test_effective_rejects_mismatched_current_context():
    cfg = pipeline_config()
    current = pa.table({"patient_id": ["p1"], "clinical_episode_id": ["a"],
                        "lab__custom__value": [1.]})
    ctx = pd.DataFrame({"patient_id": ["p1"], "clinical_episode_id": ["wrong"]})
    with pytest.raises(ValueError, match="context keys"):
        update_effective(current, None, ctx, EffectiveText(cfg, lambda rows: []))


@pytest.mark.parametrize("raw,expected", [
    ("Trace(10-20mg/dL)", "trace(10-20mg/dL)"),
    ("Positive 5mM", "positive 5mM"),
    ("Less Than 10IU/mL", "less than 10IU/mL"),
    ("NORMAL", "normal"),
    ("Albumin 3g/dL", "albumin 3g/dL"),
    ("Trace(10-20mg/dl)", "trace(10-20mg/dl)"),
])
def test_lowercase_compact_units(raw, expected):
    from src._internal.semantic_harmonization.effective_values import lowercase_result_text
    assert lowercase_result_text(raw) == expected
