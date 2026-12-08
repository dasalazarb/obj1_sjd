import pyarrow as pa
import pytest

from src._internal.semantic_harmonization.manual_corrections import apply_corrections


def fixture():
    return pa.table({
        "patient_id": ["example", "example"],
        "clinical_episode_id": ["a", "b"],
        "clinical_visit_number": [1, 2],
        "spine__interval_name": ["Baseline", "Follow-up"],
        "essdai__total": [3, 2],
        "esspri__total": [7., 2.],
        "pop__status": ["Pop2", "Pop3"],
        "pro__sf36_pcs": [40., 42.],
    })


def edit(name, value, **kw):
    return dict(patient_id="example", clinical_visit_number=1,
                spine__interval_name="Baseline", variable_to_fix=name,
                correct_value=value, **kw)


def test_batch_reclassifies_and_preserves_contract():
    original = fixture()
    edits = [edit("essdai__total", 12), edit("esspri__total", 4.5),
             edit("pro__sf36_pcs", None)]
    result, audit = apply_corrections(original, edits)
    assert result.schema.equals(original.schema, check_metadata=True)
    assert result["pop__status"].to_pylist() == ["Pop1", "Pop3"]
    assert result["pro__sf36_pcs"].to_pylist() == [None, 42.]
    assert audit["status"].to_pylist() == ["APPLIED"] * 3 + ["RECOMPUTED"]
    again, audit = apply_corrections(result, edits)
    assert again.equals(result)
    assert set(audit["status"].to_pylist()) == {"UNCHANGED"}
    assert original["essdai__total"].to_pylist() == [3, 2]


@pytest.mark.parametrize("bad", [
    edit("essdai__total", 1.5), edit("esspri__total", 11),
    edit("patient_id", "other"), edit("missing__column", 1),
    edit("pro__sf36_pcs", "42"),
    dict(edit("essdai__total", 2), clinical_visit_number=99),
])
def test_invalid_batch_does_not_modify_original(bad):
    original = fixture()
    with pytest.raises(ValueError):
        apply_corrections(original, [edit("essdai__total", 12), bad])
    assert original.equals(fixture())


def test_null_and_duplicate_selectors():
    original = fixture()
    result, _ = apply_corrections(original, [edit("essdai__total", None)])
    assert result["pop__status"][0].as_py() == "Unclassifiable"
    with pytest.raises(ValueError):
        apply_corrections(original, [edit("essdai__total", 2), edit("essdai__total", 3)])
    with pytest.raises(ValueError):
        apply_corrections(pa.concat_tables([original, original]), [edit("essdai__total", 2)])
