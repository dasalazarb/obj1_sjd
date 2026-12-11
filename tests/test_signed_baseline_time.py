"""Regression tests for a clinical episode preceding the eligible baseline."""
import pandas as pd
import pytest

from src._internal.block_A.baseline_time import validate_signed_baseline_time
from src._internal.block_A._09_pros_longitudinal import models
from src._internal.block_A._10_build_integrated_longitudinal_dataset.contracts import validate_spine
from src._internal.block_A._13_disease_activity_progression.inputs import validate_inputs


def frame():
    date = pd.Timestamp("2020-02-01")
    days = pd.Series([-10, 0, 90], dtype="Int64")
    anchors = date + pd.to_timedelta(days.astype(int), unit="D")
    return pd.DataFrame({
        "patient_id": ["p"] * 3, "clinical_episode_id": ["pre", "base", "post"],
        "clinical_anchor_date": anchors, "clinical_baseline_date": date,
        "clinical_baseline_episode_id": "base", "is_clinical_baseline": [False, True, False],
        "clinical_visit": True, "clinical_visit_number": [1, 2, 3],
        "visit_type": "clinical_episode", "episode_start_date": anchors,
        "episode_end_date": anchors, "time_since_clinical_baseline_days": days,
        "time_since_clinical_baseline_years": days.astype(float) / 365.25,
        "essdai__total": [2., 3., 4.], "esspri_total": [9., 4., 5.],
    })


def test_signed_time_validates_real_history_not_corrupted_times():
    data = frame()
    before = data.copy(deep=True)
    assert validate_signed_baseline_time(data) == 1
    pd.testing.assert_frame_equal(data, before)
    for col in ("time_since_clinical_baseline_days", "time_since_clinical_baseline_years"):
        bad = data.copy()
        bad.loc[0, col] = 0
        with pytest.raises(ValueError, match="conflict"):
            validate_signed_baseline_time(bad)


def test_canonical_integration_and_progression_validation_keep_all_keys():
    data = frame()
    assert len(validate_spine(data)) == 3
    result = validate_inputs(data, data.loc[data.is_clinical_baseline])
    assert result.clinical_episode_id.tolist() == ["pre", "base", "post"]
    assert result.is_clinical_baseline.sum() == 1


def test_pro_followup_excludes_prebaseline_but_preserves_episode_product(monkeypatch):
    data = frame()
    monkeypatch.setattr(models, "measures", lambda: [("ESSPRI", "esspri_total")])
    def fake_fit(eligible, measure, specification):
        assert eligible.clinical_episode_id.tolist() == ["base", "post"]
        audit = {"n_patients": 1, "n_observations": 2, "sex_reference": "not available"}
        return {"p_value": float("nan"), "model_used": "none", "model_status": "synthetic"}, pd.DataFrame(), audit
    monkeypatch.setattr(models, "fit_model", fake_fit)
    summary, qc, eligible, _, _ = models.longitudinal_tables(data)
    assert eligible == {"ESSPRI": 1}
    assert summary.loc[0, "n_prebaseline_available_excluded"] == 1
    assert summary.loc[0, "first_available_mean"] == 4
    assert summary.loc[0, "last_available_mean"] == 5
    assert qc.n_prebaseline_available_excluded.eq(1).all()
    assert len(data) == 3
