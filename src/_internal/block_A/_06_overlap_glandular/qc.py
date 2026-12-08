"""Quality checks and diagnostic summaries."""

from __future__ import annotations

import pandas as pd
from src.derivations.overlap_flags import GLANDULAR_COLS, normalize_text
from .summaries import STATUS_ORDER


def qc_summary(
    source: pd.DataFrame, episodes: pd.DataFrame, baseline: pd.DataFrame
) -> pd.DataFrame:
    patient_col = (
        "patient_id" if "patient_id" in source else "ids__patient_record_number"
    )
    baseline_counts = baseline.overlap_status.value_counts()
    n_sicca_positive = int(baseline.sicca_active.eq(True).sum())
    n_sicca_negative = int(baseline.sicca_active.eq(False).sum())
    n_sicca_evaluable = int(baseline.sicca_evaluable.eq(True).sum())
    assert n_sicca_positive + n_sicca_negative == n_sicca_evaluable
    for active_col, evaluable_col in [
        ("objective_glandular_dysfunction_active", "objective_glandular_dysfunction_evaluable"),
        ("objective_or_swelling_glandular_active", "objective_or_swelling_glandular_evaluable"),
    ]:
        positive = int(baseline[active_col].eq(True).sum())
        negative = int(baseline[active_col].eq(False).sum())
        unknown = int(baseline[active_col].isna().sum())
        evaluable = int(baseline[evaluable_col].sum())
        assert positive + negative == evaluable
        assert evaluable + unknown == len(baseline)
    raw_sicca = baseline.get(
        GLANDULAR_COLS["symptom_dry_eye_or_mouth"],
        pd.Series(pd.NA, index=baseline.index),
    ).map(normalize_text)
    values = {
        "n_patients_input": source[patient_col].nunique(),
        "n_clinical_episodes_input": source.clinical_episode_id.nunique(),
        "n_patients_episode_level": episodes.patient_id.nunique(),
        "n_episode_rows_output": len(episodes),
        "duplicate_patient_episode_count": episodes.duplicated(
            ["patient_id", "clinical_episode_id"]
        ).sum(),
        "n_clinical_baseline_rows": len(baseline),
        "n_patients_with_clinical_baseline": baseline.patient_id.nunique(),
        "n_patients_without_clinical_baseline": episodes.patient_id.nunique()
        - baseline.patient_id.nunique(),
        "n_patients_with_multiple_clinical_baselines": (
            baseline.groupby("patient_id").size() > 1
        ).sum(),
        "n_glandular_positive_baseline": int(baseline.glandular_active.eq(True).sum()),
        "n_glandular_negative_baseline": int(baseline.glandular_active.eq(False).sum()),
        "n_glandular_missing_baseline": int(baseline.glandular_active.isna().sum()),
        "n_glandular_evaluable_baseline": int(baseline.glandular_evaluable.sum()),
        "n_objective_glandular_positive_baseline": int(baseline.objective_glandular_dysfunction_active.eq(True).sum()),
        "n_objective_glandular_negative_baseline": int(baseline.objective_glandular_dysfunction_active.eq(False).sum()),
        "n_objective_glandular_unknown_baseline": int(baseline.objective_glandular_dysfunction_active.isna().sum()),
        "n_objective_glandular_evaluable_baseline": int(baseline.objective_glandular_dysfunction_evaluable.sum()),
        "n_objective_or_swelling_positive_baseline": int(baseline.objective_or_swelling_glandular_active.eq(True).sum()),
        "n_objective_or_swelling_negative_baseline": int(baseline.objective_or_swelling_glandular_active.eq(False).sum()),
        "n_objective_or_swelling_unknown_baseline": int(baseline.objective_or_swelling_glandular_active.isna().sum()),
        "n_objective_or_swelling_evaluable_baseline": int(baseline.objective_or_swelling_glandular_evaluable.sum()),
        "n_complete_glandular_burden_baseline": int(baseline.n_glandular_manifestations_active.notna().sum()),
        "n_complete_glandular_and_extraglandular_burden_baseline": int((baseline.n_glandular_manifestations_active.notna() & baseline.n_extraglandular_domains_active.notna()).sum()),
        "n_complete_for_burden_analysis": int((baseline.glandular_phenotype_complete & baseline.n_extraglandular_domains_active.notna()).sum()),
        "n_sicca_positive_baseline": n_sicca_positive,
        "n_sicca_negative_baseline": n_sicca_negative,
        "n_sicca_missing_baseline": len(baseline) - n_sicca_evaluable,
        "n_sicca_evaluable_baseline": n_sicca_evaluable,
        "n_raw_sicca_nonmissing_serializations": int(raw_sicca.ne("").sum()),
        "n_raw_sicca_unparsed_nonmissing": int(
            (raw_sicca.ne("") & baseline.sicca_active.isna()).sum()
        ),
        "n_extraglandular_evaluable_baseline": baseline.extraglandular_evaluable.sum(),
        "n_overlap_evaluable_baseline": baseline.overlap_evaluable.sum(),
        **{f"n_baseline_{s}": baseline_counts.get(s, 0) for s in STATUS_ORDER},
    }
    components = {
        "eye_dryness": "glandular_eye_dryness_active",
        "mouth_dryness": "glandular_mouth_dryness_active",
        "objective_eye": "glandular_objective_eye_active",
        "objective_mouth": "glandular_objective_mouth_active",
        "gland_swelling": "glandular_salivary_gland_swelling_active",
    }
    for label, column in components.items():
        values[f"n_{label}_positive_baseline"] = int(baseline[column].eq(True).sum())
        values[f"n_{label}_negative_baseline"] = int(baseline[column].eq(False).sum())
        values[f"n_{label}_missing_baseline"] = int(baseline[column].isna().sum())
    return pd.DataFrame({"metric": values.keys(), "value": values.values()})
