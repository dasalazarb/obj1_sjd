"""Behavioural tests for the curated clinical-episode integration boundary."""
import importlib.util
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
MODULE_PATH = Path(__file__).resolve().parents[1] / "src/block_A/10_build_integrated_longitudinal_dataset.py"
spec = importlib.util.spec_from_file_location("integrated_builder", MODULE_PATH)
builder = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(builder)


def frames():
    spine = pd.DataFrame({
        "patient_id": ["a", "a", "b"], "clinical_episode_id": ["a1", "a2", "b1"],
        "clinical_anchor_date": pd.to_datetime(["2020-01-01", "2021-01-01", "2020-06-01"]),
        "clinical_visit_number": [1, 2, 1], "clinical_visit": [True] * 3,
        "visit_type": ["clinical"] * 3,
        "episode_start_date": pd.to_datetime(["2020-01-01", "2021-01-01", "2020-06-01"]),
        "episode_end_date": pd.to_datetime(["2020-01-01", "2021-01-01", "2020-06-01"]),
        "clinical_baseline_episode_id": ["a1", "a1", "b1"],
        "clinical_baseline_date": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-06-01"]),
        "is_clinical_baseline": [True, False, True],
        "time_since_clinical_baseline_days": [0, 366, 0],
        "time_since_clinical_baseline_years": [0.0, 366 / 365.25, 0.0],
        "n_raw_rows_in_episode": [1, 2, 1],
        "ids__interval_name": ["baseline", "year_1", pd.NA],
        "ids__age_at_visit": [50., 51., pd.NA], "ids__sex": ["F", "F", "M"],
    })
    metadata = spine[[*builder.KEYS, "clinical_anchor_date", "clinical_visit_number"]]
    pop = metadata.assign(
        pop_status=["Pop2", "Pop1", "Pop3"], essdai_total=[4., 2., 1.],
        esspri_dryness=[7., 5., 3.], esspri_fatigue=[7., 5., 3.],
        esspri_pain=[7., 5., 3.], esspri_total=[7., 5., 3.],
        esspri_total_observed=[7., 5., 3.],
    )
    labs = metadata.assign(**{
        "crp__value": [1., 2., pd.NA], "crp__text": ["1", "2.0", pd.NA],
        "crp__unit": ["mg/L", "mg/L", pd.NA],
        "crp__measurement_date": [pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01"), pd.NaT],
        "crp__n_measurements": [1, 1, 0], "crp__conflict": [False, False, False],
        "ana__text": ["positive", "negative", pd.NA],
    })
    overlap = metadata.assign(
        overlap_status=["neither", "overlap", "neither"], overlap_evaluable=[True] * 3,
        glandular_active=[False, True, False], extraglandular_active=[False, True, False],
        overlap_active=[False, True, False],
        eg_pulmonary_active=pd.Series([False, True, False], dtype="boolean"),
        eg_pulmonary_evaluable=pd.Series([True, True, True], dtype="boolean"),
        eg_pulmonary_ordinal_score=[0.0, 1.0, 0.0],
        eg_glandular_ordinal_score=[0.0, 2.0, 0.0],
        eg_glandular_domain_active=pd.Series([False, True, False], dtype="boolean"),
        eg_glandular_domain_evaluable=pd.Series([True, True, True], dtype="boolean"),
        pulmonary=[False, True, False],
    )
    pros = metadata.assign(age_baseline=[50., 50., pd.NA], sex=["Female", "Female", "Male"], sf36_pcs=[40., 35., 50.], sf36_mcs=[45., 46., 48.],
                           profad_total=[1., 2., 3.], mdafs_global=[2., 3., 4.],
                           mdafs_n_activity_items_answered=[4., 5., 6.],
                           sf36_available=[True] * 3, sf36_conflict=[False] * 3,
                           sf36_scoring_version=["v1"] * 3)
    extended = metadata.assign(
        biopsy_focus_score=[1.0, pd.NA, pd.NA], biopsy_evaluable=[True, False, False],
        salivary_flow_unstimulated=[pd.NA, 0.2, pd.NA], ocular_schirmer_min=[pd.NA, pd.NA, 3.0],
        ocular_staining_positive=[pd.NA] * 3, sicca_any_symptom=[pd.NA, True, pd.NA],
        sgus_available=[False, False, True], biopsy_focus_score_source=["x", pd.NA, pd.NA],
    )
    return spine, pop, labs, overlap, pros, extended


def test_curated_outputs_preserve_spine_and_partition_roles():
    inputs = frames()
    result = builder.build_curated(*inputs)
    assert len(result.analytic) == len(inputs[0])
    assert not result.analytic.duplicated(builder.KEYS).any()
    assert set(map(tuple, result.analytic[builder.KEYS].to_numpy())) == set(map(tuple, inputs[0][builder.KEYS].to_numpy()))
    assert "lab__crp__value" in result.analytic
    assert "lab__ana__text" in result.analytic
    assert "lab__crp__text" not in result.analytic  # numeric text is reconstructible
    assert {"lab__crp__unit", "lab__crp__measurement_date", "pro__sf36_available", "ext__biopsy_evaluable"} <= set(result.context)
    assert "pro__mdafs_n_activity_items_answered" in result.context
    assert "pro__mdafs_n_activity_items_answered" not in result.analytic
    assert "lab__crp__conflict" not in result.analytic and "lab__crp__conflict" not in result.context
    assert "ext__biopsy_focus_score_source" not in result.analytic
    assert "esspri_total_observed" not in result.analytic
    assert "pulmonary" not in result.analytic
    assert not any(c.endswith(("_x", "_y")) for c in result.analytic)
    assert {"spine__interval_name", "demo__age_at_visit", "demo__age_at_baseline", "demo__sex",
            "pop__status", "essdai__total", "esspri__total", "pro__sf36_pcs"} <= set(result.analytic)
    assert "ids__interval_name" not in result.analytic and "ids__interval_name" not in result.context
    interval = result.registry.query("source == 'clinical_spine' and original_variable == 'ids__interval_name'").iloc[0]
    assert interval.public_variable == "spine__interval_name" and interval.producer_script == "00_build_visit_spine.py"
    assert set(builder.AUDIT_COLUMNS) == set(result.redundancy_audit.columns)


def test_glandular_domain_publication_and_evaluability_partition():
    result = builder.build_curated(*frames())
    assert result.analytic["essdai__glandular_ordinal_score"].tolist() == [0, 2, 0]
    assert "essdai__glandular_domain_active" in result.analytic
    assert "essdai__glandular_domain_evaluable" in result.context
    assert "eg_glandular_ordinal_score" not in result.analytic
    registry = result.registry.set_index("original_variable")
    assert registry.loc["eg_glandular_ordinal_score", "role"] == "ANALYTIC"


def test_glandular_domain_score_contradictions_fail_closed():
    inputs = list(frames())
    inputs[3].loc[1, "eg_glandular_domain_evaluable"] = False
    with pytest.raises(builder.CurationContractError, match="ordinal/evaluable|active/evaluable"):
        builder.build_curated(*inputs)
    inputs = list(frames())
    inputs[3].loc[1, "eg_glandular_ordinal_score"] = 0
    with pytest.raises(builder.CurationContractError, match="ordinal/active"):
        builder.build_curated(*inputs)


def test_all_twelve_domains_from_upstream_derivations_are_published():
    from src.derivations.overlap_flags import (
        GLANDULAR_COLS, EXTRAGLANDULAR_DOMAINS,
        derive_glandular_flags, derive_extraglandular_flags,
    )
    inputs = list(frames())
    raw = inputs[0].copy()
    for meta in EXTRAGLANDULAR_DOMAINS.values():
        raw[meta["col"]] = ["no activity", "low activity", "no activity"]
    raw[GLANDULAR_COLS["gland_swell"]] = ["no activity", "moderate activity", "no activity"]
    flags = derive_glandular_flags(raw).join(derive_extraglandular_flags(raw))
    for column in flags:
        if column.startswith("eg_"):
            inputs[3][column] = flags[column]
    result = builder.build_curated(*inputs)
    domains = {"glandular", *EXTRAGLANDULAR_DOMAINS}
    assert len(domains) == 12
    assert {f"essdai__{domain}_ordinal_score" for domain in domains} <= set(result.analytic)
    assert result.analytic["essdai__glandular_ordinal_score"].tolist() == [0, 2, 0]


def test_full_step06_product_is_accepted_by_step10():
    from src.derivations.overlap_flags import GLANDULAR_COLS, EXTRAGLANDULAR_DOMAINS
    path = MODULE_PATH.parent / "06_overlap_glandular.py"
    spec = importlib.util.spec_from_file_location("overlap_producer06", path)
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    inputs = list(frames())
    raw = inputs[0].copy()
    for meta in EXTRAGLANDULAR_DOMAINS.values():
        raw[meta["col"]] = ["no activity", "low activity", "no activity"]
    raw[GLANDULAR_COLS["gland_swell"]] = ["no activity", "moderate activity", "no activity"]
    raw[GLANDULAR_COLS["symptom_dry_eye_or_mouth"]] = ["sicca present", None, None]
    inputs[0] = raw
    inputs[3] = producer.add_sensitivity_phenotypes(producer.derive_episode_level(raw))
    result = builder.build_curated(*inputs)
    assert not result.registry.role.eq("UNCLASSIFIED").any()
    assert result.analytic["essdai__glandular_ordinal_score"].tolist() == [0, 2, 0]
    assert result.analytic["ovl__sicca_active"].iloc[0]
    assert "ovl__glandular_phenotype_complete" in result.context
    derived = result.registry.query("source == 'overlap' and role == 'DOWNSTREAM_DERIVED'")
    assert {"objective_glandular_dysfunction_active", "objective_or_swelling_glandular_active",
            "n_extraglandular_domains_active_no_bio_heme"} <= set(derived.original_variable)


@pytest.mark.parametrize("source_index", [1, 2, 3, 4, 5])
def test_missing_source_episode_is_hard_failure(source_index):
    inputs = list(frames())
    inputs[source_index] = inputs[source_index].iloc[:-1]
    with pytest.raises(AssertionError, match="contract"):
        builder.build_curated(*inputs)


def test_dynamic_new_lab_family_is_classified_without_analyte_list():
    _, _, labs, _, _, _ = frames()
    labs["new_marker__value"] = [1.0, pd.NA, 2.0]
    labs["new_marker__unit"] = ["U", pd.NA, "U"]
    labs["new_marker__measurement_date"] = pd.to_datetime(["2020-01-01", None, "2020-06-01"])
    labs["new_marker__conflict"] = [False, False, True]
    roles = {c: builder.classify_column("labs", c, labs).role for c in labs if c.startswith("new_marker")}
    assert roles == {"new_marker__value": "ANALYTIC", "new_marker__unit": "CONTEXT",
                     "new_marker__measurement_date": "CONTEXT", "new_marker__conflict": "QC"}


def test_identical_alias_is_excluded_and_discordant_alias_fails():
    inputs = list(frames())
    result = builder.build_curated(*inputs)
    assert "esspri_total_observed" not in result.analytic
    inputs[1].loc[0, "esspri_total_observed"] = 999
    with pytest.raises(builder.CurationContractError, match="discordant"):
        builder.build_curated(*inputs)


def test_unknown_column_is_fail_closed():
    inputs = list(frames())
    inputs[0]["unknown_clinical_xyz"] = 1
    with pytest.raises(builder.CurationContractError, match="unknown_clinical_xyz"):
        builder.build_curated(*inputs)


@pytest.mark.parametrize(
    ("name", "role"),
    [
        ("ids__race", "ANALYTIC"),
        ("ids__ethnicity", "ANALYTIC"),
        ("ids__age_at_visit", "ANALYTIC"),
        ("visit_datetime", "CONTEXT"),
        ("ids__interval_name", "ANALYTIC"),
        ("ids__time_24_hour", "CONTEXT"),
        ("ids__visit_date", "PROVENANCE"),
        ("ids__patient_record_number", "PROVENANCE"),
        ("ids__subject_number", "PROVENANCE"),
        ("ids__dob", "PROVENANCE"),
        ("ids__sex", "PROVENANCE"),
        ("ansar__e_i_ratio", "PROVENANCE"),
        ("some_form__some_question", "PROVENANCE"),
    ],
)
def test_spine_curated_exceptions_and_raw_form_default(name, role):
    assert builder.classify_spine_column(name)["role"] == role


def test_unknown_canonical_spine_column_remains_unclassified():
    assert builder.classify_spine_column("new_clinical_score") is None


@pytest.mark.parametrize(
    ("name", "role"),
    [
        ("mdafs_n_activity_items_answered", "CONTEXT"),
        ("profad_n_items_answered", "CONTEXT"),
        ("mdafs_global", "ANALYTIC"),
        ("mdafs_conflict", "QC"),
        ("new_unknown_canonical_score", "UNCLASSIFIED"),
    ],
)
def test_pro_score_and_completeness_classification_is_fail_closed(name, role):
    pros = pd.DataFrame({name: [1.0, pd.NA]})
    assert builder.classify_column("pros", name, pros).role == role


def test_pop_proxy_legacy_is_explicit_failure():
    inputs = list(frames())
    inputs[1]["esspri_proxy_total"] = 1.0
    with pytest.raises(builder.CurationContractError, match="observed-only"):
        builder.build_curated(*inputs)


def test_temporal_and_coverage_fields_are_not_in_master():
    result = builder.build_curated(*frames())
    assert "n_integrated_blocks_available" not in result.analytic
    assert not any(c.startswith(("previous_", "delta_")) for c in result.analytic)
    assert "n_integrated_blocks_available" in result.coverage
    _, summary = builder.build_zero_block_qc(result.coverage)
    assert summary["n_zero_block_episodes"] == 0


def test_coverage_alignment_is_key_based_under_independent_permutations():
    result = builder.build_curated(*frames())
    expected = result.coverage.sort_values(builder.KEYS).reset_index(drop=True)
    shuffled = builder.build_coverage(
        result.analytic.sample(frac=1, random_state=1).reset_index(drop=True),
        result.context.sample(frac=1, random_state=2).reset_index(drop=True),
        frames()[2].sample(frac=1, random_state=3).reset_index(drop=True),
    ).sort_values(builder.KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, shuffled)


def test_overlap_semantic_contradiction_fails_closed():
    inputs = list(frames())
    inputs[3].loc[0, "eg_pulmonary_evaluable"] = False
    with pytest.raises(builder.CurationContractError, match="active/evaluable contradiction"):
        builder.build_curated(*inputs)


def test_registry_has_exactly_one_role_for_every_source_column():
    inputs = frames()
    result = builder.build_curated(*inputs)
    assert not result.registry.duplicated(["source", "variable"]).any()
    assert set(result.registry.role) <= builder.ROLES
    assert not result.registry.role.eq("UNCLASSIFIED").any()
    assert len(result.registry) == sum(len(frame.columns) for frame in inputs)


def test_baseline_selection_metadata_is_context_only():
    inputs = list(frames())
    spine = inputs[0]
    values = {
        "original_clinical_baseline_episode_id": ["a1", "a1", "b1"],
        "original_clinical_baseline_date": ["2020-01-01", "2020-01-01", "2020-06-01"],
        "clinical_baseline_selection_reason": ["eligible", "eligible", "eligible"],
        "is_pre_clinical_baseline": [True, False, False],
    }
    for name, value in values.items():
        spine[name] = value
    # a1 is observed before the first eligible clinical baseline a2.
    spine.loc[spine.patient_id.eq("a"), "clinical_baseline_episode_id"] = "a2"
    spine.loc[spine.patient_id.eq("a"), "clinical_baseline_date"] = pd.Timestamp("2021-01-01")
    spine.loc[0:1, "is_clinical_baseline"] = [False, True]
    spine.loc[0:1, "time_since_clinical_baseline_days"] = [-366, 0]
    spine.loc[0:1, "time_since_clinical_baseline_years"] = [-366 / 365.25, 0.]
    result = builder.build_curated(*inputs)
    assert len(result.analytic) == len(result.context) == 3
    assert result.analytic.time_since_clinical_baseline_days.tolist() == [-366, 0, 0]
    registry = result.registry.query("source == 'clinical_spine'").set_index("original_variable")
    for name, value in values.items():
        public = "spine__" + name
        assert registry.loc[name, "role"] == "CONTEXT"
        assert registry.loc[name, "destination"] == "context"
        assert registry.loc[name, "public_variable"] == public
        assert not registry.loc[name, "included_in_analytic"]
        assert public not in result.analytic and name not in result.analytic
        assert result.context[public].tolist() == value
    assert not result.registry.role.eq("UNCLASSIFIED").any()
