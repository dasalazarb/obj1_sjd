"""Explicit clinical registry and producer contracts used by the report."""
from importlib import import_module

baseline = import_module("src.block_A.11_integrated_baseline_characterization")
followup = import_module("src.block_A.12_followup_characterization")
labs = import_module("src.block_A._internal._01_serological_profile._serology_longitudinal_plots")

GROUPS = ["Overall", *baseline.POP_ORDER]
CATEGORICAL = {"sex", "race", "ethnicity", "sjogren_class_norm", "pop_status", "overlap_status"}
BINARY = baseline.BINARY_EVENT_LABELS
BLOCKS = baseline.TABLE1_VARIABLES
FIELDS = {field: block for block, fields in BLOCKS.items() for field in fields}
STEMS = {"sf36_pcs": "sf36", "sf36_mcs": "sf36", "profad_total": "profad",
         "mdafs_global": "mdafs", "esspri_total": "esspri"}
LABELS = {
    "pop_status": "Baseline population", "age_at_baseline": "Age at baseline",
    "sjogren_class_norm": "Sjögren’s class", "essdai_total": "ESSDAI",
    "esspri_total": "ESSPRI", "esspri_dryness": "ESSPRI dryness",
    "esspri_fatigue": "ESSPRI fatigue", "esspri_pain": "ESSPRI pain",
    "sf36_pcs": "SF-36 physical component", "sf36_mcs": "SF-36 mental component",
    "mdafs_global": "MDAFS global", "profad_total": "PROFAD total",
    "ocular_schirmer_min": "Minimum Schirmer measurement", "sgus_available": "SGUS availability",
    "complement_c3__value": "Complement C3", "complement_c4__value": "Complement C4",
    "igg__value": "IgG", "esr__value": "ESR", "crp__value": "CRP",
}
BASE_UNITS = {
    "age_at_baseline": "years", "age_at_diagnosis": "years", "disease_duration": "years",
    "diagnostic_delay": "years", "n_extraglandular_domains_active": "domains",
    "ocular_schirmer_min": "mm/5 min",
    **{f: "points" for f in ["essdai_total", "esspri_total", "esspri_dryness", "esspri_fatigue",
                             "esspri_pain", "sf36_pcs", "sf36_mcs", "sgus_summary_score",
                             "profad_total", "mdafs_global"]},
}
FOLLOW_FIELDS = {
    "followup_days": "Observed follow-up (days)", "followup_years": "Observed follow-up (years)",
    "n_clinical_episodes": "Countable clinical episodes",
    "n_dated_clinical_episodes": "Dated clinical episodes",
    "visits_per_followup_year": "Visits per follow-up year",
    "median_gap_days": "Patient median gap (days)", "max_gap_days": "Patient maximum gap (days)",
}
GAP_FIELDS = [f"has_gap_over_{days}d" for days in (180, 365, 730)]
LAB_NUM = [
    "lab_id", "class_group", "clinical_visit_number", "n_total_group",
    "n_patients_with_any_lab_record", "n_patients_numeric", "n_numeric_values",
    "n_documented_nonnumeric", "n_not_measured", "n_censored", "n_conflict_or_noncomparable",
    "mean", "median", "sd", "q25", "q75", "ci95_low", "ci95_high", "unit", "display_label",
]
LAB_CAT = ["lab_id", "class_group", "clinical_visit_number", "category_full", "n_patients", "n_values"]
LAB_KEYS = ["patient_id", "clinical_episode_id", "lab_id"]
LAB_ROWS = LAB_KEYS + ["class_group", "clinical_visit_number", "value_status", "plot_value",
                       "plot_unit", "raw_selected_value", "display_label"]
DEFAULT_LABS = ["complement_c4", "igg", "rheumatoid_factor", "wbc"]


def kind(field):
    if field in BINARY:
        return "binary"
    return "category" if field in CATEGORICAL else "numeric"


def label(field):
    return LABELS.get(field, BINARY.get(field, "").removesuffix(", n/N (%)")
                      or field.replace("_", " ").capitalize())


def validity_columns(field):
    names = [f"{field}_scoring_valid", f"{field}_valid", f"{field}_evaluable", f"has_{field}"]
    if field in STEMS:
        names.insert(0, f"{STEMS[field]}_scoring_valid")
    return names


def chart(title, scope, fields=(), modes=()):
    return {"title": title, "scope": scope, "fields": list(fields), "modes": list(modes)}


BASE = "baseline"
FOLLOW = "followup"
LAB = "lab"
PROS = BLOCKS["PROs"]
ACTIVITY = BLOCKS["Disease activity"][:-1]
CHARTS = {
    "population": chart("Baseline populations", BASE, ["pop_status"]),
    "demographics": chart("Demographics & disease history", BASE,
                          [*BLOCKS["Cohort / demographics"], *BLOCKS["Disease history"]]),
    "joint": chart("Systemic activity × symptom burden", BASE, ["essdai_total", "esspri_total"]),
    "activity": chart("Disease activity & active domains", BASE, [*ACTIVITY, "n_extraglandular_domains_active"]),
    "serology": chart("Serology through baseline", BASE, BLOCKS["Serology"], ["Counts", "Positivity by Pop"]),
    "laboratory": chart("Baseline laboratories", BASE, BLOCKS["Laboratories"]),
    "organ": chart("Organ involvement & overlap", BASE, BLOCKS["Organ involvement"]),
    "glandular": chart("Glandular, ocular & imaging phenotype", BASE,
                      [*BLOCKS["Glandular / extended phenotype"], *BLOCKS["Imaging / SGUS"]]),
    "pro": chart("Patient-reported burden", BASE, ["esspri_fatigue", *PROS, "esspri_total", "esspri_dryness", "esspri_pain"]),
    "coverage": chart("Baseline data availability", BASE, modes=["Overall", "By Pop"]),
    "timeline": chart("Timing of clinical visits", FOLLOW),
    "duration": chart("Observed follow-up", FOLLOW,
                      ["followup_years", "followup_days", "visits_per_followup_year"]),
    "episodes": chart("Clinical episodes per patient", FOLLOW,
                      ["n_clinical_episodes", "n_dated_clinical_episodes"]),
    "gaps": chart("Inter-visit gaps", FOLLOW, ["gap_days", "median_gap_days", "max_gap_days"]),
    "retention": chart("Descriptive retention from baseline", FOLLOW),
    "lab_category": chart("Categorical laboratory profile", LAB),
    "lab_numeric": chart("Numeric laboratory profile", LAB, modes=["Mean / 95% CI", "Median / IQR"]),
    "lab_coverage": chart("Longitudinal laboratory coverage", LAB),
    "crosswalk": chart("Baseline Pop × retrospective history", LAB),
    "overlap": chart("Phenotype overlap by population", BASE, ["overlap_status"], ["Percent", "Count"]),
    "activity_matrix": chart("Activity & PROs by population", BASE, [*ACTIVITY, *PROS]),
    "phenotype_matrix": chart("Glandular, serology & labs by population", BASE,
                              [*BLOCKS["Glandular / extended phenotype"], *BLOCKS["Serology"], *BLOCKS["Laboratories"]]),
}
PRESETS = {
    "baseline": [{"chart": chart_id} for chart_id in ("demographics", "coverage", "activity", "pro", "glandular", "organ")],
    "followup": [{"chart": chart_id} for chart_id in ("timeline", "duration", "episodes", "gaps", "retention")],
    "lab": [{"chart": "lab_category", "field": "anti_ro_ssa"},
            *[{"chart": "lab_numeric", "field": field} for field in DEFAULT_LABS], {"chart": "lab_coverage"}],
}
