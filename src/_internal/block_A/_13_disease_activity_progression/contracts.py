"""Analysis contracts and shared definitions."""

from __future__ import annotations


STEM = "13_disease_activity_progression"
KEYS = ["patient_id", "clinical_episode_id"]
REQUIRED = KEYS + ["clinical_anchor_date", "clinical_visit_number", "clinical_visit",
    "clinical_baseline_episode_id", "clinical_baseline_date", "is_clinical_baseline",
    "time_since_clinical_baseline_days", "time_since_clinical_baseline_years"]
ESSDAI = "essdai__total"
ESSPRI = {"total": "esspri__total", "dryness": "esspri__dryness",
          "fatigue": "esspri__fatigue", "pain": "esspri__pain"}
DOMAINS = ("constitutional", "lymphadenopathy", "glandular", "articular",
           "cutaneous", "pulmonary", "renal", "muscular", "pns", "cns",
           "hematologic", "biological")
DOMAIN_ALIASES = {
    "constitutional": ("essdai__constitutional_ordinal_score", "eg_constitutional_ordinal_score"),
    "lymphadenopathy": ("essdai__lymphadenopathy_ordinal_score", "eg_lymphadenopathy_ordinal_score"),
    "glandular": ("essdai__glandular_ordinal_score", "eg_glandular_ordinal_score"),
    "articular": ("essdai__articular_ordinal_score", "eg_articular_ordinal_score"),
    "cutaneous": ("essdai__cutaneous_ordinal_score", "eg_cutaneous_ordinal_score"),
    "pulmonary": ("essdai__pulmonary_ordinal_score", "eg_pulmonary_ordinal_score"),
    "renal": ("essdai__renal_ordinal_score", "eg_renal_ordinal_score"),
    "muscular": ("essdai__muscular_ordinal_score", "eg_muscular_ordinal_score"),
    "pns": ("essdai__pns_ordinal_score", "eg_pns_ordinal_score", "eg_neuro_peripheral_ordinal_score"),
    "cns": ("essdai__cns_ordinal_score", "eg_cns_ordinal_score"),
    "hematologic": ("essdai__hematologic_ordinal_score", "eg_hematologic_ordinal_score"),
    "biological": ("essdai__biological_ordinal_score", "eg_biological_ordinal_score"),
}
TIME = "time_since_clinical_baseline_years"
DOMAIN_LABELS = {d: d.capitalize() for d in DOMAINS}
DOMAIN_LABELS.update(pns="PNS", cns="CNS")
STATE_ORDER = ("Low", "Moderate", "High")
STATE_RANK = {x: i for i, x in enumerate(STATE_ORDER)}
