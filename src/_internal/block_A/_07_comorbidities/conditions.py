"""Comorbidity condition catalog and source definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import pandas as pd


@dataclass(frozen=True)
class Condition:
    name: str
    label: str
    primary: tuple[str, ...]
    condition_family: str
    clinical_category: str
    detail_columns: tuple[str, ...] = ()
    notes: str = ""


def _pmh(name: str, label: str, source: str, category: str, *details: str) -> Condition:
    return Condition(name, label, (source,), "general_medical", category, tuple(details),
                     "Documented history at baseline; blank means no history documented in this source.")


def _rheum(name: str, label: str, general: str, history: str, confirmed: str,
           family: str, category: str = "Rheumatologic") -> Condition:
    # Source order is a public invariant: general, history, confirmed.
    return Condition(name, label, (general, history, confirmed), family, category)


PAST_MEDICAL_HISTORY_CONDITIONS = [
    _pmh("hypertension", "Hypertension", "past_medical_history__hypertension_", "Cardiovascular/metabolic"),
    _pmh("hyperlipidemia", "Hyperlipidemia", "past_medical_history__hyperlipidemia_", "Cardiovascular/metabolic"),
    _pmh("cerebrovascular_disease", "Cerebrovascular disease", "past_medical_history__cva", "Cardiovascular/metabolic"),
    _pmh("myocardial_infarction", "Myocardial infarction", "past_medical_history__cardio_hx_mycrdl", "Cardiovascular/metabolic"),
    _pmh("coronary_artery_disease", "Coronary artery disease", "past_medical_history__cardio_hx_cad", "Cardiovascular/metabolic"),
    _pmh("peripheral_vascular_disease", "Peripheral vascular disease", "past_medical_history__cardio_hx_pvd", "Cardiovascular/metabolic"),
    _pmh("valvular_disease", "Valvular disease", "past_medical_history__cardio_valve_disease", "Cardiovascular/metabolic"),
    _pmh("pulmonary_embolism", "Pulmonary embolism", "past_medical_history__pulmonary_embolism", "Cardiovascular/metabolic"),
    _pmh("thyroid_disease", "Thyroid disease", "past_medical_history__thyroid_disease", "Endocrine", "past_medical_history__thyroid_disease_spfy"),
    _pmh("diabetes_type_1", "Diabetes type 1", "past_medical_history__endcrn_hx_mellitus_i", "Endocrine"),
    _pmh("diabetes_type_2", "Diabetes type 2", "past_medical_history__endcrn_hx_mellitus_ii", "Endocrine"),
    _pmh("asthma", "Asthma", "past_medical_history__asthma", "Respiratory"),
    _pmh("copd", "COPD", "past_medical_history__respiratory_hx_copd", "Respiratory"),
    _pmh("chronic_bronchitis", "Chronic bronchitis", "past_medical_history__respiratory_hx_bronchitis", "Respiratory"),
    _pmh("recurrent_sinusitis", "Recurrent sinusitis", "past_medical_history__sinusitis", "Respiratory"),
    _pmh("gerd", "GERD", "past_medical_history__gi_hx_gerd", "Gastrointestinal"),
    _pmh("irritable_bowel_syndrome", "Irritable bowel syndrome", "past_medical_history__gi_hx_ibs", "Gastrointestinal"),
    _pmh("celiac_disease", "Celiac disease", "past_medical_history__gi_hx_celiar", "Gastrointestinal"),
    _pmh("autoimmune_hepatitis", "Autoimmune hepatitis", "past_medical_history__gi_hx_auto_hepat", "Gastrointestinal"),
    _pmh("primary_sclerosing_cholangitis", "Primary sclerosing cholangitis", "past_medical_history__gi_hx_sclerosing", "Gastrointestinal"),
    _pmh("pancreatitis", "Pancreatitis", "past_medical_history__pancreatitis", "Gastrointestinal"),
    _pmh("depression", "Depression", "past_medical_history__neuro_hx_depression", "Neuropsychiatric"),
    _pmh("multiple_sclerosis", "Multiple sclerosis", "past_medical_history__neuro_hx_mult_sclerosis", "Neuropsychiatric"),
    _pmh("seizure_disorder", "Seizure disorder", "past_medical_history__neuro_seizrs", "Neuropsychiatric"),
    _pmh("kidney_stones", "Kidney stones", "past_medical_history__renal_hx_kidney_stones", "Genitourinary"),
    _pmh("recurrent_urinary_tract_infections", "Recurrent urinary tract infections", "past_medical_history__renal_hx_recurr_uti", "Genitourinary"),
    _pmh("interstitial_cystitis", "Interstitial cystitis", "past_medical_history__interstitial_cyst", "Genitourinary"),
    _pmh("psoriasis", "Psoriasis", "past_medical_history__cutaneous_hx_psoriasis", "Dermatologic"),
    _pmh("vitiligo", "Vitiligo", "past_medical_history__cutaneous_hx_vitiligo", "Dermatologic"),
    *[_pmh(n, l, c, "Malignancy") for n,l,c in [
      ("breast_cancer","Breast cancer","past_medical_history__malignancy_hx_breast_ca"),("lung_cancer","Lung cancer","past_medical_history__malignancy_hx_lung_ca"),("colon_cancer","Colon cancer","past_medical_history__malignancy_hx_colon_ca"),("thyroid_cancer","Thyroid cancer","past_medical_history__malignancy_hx_thyroid_ca"),("head_neck_cancer","Head/neck cancer","past_medical_history__malignancy_hx_head_ca"),("other_malignancy","Other malignancy","past_medical_history__malignancy_hx_other")]],
    *[_pmh(n, l, c, "Chronic infection") for n,l,c in [
      ("hepatitis_b","Hepatitis B","past_medical_history__gi_hx_hepatitis_b"),("hepatitis_c","Hepatitis C","past_medical_history__gi_hx_hepatitis_c"),("hiv_aids","HIV/AIDS","past_medical_history__ec_aids"),("htlv_infection","HTLV infection","past_medical_history__htlv_infection")]],
]
RHEUMATOLOGIC_NON_SAID_CONDITIONS = [
    _rheum("fibromyalgia","Fibromyalgia","rheumatological_comorbidities__fibromyalgia1","rheumatological_comorbidities__fibromyalgia1_hx","rheumatological_comorbidities__fibromyalgia1_confirm","rheumatologic_non_said"),
    _rheum("osteoporosis","Osteoporosis","rheumatological_comorbidities__osteoporosis1","rheumatological_comorbidities__osteoporosis1_hx","rheumatological_comorbidities__osteoporosis1_confirm","rheumatologic_non_said"),
    _rheum("osteopenia","Osteopenia","rheumatological_comorbidities__osteopenia","rheumatological_comorbidities__osteopenia_hx","rheumatological_comorbidities__osteopenia_confirm","rheumatologic_non_said"),
    _rheum("osteoarthritis","Osteoarthritis","rheumatological_comorbidities__osteoarthritis","rheumatological_comorbidities__osteoarthritis_hx","rheumatological_comorbidities__osteoarthritis_confirm","rheumatologic_non_said"),
    _rheum("crystalline_arthropathy","Crystalline arthropathy","rheumatological_comorbidities__crystalline_arthropathy","rheumatological_comorbidities__crystalline_arthropathy_hx","rheumatological_comorbidities__crystalline_arthro_confirm","rheumatologic_non_said"),
]
_said = [
    ("systemic_lupus_erythematosus", "Systemic lupus erythematosus", "sle1", "sle_hx", "sle_confirmed"),
    ("rheumatoid_arthritis", "Rheumatoid arthritis", "ra", "ra_hx", "ra_confirm"),
    ("systemic_sclerosis", "Systemic sclerosis", "systemic_sclerosis", "systmc_sclerosis_hx", "systmc_sclerosis_confirm"),
    ("polymyositis", "Polymyositis", "polymyositis", "polymyositis_hx", "polymyositis_confirm"),
    ("dermatomyositis", "Dermatomyositis", "dermatomyositis", "dermatomyositis_hx", "dermatomyositis_confirm"),
    ("mixed_connective_tissue_disease", "Mixed connective tissue disease", "mixed_connective_tissue_disease", "mixed_connect_tissue_hx", "mixed_connect_tissue_confirm"),
    ("antiphospholipid_syndrome", "Antiphospholipid syndrome", "antiphospholipid_syndrome", "antiphospholipid_syn_hx", "antiphospholipid_syn_confirm"),
]
CONCOMITANT_SAID_CONDITIONS = [_rheum(n, l, *("rheumatological_comorbidities__" + x for x in (g, h, c)), "concomitant_said", "Systemic autoimmune/inflammatory") for n, l, g, h, c in _said]
_other_immune = [
    ("primary_biliary_cholangitis", "Primary biliary cholangitis", "primary_billiary_cirrhosis", "prim_billiary_cirrhosis_hx", "prim_billiary_cirrhosis_confirm"),
    ("sarcoidosis", "Sarcoidosis", "sarcoidosis", "sarcoidosis_hx", "sarcoidosis_confirm"),
    ("inflammatory_bowel_disease", "Inflammatory bowel disease", "inflam_bowel", "inflam_bowel_hx", "inflam_bowel_confirm"),
]
OTHER_IMMUNE_MEDIATED_SYSTEMIC_CONDITIONS = [_rheum(n, l, *("rheumatological_comorbidities__" + x for x in (g, h, c)), "other_immune_mediated_systemic", "Other immune-mediated/systemic") for n, l, g, h, c in _other_immune]
RHEUMATOLOGIC_MANIFESTATIONS = [
    _rheum("raynaud", "Raynaud's phenomenon", "rheumatological_comorbidities__integ_raynds", "rheumatological_comorbidities__integ_raynds_hx", "rheumatological_comorbidities__integ_raynds_confirm", "sjd_associated_manifestation", "Rheumatologic manifestations / associated features"),
    _rheum("cryoglobulinemia", "Cryoglobulinemia", "rheumatological_comorbidities__cryoglobulinemia", "rheumatological_comorbidities__cryoglobulinemia_hx", "rheumatological_comorbidities__cryoglobulinemia_confirm", "sjd_associated_manifestation", "Rheumatologic manifestations / associated features"),
]
RHEUMATOLOGIC_ANALYSIS_CONDITIONS = [*RHEUMATOLOGIC_NON_SAID_CONDITIONS, *CONCOMITANT_SAID_CONDITIONS, *OTHER_IMMUNE_MEDIATED_SYSTEMIC_CONDITIONS]
RHEUMATOLOGIC_DESCRIPTIVE_CONDITIONS = [*RHEUMATOLOGIC_ANALYSIS_CONDITIONS, *RHEUMATOLOGIC_MANIFESTATIONS]


def iter_analysis_conditions() -> Iterable[Condition]:
    yield from PAST_MEDICAL_HISTORY_CONDITIONS
    yield from RHEUMATOLOGIC_NON_SAID_CONDITIONS
    yield from CONCOMITANT_SAID_CONDITIONS
    yield from OTHER_IMMUNE_MEDIATED_SYSTEMIC_CONDITIONS
    yield from RHEUMATOLOGIC_MANIFESTATIONS


CONDITION_NAMES = [c.name for c in iter_analysis_conditions()]
# These are presentation families only.  Every condition is passed through the
# already-prespecified Cox and longitudinal model functions; no formula,
# outcome, threshold, or adjustment set varies by family.
PROGRESSION_FAMILIES = (
    ("general_medical_comorbidities", PAST_MEDICAL_HISTORY_CONDITIONS),
    ("rheumatologic_comorbidities", RHEUMATOLOGIC_NON_SAID_CONDITIONS),
    ("concomitant_said", CONCOMITANT_SAID_CONDITIONS),
    ("other_immune_mediated_systemic", OTHER_IMMUNE_MEDIATED_SYSTEMIC_CONDITIONS),
    ("rheumatologic_manifestations", RHEUMATOLOGIC_MANIFESTATIONS),
)
PROGRESSION_CONDITIONS = list(iter_analysis_conditions())
PROGRESSION_CONDITION_NAMES = {c.name for c in PROGRESSION_CONDITIONS}
PROGRESSION_CONDITION_NAMES_ORDERED = [c.name for c in PROGRESSION_CONDITIONS]
SUBTYPE_COLS = ("past_medical_history__thyroid_disease_spfy", "rheumatological_comorbidities__inflam_bowel_spfy")
PROHIBITED_SOURCE_PREFIXES = ("sjogren's_syndrome_history__", "sjogren's_syndrome_disease_damage_index__", "systems_review_for_physician__", "ans__", "autonomic_nervous_system_questionnaire__")


def condition_dictionary() -> pd.DataFrame:
    rows=[]
    for c in iter_analysis_conditions():
        role = {"general_medical":"general_medical_comorbidity",
                "other_immune_mediated_systemic":"other_immune_mediated"}.get(c.condition_family,c.condition_family)
        rows.append({"condition":c.name,"display_label":c.label,"condition_family":c.condition_family,
          "clinical_category":c.clinical_category,"source_columns":"|".join(c.primary),
          "derivation_rule":("positive checkbox = documented history; blank = no documented history" if c.condition_family=="general_medical" else "general OR history OR confirmed"),
          "analysis_role":role})
    return pd.DataFrame(rows)
