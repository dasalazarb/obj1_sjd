"""Construction of analysis datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.studies._shared import enrich_transition_intervals


POPS = ("Pop1", "Pop2", "Pop3")
CORE = ["patient_id", "from_clinical_episode_id", "to_clinical_episode_id",
        "from_clinical_anchor_date", "to_clinical_anchor_date", "interval_days", "interval_years",
        "from_pop", "to_pop", "transition_pair"]
FEATURES = {
    "age": ("clinical", ["demo__age_at_visit", "ids__age_at_visit", "age_at_visit", "age"]),
    "sex": ("clinical", ["demo__sex", "ids__sex", "ids__gender", "sex", "gender"]),
    "disease_duration": ("clinical", ["time_since_diagnosis_years", "disease_duration_years"]),
    "protocol": ("clinical", ["protocol", "ids__protocol", "ids__protocol_number", "parent_protocol"]),
    "ssa": ("serology", ["sero__anti_ro_ssa__asof_value", "sero__anti_ro_ssa__known_through_episode", "sero__anti_ro_ssa__ever_positive_through_episode", "baseline_anti_ro_ssa", "anti_ro_ssa_status", "ssa_status"]),
    "ssb": ("serology", ["sero__anti_la_ssb__asof_value", "sero__anti_la_ssb__known_through_episode", "sero__anti_la_ssb__ever_positive_through_episode", "baseline_anti_la_ssb", "anti_la_ssb_status", "ssb_status"]),
    "ana": ("serology", ["sero__ana__asof_value", "sero__ana__known_through_episode", "sero__ana__ever_positive_through_episode", "baseline_ana", "ana_status"]),
    "rf": ("serology", ["sero__rf__asof_value", "sero__rf__known_through_episode", "sero__rf__ever_positive_through_episode", "baseline_rf", "rf_status"]),
    "cryoglobulinemia": ("serology", ["sero__cryoglobulinemia__asof_value", "sero__cryoglobulinemia__known_through_episode", "sero__cryoglobulinemia__ever_positive_through_episode", "baseline_cryoglobulinemia", "cryoglobulinemia_status"]),
    "essdai_total": ("essdai", ["essdai__total", "essdai_total"]),
    "esspri_total": ("esspri", ["esspri__total", "esspri_total_observed", "esspri_total"]),
    "dryness": ("esspri", ["esspri__dryness", "esspri_dryness", "dryness"]),
    "fatigue": ("esspri", ["esspri__fatigue", "esspri_fatigue", "fatigue"]),
    "pain": ("esspri", ["esspri__pain", "esspri_pain", "pain"]),
}
DOMAIN_NAMES = ("constitutional", "lymphadenopathy", "glandular", "articular",
                "cutaneous", "pulmonary", "renal", "muscular", "pns", "cns",
                "hematological", "hematologic", "biological")


def _binary(series: pd.Series) -> pd.Series:
    """Interpret explicit statuses while preserving missing/unknown values."""
    numeric = pd.to_numeric(series, errors="coerce").where(lambda x: x.isin([0, 1]))
    text = series.astype("string").str.strip().str.lower()
    mapped = text.map({"negative": 0, "neg": 0, "no": 0, "false": 0, "-": 0,
                       "positive": 1, "pos": 1, "yes": 1, "true": 1, "+": 1,
                       "inactive": 0, "active": 1})
    return numeric.fillna(mapped).astype("Float64")


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _availability(master: pd.DataFrame, resolved: dict, coverage: float) -> pd.DataFrame:
    rows = []
    requested = list(FEATURES) + [f"essdai_domain_{x}" for x in DOMAIN_NAMES]
    for feature in requested:
        item = resolved.get(feature)
        family, column = item if item else (FEATURES.get(feature, ("essdai_domain", []))[0], "")
        nonmissing = int(master[column].notna().sum()) if column else 0
        pct = nonmissing / len(master) if len(master) else 0.0
        patients = int(master.loc[master[column].notna(), "patient_id"].nunique()) if column else 0
        sufficient = bool(column and pct >= coverage)
        rows.append({"feature": feature, "family": family, "resolved_column": column,
                     "n_nonmissing": nonmissing, "pct_nonmissing": pct,
                     "n_patients": patients, "available_for_transition_model": sufficient,
                     "available_for_longitudinal_model": bool(column and patients >= 2 and nonmissing >= 4),
                     "status": "available" if column else "not_available"})
    return pd.DataFrame(rows)


def build_analytic(intervals: pd.DataFrame, master: pd.DataFrame, resolved: dict,
                   numeric_labs: list[dict] | None = None,
                   categorical_labs: list[dict] | None = None) -> pd.DataFrame:
    numeric_labs, categorical_labs = numeric_labs or [], categorical_labs or []
    lab_columns = [spec["column"] for spec in numeric_labs + categorical_labs]
    lab_columns += [spec["unit_column"] for spec in numeric_labs + categorical_labs
                    if spec["unit_column"]]
    columns = list(dict.fromkeys([column for _, column in resolved.values()] + lab_columns))
    enriched = enrich_transition_intervals(intervals, master, columns, columns)
    if not {"from_clinical_anchor_date", "to_clinical_anchor_date"}.issubset(enriched):
        dates = master[["patient_id", "clinical_episode_id", "clinical_anchor_date"]]
        for side in ("from", "to"):
            right = dates.rename(columns={"clinical_episode_id": f"{side}_clinical_episode_id",
                                          "clinical_anchor_date": f"{side}_clinical_anchor_date"})
            enriched = enriched.merge(right, on=["patient_id", f"{side}_clinical_episode_id"],
                                      how="left", validate="many_to_one")
    valid = enriched.from_pop.isin(POPS) & enriched.to_pop.isin(POPS)
    enriched = enriched.loc[valid].copy()
    if enriched.empty or (_numeric(enriched.interval_years) <= 0).any():
        if not enriched.empty:
            raise ValueError("interval_years must be positive")
    enriched["transition_pair"] = enriched.from_pop.astype(str) + " -> " + enriched.to_pop.astype(str)
    rename = {"from_esspri_total_observed": "from_esspri_total",
              "to_esspri_total_observed": "to_esspri_total"}
    enriched.rename(columns=rename, inplace=True)
    aliases = {feature: column for feature, (_, column) in resolved.items()}
    for feature in ("essdai_total", "esspri_total", "dryness", "fatigue", "pain"):
        source = aliases.get(feature)
        if source:
            fcol = "from_esspri_total" if feature == "esspri_total" else f"from_{source}"
            tcol = "to_esspri_total" if feature == "esspri_total" else f"to_{source}"
            canonical = "essdai" if feature == "essdai_total" else feature
            raw_from, raw_to = f"from_{source}", f"to_{source}"
            if feature == "essdai_total" and raw_from in enriched:
                enriched["from_essdai_total"] = enriched[raw_from]
                enriched["to_essdai_total"] = enriched[raw_to]
                fcol, tcol = "from_essdai_total", "to_essdai_total"
            elif feature == "esspri_total" and raw_from in enriched:
                enriched["from_esspri_total"] = enriched[raw_from]
                enriched["to_esspri_total"] = enriched[raw_to]
                fcol, tcol = "from_esspri_total", "to_esspri_total"
            if fcol in enriched and tcol in enriched:
                both = enriched[fcol].notna() & enriched[tcol].notna()
                enriched[f"delta_{canonical}"] = (_numeric(enriched[tcol]) - _numeric(enriched[fcol])).where(both)
                enriched[f"delta_{canonical}_per_year"] = enriched[f"delta_{canonical}"] / enriched.interval_years
                if source != canonical and feature not in ("essdai_total", "esspri_total"):
                    enriched.rename(columns={fcol: f"from_{canonical}", tcol: f"to_{canonical}"}, inplace=True)
    for spec in numeric_labs:
        lab, source = spec["lab"], spec["column"]
        fcol, tcol = f"from_lab__{lab}", f"to_lab__{lab}"
        enriched[fcol] = _numeric(enriched[f"from_{source}"])
        enriched[tcol] = _numeric(enriched[f"to_{source}"])
        both = enriched[fcol].notna() & enriched[tcol].notna()
        enriched[f"delta_lab__{lab}"] = (enriched[tcol] - enriched[fcol]).where(both)
        enriched[f"delta_per_year_lab__{lab}"] = (
            enriched[f"delta_lab__{lab}"] / enriched.interval_years)
        lab_sd = _numeric(master[source]).std()
        enriched[f"delta_z_lab__{lab}"] = (
            enriched[f"delta_lab__{lab}"] / lab_sd
            if pd.notna(lab_sd) and lab_sd > 0 else np.nan)
    for spec in categorical_labs:
        lab, source = spec["lab"], spec["column"]
        for side in ("from", "to"):
            values = enriched[f"{side}_{source}"].copy()
            normalized = values.astype("string").str.strip().str.lower()
            values = values.mask(normalized.isin(["", "unknown", "not reported",
                                                   "not_reported", "indeterminate"]))
            enriched[f"{side}_lab__{lab}"] = values
    for feature, (family, source) in resolved.items():
        if family == "essdai_domain":
            if source.endswith("_active"):
                from_value = _binary(enriched[f"from_{source}"])
                to_value = _binary(enriched[f"to_{source}"])
            else:
                from_value = _numeric(enriched[f"from_{source}"])
                to_value = _numeric(enriched[f"to_{source}"])
            both = from_value.notna() & to_value.notna()
            enriched[f"delta_{source}"] = (to_value - from_value).where(both)
    return enriched[CORE + [c for c in enriched.columns if c not in CORE]]


def add_transition_outcomes(frame: pd.DataFrame, minimum_delta_essdai: float = 5) -> pd.DataFrame:
    """Add separate phenotypic and clinically meaningful ESSDAI outcomes."""
    out = frame.copy()
    out["phenotypic_transition"] = out.from_pop.ne(out.to_pop).astype("Int64")
    delta = pd.to_numeric(out.get("delta_essdai"), errors="coerce")
    out["clinically_meaningful_essdai_worsening"] = delta.ge(minimum_delta_essdai).where(delta.notna()).astype("boolean")
    # Persistence is knowable only when the immediately following interval is observed.
    ordered = out.sort_values(["patient_id", "from_clinical_anchor_date", "to_clinical_anchor_date"])
    next_from = ordered.groupby("patient_id").from_pop.shift(-1)
    next_to = ordered.groupby("patient_id").to_pop.shift(-1)
    contiguous = ordered.to_pop.eq(next_from)
    changed = ordered.from_pop.ne(ordered.to_pop)
    status = pd.Series("not_evaluable", index=ordered.index, dtype="string")
    status.loc[changed & contiguous & next_to.eq(ordered.to_pop)] = "sustained"
    status.loc[changed & contiguous & next_to.ne(ordered.to_pop)] = "reverted"
    status.loc[~changed] = "not_applicable"
    out["sustained_status"] = status.reindex(out.index)
    return out


def transition_counts(frame: pd.DataFrame) -> pd.DataFrame:
    rows = frame.groupby(["from_pop", "to_pop"], observed=False).agg(
        n_intervals=("patient_id", "size"), n_patients=("patient_id", "nunique")).reset_index()
    rows["transition_pair"] = rows.from_pop.astype(str) + " -> " + rows.to_pop.astype(str)
    rows["transition_type"] = np.where(rows.from_pop.eq(rows.to_pop), "stability", "directional_transition")
    rows["pct_within_origin"] = rows.n_intervals / rows.groupby("from_pop").n_intervals.transform("sum")
    return rows


def _transition_pairs() -> list[str]:
    return [f"{origin} -> {destination}" for origin in POPS for destination in POPS]
