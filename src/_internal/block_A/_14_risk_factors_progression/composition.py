"""ESSDAI domain composition and related audits."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from config import ESSDAI_DOMAIN_WEIGHTS
from src._internal.block_A import _13_disease_activity_progression as step13
from .contracts import COMPOSITION_RULE_VERSION, COMPOSITION_TOLERANCE, DOMAINS, ESSDAI, KEYS
from .predictors import domain_values


def canonical_domain_weights():
    """Reuse config weights with exactly the verified Step 13 domain spellings."""
    aliases = {"gland_swell": "glandular", "neuro_periph": "pns"}
    weights = {aliases.get(name, name): weight for name, weight in ESSDAI_DOMAIN_WEIGHTS.items()}
    if set(weights) != set(DOMAINS) or len(weights) != len(ESSDAI_DOMAIN_WEIGHTS):
        raise ValueError("ESSDAI weight/domain mapping disagrees with canonical Step 13 domains")
    return weights


def derive_domain_composition_side(frame, side, registry):
    """Fail closed on both sides; upstream versions are never inferred from equality.

    No available manifest in the current producer contract certifies partial
    panels. Require all 12 evaluable scores to reconstruct the recorded total.
    Raw contributions remain available for audit, including rejected subtractions.
    """
    if side not in {"from", "to"}:
        raise ValueError("Composition side must be from or to")
    out = frame.copy()
    weights = canonical_domain_weights()
    total = pd.to_numeric(out[side + "_essdai"], errors="coerce").astype(float)
    scores = pd.DataFrame({d: pd.to_numeric(out[side + "_domain_" + d], errors="coerce").astype(float) for d in DOMAINS})
    complete = scores.isin([0, 1, 2, 3]).all(axis=1)
    weighted = scores.mul(pd.Series(weights))
    reconstructed = weighted.sum(axis=1, min_count=len(DOMAINS))
    concordant = complete & total.notna() & np.isclose(total, reconstructed, atol=COMPOSITION_TOLERANCE, rtol=0)
    mismatch = complete & total.notna() & ~concordant
    category = pd.Series("complete_panel_concordant", index=out.index)
    category.loc[mismatch] = "complete_panel_discordant"
    category.loc[~complete] = "incomplete_panel"
    category.loc[total.isna()] = "missing_total"
    out[side + "_complete_domain_panel"] = complete
    out[side + "_reconstructed_essdai"] = reconstructed
    out[side + "_total_minus_reconstructed"] = total - reconstructed
    out[side + "_composition_concordant"] = concordant
    out[side + "_composition_category"] = category
    specs = {s.name.removeprefix("domain_"): s for s in registry if s.family == "essdai_domain"}
    out[side + "_composition_complete_panel"] = complete
    out[side + "_composition_total_delta"] = (total - reconstructed).where(complete & total.notna())
    out[side + "_composition_complete_panel_discordant"] = mismatch
    out[side + "_composition_complete_concordant"] = complete & total.notna() & ~mismatch
    version = out.get(side + "_essdai_version", pd.Series(pd.NA, index=out.index)).astype("string")
    total_version = out.get(side + "_essdai_total_version", pd.Series(pd.NA, index=out.index)).astype("string")
    incompatible = (version.notna() & total_version.notna() & version.ne(total_version)).fillna(False).astype(bool)
    qc, audit = [], []
    for domain, weight in weights.items():
        ordinal = scores[domain]
        contribution = weight * ordinal
        other = total - contribution
        known = total.notna() & ordinal.notna()
        invalid_ordinal = ordinal.notna() & ~ordinal.isin([0, 1, 2, 3])
        invalid_value = known & (~np.isfinite(other) | other.lt(0) | invalid_ordinal)
        valid = known & ~invalid_value & concordant
        domain_category = category.copy()
        domain_category.loc[invalid_value] = "invalid_subtraction"
        domain_category.loc[ordinal.isna()] = "missing_target_domain"
        domain_category.loc[total.isna()] = "missing_total"
        out[side + "_domain_weighted_contribution_raw_" + domain] = contribution
        out[side + "_domain_contribution_" + domain] = contribution.where(valid)
        out[side + "_essdai_other_domains_" + domain] = other.where(valid)
        out[side + "_composition_category_" + domain] = domain_category
        qc.append({"side": side, "domain": domain, "domain_weight": weight,
            "source_columns": json.dumps([ESSDAI, specs[domain].time_varying_column if domain in specs else None]),
            "n_intervals": len(out), "n_available": int(valid.sum()),
            "n_missing_total_or_domain": int((~known).sum()),
            "n_invalid_subtraction": int(invalid_value.sum()),
            "n_complete_panel_total_mismatch": int(mismatch.sum()),
            "n_incomplete_panels": int((~complete).sum()),
            "n_complete_panel_concordant": int(concordant.sum()),
            "rule_version": COMPOSITION_RULE_VERSION,
            "support_reason": "invalid or missing composition excluded; no correction/imputation",
            "composition_provenance_manifest_present": False,
            "comparison_scope": "complete evaluable concordant panels only; partial panels excluded"})
    return out, pd.DataFrame(qc)


def derive_other_domain_adjustments(intervals, registry):
    out, from_qc = derive_domain_composition_side(intervals, "from", registry)
    out, to_qc = derive_domain_composition_side(out, "to", registry)
    return out, pd.concat([from_qc, to_qc], ignore_index=True)


def composition_episode_audit(df, registry, variable_registry=None):
    """Audit unique canonical episodes, never interval copies or corrected totals."""
    fields = KEYS + ["clinical_anchor_date", "clinical_visit_number"]
    fields += [c for c in ("source_protocol", "_essdai_total_version", "_essdai_version", "_essdai_domain_version",
                          "essdai_total_source", "_essdai_resolution_method") if c in df]
    audit = df[fields].copy()
    side = pd.DataFrame({"from_essdai": df[ESSDAI]}, index=df.index)
    for domain in DOMAINS:
        side["from_domain_" + domain] = domain_values(df, domain)
    composition, _ = derive_domain_composition_side(side, "from", registry)
    audit["essdai_total"] = df[ESSDAI]
    for domain in DOMAINS:
        audit["domain_" + domain] = side["from_domain_" + domain]
        audit["weighted_" + domain] = composition["from_domain_weighted_contribution_raw_" + domain]
    for target, source in (("reconstructed_essdai", "reconstructed_essdai"),
                           ("total_minus_reconstructed", "total_minus_reconstructed"),
                           ("complete_domain_panel", "complete_domain_panel"),
                           ("composition_concordant", "composition_concordant"),
                           ("composition_category", "composition_category")):
        audit[target] = composition["from_" + source]
    audit["absolute_difference"] = audit.total_minus_reconstructed.abs()
    negative = pd.DataFrame({d: audit["weighted_" + d].gt(audit.essdai_total) for d in DOMAINS})
    audit["articular_negative_subtraction"] = negative.articular
    audit["any_negative_target_subtraction"] = negative.any(axis=1)
    audit["essdai_total_producer"] = "01_pop_distribution.py"
    audit["domain_producer"] = "06_overlap_glandular.py"
    audit["producer_evidence"] = "Step 10 producer contract; runtime registry unavailable"
    if variable_registry is not None and {"public_variable", "producer_script"}.issubset(variable_registry):
        mapping = variable_registry.dropna(subset=["public_variable", "producer_script"])
        mapping = mapping.groupby("public_variable").producer_script.agg(lambda s: ";".join(sorted(set(map(str, s)))))
        if ESSDAI in mapping.index:
            audit["essdai_total_producer"] = mapping.loc[ESSDAI]
        columns = [s.time_varying_column for s in registry if s.family == "essdai_domain" and s.time_varying_column]
        producers = sorted(set(mapping.loc[c] for c in columns if c in mapping.index))
        if producers:
            audit["domain_producer"] = ";".join(producers)
        audit["producer_evidence"] = "10_variable_registry.csv and Step 10 producer contract"
    # Version fields are retained only when supplied upstream, never inferred.
    for original, target in (("_essdai_total_version", "essdai_total_version"), ("_essdai_domain_version", "domain_version")):
        if original in audit:
            audit[target] = audit[original]
    audit["provenance_status"] = "same_version_not_certified; complete_concordance_required"
    return audit


def composition_discordance_summary(audit):
    rows = []
    dimensions = {"composition_category": audit.composition_category,
        "total_minus_reconstructed": audit.total_minus_reconstructed,
        "absolute_difference": audit.absolute_difference,
        "clinical_visit_number": audit.clinical_visit_number,
        "calendar_year": pd.to_datetime(audit.clinical_anchor_date).dt.year,
        "essdai_total_state": step13.classify_essdai_series(audit.essdai_total),
        "articular_active": audit.domain_articular.gt(0).where(audit.domain_articular.notna()),
        "articular_negative_subtraction": audit.articular_negative_subtraction,
        "any_negative_target_subtraction": audit.any_negative_target_subtraction,
        "essdai_total_producer": audit.essdai_total_producer,
        "domain_producer": audit.domain_producer}
    for column in ("source_protocol", "essdai_total_version", "domain_version"):
        if column in audit:
            dimensions[column] = audit[column]
    for domain in DOMAINS:
        values = audit["domain_" + domain]
        dimensions[domain + "_active"] = values.gt(0).where(values.notna())
    for scope, frame in (("all_episodes", audit), ("discordant_episodes", audit.loc[audit.composition_category.eq("complete_panel_discordant")])):
        for dimension, values in dimensions.items():
            for value, count in values.loc[frame.index].value_counts(dropna=False).items():
                rows.append({"scope": scope, "dimension": dimension, "value": str(value), "n_episodes": int(count)})
    return pd.DataFrame(rows, columns=["scope", "dimension", "value", "n_episodes"])


def composition_snapshot(audit):
    discordant = audit.composition_category.eq("complete_panel_discordant")
    return {"n_episodes_audited": len(audit), "n_complete_panels": int(audit.complete_domain_panel.sum()),
        "n_concordant": int(audit.composition_concordant.sum()), "n_discordant": int(discordant.sum()),
        "n_incomplete_panels": int((~audit.complete_domain_panel).sum()),
        "delta_distribution": {str(k): int(v) for k, v in audit.loc[discordant, "total_minus_reconstructed"].value_counts().sort_index().items()},
        "n_articular_negative_subtractions": int(audit.articular_negative_subtraction.sum())}


def build_leave_source_domain_qc(intervals):
    rows = []
    for domain in DOMAINS:
        fr = intervals["from_essdai_other_domains_" + domain].notna()
        to = intervals["to_essdai_other_domains_" + domain].notna()
        rows.append({"domain": domain, "n_intervals": len(intervals), "n_valid_from": int(fr.sum()),
            "n_valid_to": int(to.sum()), "n_valid_both": int((fr & to).sum()),
            "n_excluded_from": int((~fr).sum()), "n_excluded_to": int((~to).sum()),
            "n_complete_both_patients": int(intervals.loc[fr & to, "patient_id"].nunique()),
            "composition_requirement": "complete evaluable concordant panels on FROM and TO",
            "primary_bh_eligible": False, "rule_version": COMPOSITION_RULE_VERSION})
    return pd.DataFrame(rows)
