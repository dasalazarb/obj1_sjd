#!/usr/bin/env python3
"""ITEMS 4.1/4.2 — canonical longitudinal glandular overlap analysis.

Phenotypes are derived exactly once on the authoritative clinical-visit spine.
Every baseline, prevalence, incidence, and association result is subsequently
computed from that episode-level product; this module never reconstructs visits
or chooses a baseline from dates.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import common  # noqa: E402
from src.derivations.overlap_flags import GLANDULAR_COLS

LOG = logging.getLogger(__name__)
from src._internal.block_A._06_overlap_glandular.associations import (
    associations,
    _bh_fdr,
    binary_exposure_domain_associations,
    _ratio_ci,
    _wilson,
)
from src._internal.block_A._06_overlap_glandular.figures import (
    make_figures,
    make_glandular_figures,
    make_sensitivity_figures,
)
from src._internal.block_A._06_overlap_glandular.incidence import (
    DAY_PER_YEAR,
    domain_incidence,
    global_incidence,
)
from src._internal.block_A._06_overlap_glandular.inputs import (
    derive_episode_level,
    normalize_spine,
    read_table,
    SPINE_COLUMNS,
    validate_spine,
)
from src._internal.block_A._06_overlap_glandular.qc import qc_summary
from src._internal.block_A._06_overlap_glandular.sensitivity import (
    add_sensitivity_phenotypes,
    burden_analyses,
    completeness_baseline_comparison,
    completeness_domain_comparison,
    completeness_followup,
    component_associations,
    _continuous_summary,
    glandular_burden_distribution,
    GLANDULAR_COMPONENT_COLS,
    glandular_component_prevalence,
    GLANDULAR_COMPONENTS,
    leave_one_domain_out,
    NO_BIO_HEME_DOMAINS,
    _poisson_burden_result,
)
from src._internal.block_A._06_overlap_glandular.summaries import (
    baseline_summary,
    overlap_summary,
    pct,
    STATUS_ORDER,
    visit_summaries,
)


def run(
    input_path: Path, intermediate_dir: Path, table_dir: Path, figure_dir: Path
) -> None:
    source = read_table(input_path)
    episodes = add_sensitivity_phenotypes(derive_episode_level(source))
    baseline = episodes[episodes.is_clinical_baseline.eq(True)].copy()  # noqa: E712
    strict_known = baseline.glandular_objective_eye_active.notna() & baseline.glandular_objective_mouth_active.notna()
    baseline["objective_glandular_complete_case"] = pd.Series(pd.NA, index=baseline.index, dtype="boolean")
    baseline.loc[strict_known, "objective_glandular_complete_case"] = (
        baseline.loc[strict_known, "glandular_objective_eye_active"].astype(bool)
        | baseline.loc[strict_known, "glandular_objective_mouth_active"].astype(bool)
    )
    baseline["objective_glandular_complete_case_evaluable"] = strict_known.astype("boolean")
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    episodes.to_parquet(
        intermediate_dir / "06_overlap_episode_level.parquet", index=False
    )
    episodes.to_csv(intermediate_dir / "06_overlap_episode_level.csv", index=False)
    phenotype_audit_cols = [
        "sicca_active",
        "sicca_evaluable",
        "glandular_eye_dryness_active",
        "glandular_mouth_dryness_active",
        "glandular_objective_eye_active",
        "glandular_objective_mouth_active",
        "glandular_salivary_gland_swelling_active",
        "glandular_active",
        "glandular_evaluable",
        "objective_glandular_dysfunction_active",
        "objective_glandular_dysfunction_evaluable",
        "objective_or_swelling_glandular_active",
        "objective_or_swelling_glandular_evaluable",
        "objective_glandular_complete_case",
        "objective_glandular_complete_case_evaluable",
        "n_glandular_manifestations_active",
        "extraglandular_active",
        "extraglandular_evaluable",
        "overlap_active",
        "overlap_evaluable",
        "overlap_status",
        "active_extraglandular_domains",
        "n_extraglandular_domains_active",
        "n_extraglandular_domains_active_no_bio_heme",
        "glandular_phenotype_complete",
    ]
    source_audit_cols = [col for col in GLANDULAR_COLS.values() if col in baseline]
    audit_cols = (
        SPINE_COLUMNS[:5]
        + SPINE_COLUMNS[5:8]
        + source_audit_cols
        + phenotype_audit_cols
    )
    baseline[audit_cols].to_csv(
        intermediate_dir / "06_overlap_baseline_patient_audit.csv", index=False
    )
    qc_summary(source, episodes, baseline).to_csv(
        intermediate_dir / "06_overlap_qc_summary.csv", index=False
    )
    visits, domains = visit_summaries(episodes)
    baseline_summary(baseline).to_csv(
        table_dir / "06_overlap_baseline.csv", index=False
    )
    visits.to_csv(table_dir / "06_overlap_by_clinical_visit_number.csv", index=False)
    domains.to_csv(
        table_dir / "06_extraglandular_domains_by_clinical_visit_number.csv",
        index=False,
    )
    domain_incidence(episodes, baseline).to_csv(
        table_dir / "06_incident_extraglandular_domains.csv", index=False
    )
    global_incidence(episodes, baseline).to_csv(
        table_dir / "06_incident_extraglandular.csv", index=False
    )
    associations(baseline).to_csv(
        table_dir / "06_pairwise_domain_associations_clinical_baseline.csv", index=False
    )
    prevalence = glandular_component_prevalence(baseline)
    burden_distribution = glandular_burden_distribution(baseline)
    objective = binary_exposure_domain_associations(
        baseline, "objective_glandular_dysfunction_active",
        "objective_glandular_dysfunction_evaluable", "objective glandular dysfunction", "primary"
    )
    components = component_associations(baseline)
    objective_or_swelling = binary_exposure_domain_associations(
        baseline, "objective_or_swelling_glandular_active",
        "objective_or_swelling_glandular_evaluable", "objective dysfunction or swelling", "sensitivity"
    )
    strict = binary_exposure_domain_associations(
        baseline, "objective_glandular_complete_case",
        "objective_glandular_complete_case_evaluable", "objective complete case", "sensitivity"
    )
    burden_summary, burden_correlation, burden_model = burden_analyses(baseline)
    no_bio_heme_correlation, no_bio_heme_model = _poisson_burden_result(
        baseline,
        "n_extraglandular_domains_active_no_bio_heme",
        "9 domains excluding Biological and Hematologic",
    )
    completeness_baseline = completeness_baseline_comparison(baseline)
    completeness_domains = completeness_domain_comparison(baseline)
    completeness_followup_table = completeness_followup(episodes, baseline)
    leave_one_out = leave_one_domain_out(baseline)
    prevalence.to_csv(table_dir / "06_glandular_component_prevalence_baseline.csv", index=False)
    burden_distribution.to_csv(table_dir / "06_glandular_burden_distribution_baseline.csv", index=False)
    objective.to_csv(table_dir / "06_objective_glandular_domain_associations_baseline.csv", index=False)
    components.to_csv(table_dir / "06_glandular_component_domain_associations_baseline.csv", index=False)
    objective_or_swelling.to_csv(table_dir / "06_objective_or_swelling_domain_associations_sensitivity.csv", index=False)
    strict.to_csv(table_dir / "06_objective_complete_case_domain_associations_sensitivity.csv", index=False)
    burden_summary.to_csv(table_dir / "06_glandular_vs_extraglandular_burden_summary.csv", index=False)
    burden_correlation.to_csv(table_dir / "06_glandular_extraglandular_burden_correlation.csv", index=False)
    burden_model.to_csv(table_dir / "06_glandular_extraglandular_burden_model.csv", index=False)
    no_bio_heme_correlation.to_csv(
        table_dir / "06_glandular_extraglandular_burden_no_bio_heme_correlation.csv", index=False
    )
    no_bio_heme_model.to_csv(
        table_dir / "06_glandular_extraglandular_burden_no_bio_heme_model.csv", index=False
    )
    completeness_baseline.to_csv(
        table_dir / "06_glandular_completeness_comparison_baseline.csv", index=False
    )
    completeness_domains.to_csv(
        table_dir / "06_glandular_completeness_extraglandular_domains.csv", index=False
    )
    completeness_followup_table.to_csv(
        table_dir / "06_glandular_completeness_followup.csv", index=False
    )
    leave_one_out.to_csv(
        table_dir / "06_glandular_burden_leave_one_eg_domain_out.csv", index=False
    )
    leave_one_out.rename(columns={"excluded_domain": "analysis"}).assign(
        analysis=lambda x: x.analysis.map(
            lambda value: "Primary all EG domains" if value == "NONE" else f"Exclude {value}"
        )
    )[["analysis", "n_complete", "spearman_rho", "spearman_p", "exp_beta", "CI_95_lower", "CI_95_upper", "model_p"]].to_csv(
        table_dir / "06_glandular_burden_robustness_summary.csv", index=False
    )
    make_figures(visits, domains, figure_dir)
    make_glandular_figures(baseline, prevalence, burden_distribution, objective, components, figure_dir)
    make_sensitivity_figures(baseline, leave_one_out, figure_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=common.CLINICAL_VISIT_SPINE_PARQUET
    )
    parser.add_argument(
        "--intermediate-dir", type=Path, default=common.BLOCKA_INTERMEDIATE_DATA_DIR / "06_overlap_glandular"
    )
    parser.add_argument("--table-dir", type=Path, default=common.BLOCKA_TABLES_DIR / "06_overlap_glandular")
    parser.add_argument(
        "--figure-dir", type=Path, default=common.OUTPUTS_DIR / "figures" / "block_A" / "06_overlap_glandular"
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level)
    run(args.input, args.intermediate_dir, args.table_dir, args.figure_dir)


if __name__ == "__main__":
    main()
