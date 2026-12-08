#!/usr/bin/env python3
"""Main longitudinal Pharma analysis of transitions between Pop1, Pop2 and Pop3.

The analysis consumes the frozen integrated episode master and the canonical
adjacent-episode intervals.  Effects are associations (not causal effects), and
all transition covariates are taken exclusively from the FROM episode.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import common
from src.semantic_harmonization.study_input import active_study_input
from src._internal.studies.pharma._semantic_input import publish_provenance, study_name
from src.studies._shared import (
    create_study_dirs,
    load_parquet,
    validate_integrated_dataset,
    validate_transition_intervals,
)

from src._internal.studies.pharma._01_run_pharma_main.datasets import (
    add_transition_outcomes,
    _availability,
    _binary,
    build_analytic,
    CORE,
    DOMAIN_NAMES,
    FEATURES,
    _numeric,
    POPS,
    transition_counts,
    _transition_pairs,
)
from src._internal.studies.pharma._01_run_pharma_main.figures import (
    make_plots,
    _plot_heatmap,
    _plot_longitudinal_trajectory,
    _save,
)
from src._internal.studies.pharma._01_run_pharma_main.inputs import (
    DEFAULT_LAB_PROFILE,
    _lab_specs,
    load_config,
    load_lab_profile,
    _profile_column,
    _resolve,
)
from src._internal.studies.pharma._01_run_pharma_main.laboratories import (
    _bh_adjust,
    _change_table,
    lab_availability,
    lab_changes_by_transition,
    lab_reference_transitions,
    lab_transition_associations,
    _lab_unit,
    _serology,
)
from src._internal.studies.pharma._01_run_pharma_main.models import (
    longitudinal_models,
    ml_feasibility,
    transition_associations,
)


def run(args: argparse.Namespace) -> None:
    config = load_config(args.config); coverage = float(config["coverage"]["minimum_feature_coverage"])
    selected = active_study_input()
    integrated, lab_profile = args.integrated, args.lab_profile
    if selected:
        integrated = selected.select("integrated", integrated, default=common.EFFECTIVE_LONGITUDINAL_PARQUET)
        selected.select("pharma_profile", lab_profile, default=DEFAULT_LAB_PROFILE)
        lab_profile = selected.require("pharma_profile")
    else:
        integrated = common.resolve_effective_longitudinal_input(integrated)
    dirs = create_study_dirs(study_name("pharma/01_run_pharma_main", selected))
    logging.basicConfig(filename=dirs["logs"] / "01_run_pharma_main.log", level=logging.INFO, force=True)
    master, intervals = load_parquet(integrated), load_parquet(args.transitions)
    validate_integrated_dataset(master); validate_transition_intervals(intervals, master)
    profile = load_lab_profile(lab_profile)
    numeric_labs = _lab_specs(profile, master, "numeric_longitudinal")
    categorical_labs = _lab_specs(profile, master, "categorical_longitudinal")
    resolved, domain_sources = _resolve(master)
    availability = _availability(master, resolved, coverage)
    analytic = build_analytic(intervals, master, resolved, numeric_labs, categorical_labs)
    analytic = add_transition_outcomes(
        analytic, float(config["strict_systemic_worsening"]["minimum_delta_essdai"]))
    analytic.to_parquet(dirs["analytic"] / "01_pharma_transition_intervals.parquet", index=False)
    diagnostics = transition_associations(analytic, availability, resolved, config)
    associations = diagnostics.drop(columns=["n_exposed_events", "n_unexposed_events",
                                               "n_exposed_nonevents", "n_unexposed_nonevents"])
    essdai = _change_table(analytic, {"ESSDAI total": "essdai"})
    esspri = _change_table(analytic, {"ESSPRI total": "esspri_total"})
    components = _change_table(analytic, {"ESSPRI total": "esspri_total",
                                          "dryness": "dryness", "fatigue": "fatigue", "pain": "pain"})
    domain_map = {source: source for source in domain_sources}
    domains = _change_table(analytic, domain_map).rename(columns={"variable": "domain"})
    if not domains.empty:
        domains["from_summary"] = domains.from_median; domains["to_summary"] = domains.to_median
        domains["change_summary"] = domains.median_change
        domains = domains[["transition_pair", "domain", "n_paired", "from_summary", "to_summary", "change_summary", "median_change"]]
    lab_available = lab_availability(analytic, numeric_labs + categorical_labs, config)
    labs = lab_changes_by_transition(analytic, numeric_labs)
    lab_diagnostics = lab_transition_associations(analytic, numeric_labs, config)
    lab_associations = lab_diagnostics.copy()
    lab_reference = lab_reference_transitions(analytic, categorical_labs)
    serology = _serology(analytic, resolved)
    feasibility = ml_feasibility(analytic, availability, config)
    longitudinal = longitudinal_models(master, resolved)
    tables = {"01_pharma_feature_availability.csv": availability,
              "01_pharma_transition_counts.csv": transition_counts(analytic),
              "01_pharma_transition_associations.csv": associations,
              "01_pharma_transition_model_diagnostics.csv": diagnostics,
              "01_pharma_essdai_change_by_transition.csv": essdai.drop(columns="variable", errors="ignore"),
              "01_pharma_essdai_domains_change_by_transition.csv": domains,
              "01_pharma_esspri_change_by_transition.csv": esspri.drop(columns="variable", errors="ignore"),
              "01_pharma_esspri_components_change_by_transition.csv": components,
              "01_pharma_lab_availability.csv": lab_available,
              "01_pharma_lab_changes_by_transition.csv": labs,
              "01_pharma_lab_transition_associations.csv": lab_associations,
              "01_pharma_lab_transition_model_diagnostics.csv": lab_diagnostics,
              "01_pharma_lab_reference_transitions.csv": lab_reference,
              "01_pharma_serology_status_by_transition.csv": serology,
              "01_pharma_ml_feasibility.csv": feasibility,
              "01_pharma_longitudinal_models.csv": longitudinal}
    for name, table in tables.items(): _save(table, dirs["tables"] / name)
    made = set() if args.dry_run else make_plots(
        analytic, associations, essdai, domains, components, labs, master, resolved, dirs["figures"])
    publish_provenance(selected, dirs["analytic"], ("01_pharma_transition_intervals.parquet",))
    publish_provenance(selected, dirs["tables"], ("01_pharma_transition_associations.csv",
                                                  "01_pharma_lab_transition_associations.csv"))
    order = ["01_pharma_feature_availability.csv", "01_pharma_transition_associations.csv",
             "01_pharma_transition_model_diagnostics.csv",
             "01_pharma_transition_associations_forest.pdf", "01_pharma_essdai_change_by_transition.csv",
             "01_pharma_essdai_change_by_transition.pdf", "01_pharma_essdai_domains_change_by_transition.csv",
             "01_pharma_essdai_domains_heatmap.pdf", "01_pharma_esspri_change_by_transition.csv",
             "01_pharma_esspri_components_change_by_transition.csv", "01_pharma_esspri_components_heatmap.pdf",
             "01_pharma_lab_availability.csv", "01_pharma_lab_changes_by_transition.csv",
             "01_pharma_lab_change_heatmap.pdf", "01_pharma_lab_transition_associations.csv",
             "01_pharma_lab_transition_model_diagnostics.csv", "01_pharma_lab_reference_transitions.csv",
             "01_pharma_serology_status_by_transition.csv", "01_pharma_ml_feasibility.csv",
             "01_pharma_longitudinal_models.csv", "01_pharma_essdai_longitudinal_trajectory.pdf",
             "01_pharma_esspri_longitudinal_trajectory.pdf"]
    print("ORDER TO REVIEW PHARMA MAIN OUTPUTS\n")
    for number, name in enumerate(order, 1):
        available = name in tables or name in made
        print(f"{number}. {name}" + ("" if available else " — NOT AVAILABLE"))
    print(f"\nAnalytic dataset:\n{len(order) + 1}. 01_pharma_transition_intervals.parquet")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrated", type=Path, default=common.EFFECTIVE_LONGITUDINAL_PARQUET)
    parser.add_argument("--transitions", type=Path, default=common.POP_TRANSITION_INTERVALS_PARQUET)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--lab-profile", type=Path, default=DEFAULT_LAB_PROFILE)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
