"""Publication of analysis products."""

from __future__ import annotations

from config import ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS
from .endpoints import (
    absolute_change_state_crosstab,
    build_patient_absolute_change_endpoints,
    reconcile_absolute_change_endpoints,
    summarize_absolute_change_endpoints,
    summarize_worsening_by_baseline_state,
)
from .figures import (
    plot_absolute_change_summary,
    plot_ever_vs_last_worsening,
    plot_ever_worsening_trajectories,
    plot_individual_absolute_change_trajectories,
)
from .qc import (
    absolute_change_eligibility_qc,
    absolute_change_invariants_qc,
    absolute_change_refinement_qc,
)
from .sensitivity import (
    summarize_baseline_change_opportunity,
    summarize_observation_opportunity_sensitivity,
)


def write_absolute_change_outputs(df, legacy, tables, figures, qc, analytic):
    endpoints = build_patient_absolute_change_endpoints(df)
    summary = summarize_absolute_change_endpoints(endpoints)
    reconciliation = reconcile_absolute_change_endpoints(endpoints)
    crosstab = absolute_change_state_crosstab(endpoints)
    compact = summarize_worsening_by_baseline_state(endpoints)
    absolute_change_eligibility_qc(df, endpoints).to_csv(qc/"13_essdai_delta_eligibility_qc.csv", index=False)
    checks = absolute_change_invariants_qc(df, endpoints, legacy, summary, reconciliation, crosstab, compact, hard_fail=False)
    checks.to_csv(qc/"13_essdai_delta_invariants_qc.csv", index=False)
    sensitivity = summarize_observation_opportunity_sensitivity(endpoints)
    opportunity = summarize_baseline_change_opportunity(endpoints)
    refinement = absolute_change_refinement_qc(endpoints, sensitivity, opportunity, reconciliation, hard_fail=False)
    refinement.to_csv(qc/"13_essdai_refinement_qc.csv", index=False)
    if checks.status.eq("fail").any():
        raise ValueError("Absolute-change integrity failure; inspect 13_essdai_delta_invariants_qc.csv")
    if refinement.status.eq("fail").any():
        raise ValueError("Absolute-change refinement failure; inspect 13_essdai_refinement_qc.csv")
    endpoints.to_parquet(analytic/"13_essdai_patient_delta_endpoints.parquet", index=False)
    for name, data in (("delta_threshold_summary", summary), ("worsening_by_baseline_state", compact),
                       ("ever_vs_last_reconciliation", reconciliation), ("baseline_last_state_by_delta", crosstab),
                       ("observation_opportunity_sensitivity", sensitivity), ("baseline_change_opportunity", opportunity)):
        data.to_csv(tables/f"13_essdai_{name}.csv", index=False)
    plot_absolute_change_summary(summary, figures/"13_essdai_delta_by_baseline_state.pdf")
    plot_ever_vs_last_worsening(summary, figures/"13_essdai_ever_vs_last_worsening.pdf")
    for k in ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS:
        plot_individual_absolute_change_trajectories(df, endpoints, k, figures/f"13_essdai_individual_trajectories_delta{k}.pdf")
        plot_ever_worsening_trajectories(df, endpoints, k, figures/f"13_essdai_individual_trajectories_ever_worsening_delta{k}.pdf")
