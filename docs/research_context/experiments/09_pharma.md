# Pharma and translational evidence

Reconstruction: 2026-12-18. Stages 00–05, clinical state evolution, clinical biology and treatment documentation.

Status codes: see [master register](../EXPERIMENTS.md). A design row is not a claim of an executed run. Metrics and clinical results require the original authorized run evidence.

| ID | Question / experiment | Design and comparisons | Status / evidence |
|---|---|---|---|
| PH-001 | Lab observability and candidate generation | Pharma 00 lab inventory, source priority, observed representation and downstream eligibility; retain source dates, units and audit | I; c7c7091bf, 76508615e |
| PH-002 | Transition cohort and candidate exposures | Pharma 01 canonical adjacent positive-duration intervals; source/destination Pop, dated laboratory history and documented treatments; age-adjusted sensitivity | I; 54ac16d8, dcb070978 |
| PH-003 | Transition associations | Route-specific associations and ordinal-domain comparisons; support, separations, candidate selection and multiplicity; historical mechanisms scripts | I; 540b1a2dc, 6c4833498 |
| PH-004 | Multistate biomarker models | Pharma 03 biomarkers, rate model and route-level support, traceability and separate BH families | I; ded1e9c2a, cb081c50b |
| PH-005 | Observed POP1 conversion and risk | Stage 05 ever-POP1 by basal Pop, KM first detection, reverse KM, midpoint and first classifiable Pop sensitivity; Aalen–Johansen gated on verified death | I; Stage 05 guide |
| PH-006 | Transition profiles and drivers | Nine routes; serology, domains activation/resolution and co-occurrence, symptom changes; tied/no-change PROs separated | I; Stage 05 guide |
| PH-007 | Score decomposition and ablation | Complete paired ordinal-panel concordance with total; leave biological/hematological domain out, modified ≥5 threshold and continuous change on same sample | I; Stage 05 guide |
| PH-008 | Biomarker correlations | Pop-specific Spearman, index vs longitudinal means, within-person centered paired values, patient bootstrap, separate BH families | I; Stage 05 guide |
| PH-009 | Absolute risk across biomarker levels | P25/P75, fixed median age, first arrival vs occupation, horizon/route support; clustered bootstrap of patients | I; Stage 05 guide |
| PH-010 | Treatment confounding sensitivity | Documented mentions vs active/past/unexposed; adjusted MCV Poisson with offset and clustered SE on matched complete sample only when exposure and support valid | I/B when exposure unverified |
| PH-011 | Eligibility proxy and trajectories | SSA timing, ever status vs index, no measurement separate; recurrent/sustained/other conversions, Pop1 departure/return, support and distinct dates | I; Stage 05 guide |
| PH-012 | Pretransition biomarker trends | Pop2 landmark, horizon-matched controls, pre-event/pseudoindex measurements and ≥3 dates for slopes; no future leakage | I; Stage 05 guide |
| PH-013 | Specimen and feasibility evidence | Restricted CTDB inventory, validated dates/specimen linkage, separate HV denominator and no invented zero for missing inventory | I/B if inputs unavailable |
| PH-014 | Manuscript-oriented refinements | Threshold/state change by elapsed interval; focused candidate models and modified score endpoints if prespecified, check overlap with PH-005/007/010 | P; further protocol review |

## Interpretation and evidence closure
- Stage 05 prerequires consistent canonical producer hashes and recalculated support. Distinguish first-event hazard/cumulative incidence, interval rate, occupation, documentation and confirmed exposure. No causal treatment effect or trial eligibility is established.
- Retrieve Stage 00–05 summaries, configs, output manifests, model support and QC from authorized storage; no clinical effect estimate transcribed.

## Sources
- [Stage 05 guide](../../studies/pharma/README_stage05.md)
- [Pharma 05 implementation](https://github.com/dasalazarb/obj1_sjd/commit/79197faaf)
- [Project README](../../../README.md)
