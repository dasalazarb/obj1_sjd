# Characteristics associated with subsequent progression

Reconstruction: 2026-12-18. Step 14 and historical comorbidity/transition association designs.

Status codes: see [master register](../EXPERIMENTS.md). A design row is not a claim of an executed run. Metrics and clinical results require the original authorized run evidence.

| ID | Question / experiment | Design and comparisons | Status / evidence |
|---|---|---|---|
| AF-001 | Comorbidities and later progression | Historical PMH grouping/selection, SAiD/non-SAiD changes, event support and progression threshold revisions | H/I; f2d2520d, 80620b98, dffa8a9d |
| AF-002 | Baseline clinical and lab predictors | Official baseline Cox first-observed event and trajectory models, guarded chronological lab windows and eligible outcomes | D/I; Step 14 |
| AF-003 | Lagged longitudinal predictors | Adjacent episode exposure before outcome, patient-clustered Gaussian GEE, adjustment and time windows | D/I; Step 14 |
| AF-004 | Incident domain and cross-domain models | Baseline/domain-specific risk sets, support-gated exploratory cross-domain associations; score coupling controls | D/I; Step 14 |
| AF-005 | Explain-why extension audit | Availability/feasibility only versus model fit; record gate and missing sources | I; historical audit-only design |
| AF-006 | Inclusive v2 ESSDAI-index analysis | Change3 primary, change5 sensitivity; official baseline and discordant date sensitivity; strict predictor windows, no treatment predictors | I; 8a10b701, 4dffcca9c |
| AF-007 | Adjustment and multiplicity | Separate outcome/estimand FDR families, support, model assumptions, mathematical coupling of score components, lab time windows and adjusted vs unadjusted contrasts | I; 4912f573 |
| AF-008 | Focused manuscript candidate factors | Literature-informed candidates separated from exploratory search; distinguish first-event models from interval associations and avoid retrospective causal labels | P; protocol and evidence closure needed |

## Interpretation and evidence closure
- Historical commit messages indicating missing exposure treated as negative are not a valid current inference rule. Verify current tri-state and temporal eligibility. A statistically non-significant effect is not equivalence.
- Reconcile current Step 14 versions and specific input/fit manifests; report failed/unstable models and uncertainty.

## Sources
- [Block A story map](../../block_A/story_map.md)
- [Step 14 guide](../../block_A/14_risk_factors_progression.md)
- [Explain-why extension](../../block_A/13_14_explain_why_extension.md)
- [Project README](../../../README.md)
