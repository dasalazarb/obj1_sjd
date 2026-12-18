# Disease activity and progression

Reconstruction: 2026-12-18. Step 13; preserve distinct legacy and v2 endpoints.

Status codes: see [master register](../EXPERIMENTS.md). A design row is not a claim of an executed run. Metrics and clinical results require the original authorized run evidence.

| ID | Question / experiment | Design and comparisons | Status / evidence |
|---|---|---|---|
| PG-001 | Continuous ESSDAI/ESSPRI trajectory | Random-intercept MixedLM, patient-clustered Gaussian GEE fallback for invalid fit; random slope/quadratic sensitivities | D; Step 13 |
| PG-002 | Domain-specific progression | 12 ordinal domains, OrdinalGEE then active/inactive binomial GEE where estimable, BH over valid models | D/I; glandular correction |
| PG-003 | Descriptive windows | One episode per patient per window nearest center; first eligible after five years; repeated ESSPRI primary and ≥6-month span sensitivity | D; canonical contract |
| PG-004 | Time to first observed activity event | KM, observed event proportion vs person-time rate, at-risk support and median-suppression rules | D; Step 13 |
| PG-005 | Absolute ESSDAI change | ±3 and ±5 thresholds; ever-observed vs baseline-to-last; baseline severity strata and eligible change opportunity | D; historical +5 preserved |
| PG-006 | Observed worsening trajectories | Never, ever-not-last, ever-and-last, duration and count observation opportunity; Wilson summaries | D; legacy refinement |
| PG-007 | v2 observed pattern classification | Four observed patterns; expanded ESSDAI index, two dates for direction / ≥3 for intermittence; ±3 primary, ±5 sensitivity | D/I; v2 primary presentation |
| PG-008 | Same-date and insufficient-support sensitivity | Discordant date exclusions/selection, provisional two-date pattern, missing index, denominator reconciliation, index-source strata | I; v2 contract |
| PG-009 | Persistent/reversible/indeterminate and component decomposition | Candidate confirmatory time-window definitions vs next observed assessment; compare sustained and intermittent patterns; distinguish observed from biological persistence | P; further protocol/estimand review |

## Interpretation and evidence closure
- An ever-worsening event differs from final change, sustained progression, category crossing or first observed event. Do not relabel legacy official-baseline cohorts as v2.
- Inspect selected fit, GEE fallback, convergence/QC, point estimates, uncertainty, eligibility, follow-up and multiplicity by endpoint.

## Sources
- [Block A story map](../../block_A/story_map.md)
- [Project README](../../../README.md)
- [Absolute change](../../block_A/13_essdai_absolute_change.md)
- [Observed patterns v2](../../block_A/13_essdai_observed_patterns_v2.md)
