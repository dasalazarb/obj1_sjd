# Clinical states and transitions

Reconstruction: 2026-12-18. Natural history of predefined clinical states (not data-driven phenotypes).

Status codes: see [master register](../EXPERIMENTS.md). A design row is not a claim of an executed run. Metrics and clinical results require the original authorized run evidence.

| ID | Question / experiment | Design and comparisons | Status / evidence |
|---|---|---|---|
| ST-001 | POP state distribution | POP1 ESSDAI ≥5; POP2 ESSDAI <5 and complete ESSPRI ≥5; POP3 below both; otherwise unclassified | D; canonical story map |
| ST-002 | Observed transition matrix | Consecutive clinical episodes, positive time, state-specific counts, probabilities, separate patients/intervals | D; Step 10 migration b0b9ece1 |
| ST-003 | Continuous-time multistate model | Transition intensities, rates, occupation and sojourn; evaluate route support separately from empirical proportions | D/I; d7fb9ad8 |
| ST-004 | Transition mechanism profiles | Origin/destination clinical markers and interval changes; canonical episode endpoints | I; 1c236c78, 5fa563df |
| ST-005 | Model support diagnostics | Perfect separation, rare routes, interpretability, model error and non-estimable outputs | I; 0012e57f, 305d5612 |
| ST-006 | First observed POP1 and alternative clocks | First detection, censoring, clinical baseline vs classifiable Pop, interval-duration sensitivity; cross-reference PH-005 | I/P; distinguish implemented Pharma from extensions |

## Interpretation and evidence closure
- Do not bridge unclassifiable episodes silently. First observed transition is not biological onset; transition counts are not independent patient counts. Retrieve canonical state reconciliation and route-level support.

## Sources
- [Block A story map](../../block_A/story_map.md)
- [Continuous-time multistate model](https://github.com/dasalazarb/obj1_sjd/commit/d7fb9ad8)
- [Clinical episode transition migration](https://github.com/dasalazarb/obj1_sjd/commit/b0b9ece1)
- [Pharma evidence guide](../../studies/pharma/README_stage05.md)
