# Cohort and temporal reconstruction

Reconstruction: 2026-12-18. Versioned analysis populations and time origins.

Status codes: see [master register](../EXPERIMENTS.md). A design row is not a claim of an executed run. Metrics and clinical results require the original authorized run evidence.

| ID | Question / experiment | Design and comparisons | Status / evidence |
|---|---|---|---|
| CT-001 | Initial cohort definitions | Historical C2 construction and SjD class filter; subsequent authoritative longitudinal ID list | H; 2d74b5ea, 31865eba, 6844f439 |
| CT-002 | Replace interval/date grouping with episode spine | Canonical patient × clinical episode; source-row mapping, duplicate-date handling, positive interval requirements | I; upstream EDA and Step 10 |
| CT-003 | Canonical baseline | First eligible dated episode (valid ESSDAI or complete ESSPRI); keep patients without candidate in spine; official clinical baseline distinct from Pop baseline | D; Steps 10–11 |
| CT-004 | Follow-up and observation opportunity | Step 12 independent of Step 11; number of assessments, span, timing, coverage and missingness | D; story map |
| CT-005 | Alternative ESSDAI index and same-date sensitivity | Official baseline versus first subsequent valid ESSDAI; discordant-date handling; no silent denominator mixing | I; Step 13 v2 |
| CT-006 | Time origin alignment | Baseline, ESSDAI index, first classifiable Pop and landmark clocks; compare only like estimands | I; Steps 13–17 and Pharma 05 |

## Interpretation and evidence closure
- Cohort-version changes invalidate automatic reuse of old tables. Reconcile exact input hashes, eligible/observed patients and episodes, excluded cases and distinct analysis time origins before manuscript use.
- Historical cohort counts are deliberately not transcribed; retain them in approved run-specific records.

## Sources
- [Block A story map](../../block_A/story_map.md)
- [Project README](../../../README.md)
- [EDA spine contract](https://github.com/dasalazarb/eda_sjd)
