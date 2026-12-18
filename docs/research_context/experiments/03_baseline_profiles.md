# Baseline and clinical characterization

Reconstruction: 2026-12-18. BA-NH-001 subfamilies; systemic, symptomatic, biological and comorbidity profiles.

Status codes: see [master register](../EXPERIMENTS.md). A design row is not a claim of an executed run. Metrics and clinical results require the original authorized run evidence.

| ID | Question / experiment | Design and comparisons | Status / evidence |
|---|---|---|---|
| BP-001 | Baseline demographics and disease phenotype | Step 01 and canonical Step 11 Table 1; demographic/protocol, phenotype and duration summaries; observed denominators | D; story map |
| BP-002 | Serology and biochemical phenotype | Autoantibodies/labs and availability; distinguish history vs dated measurement | D; Step 01; historical serology matching DC-002 |
| BP-003 | Glandular/extraglandular overlap | Step 06 overlap and incident manifestations; unknown preserved; separate glandular ESSDAI ordinal from composite phenotype | D/I; Step 06 contract |
| BP-004 | Domain co-occurrence | Pairwise evaluable domain association and glandular burden sensitivity, not imputation of unknown disease | D; story map |
| BP-005 | Comorbidity characterization | Step 07 prevalence by known status, revised PMH grouping and SAiD/non-SAiD scope; historical descriptive vs progression variables | D/H; 56b9a6d1, dffa8a9d, d8f1c3c8 |
| BP-006 | Treatment documentation | Step 08 names and record linkage; dates/coverage not proof of administration or active exposure | D/I; DC-006 |
| BP-007 | PRO baseline and Pop contrasts | Step 09 ESSPRI/components and other validated PROs; baseline profiles, observed denominators, multiplicity | D; story map |
| BP-008 | Longitudinal PRO change | Repeated observations, adjusted slopes and comparison of symptom measurements | D; Step 09; historical b24d50926 for serology trajectories |

## Interpretation and evidence closure
- Separate clinical domain scores from related constructs and disease-score components. Descriptive cohort characterization is not independent validation of a phenotype defined by those same variables.
- Retrieve Step 01/06–12 tables, denominators and QC for current release; comorbidity definition and clinical interpretation require review.

## Sources
- [Block A story map](../../block_A/story_map.md)
- [Project README](../../../README.md)
- [Comorbidity progression history](https://github.com/dasalazarb/obj1_sjd/commit/f2d2520d)
