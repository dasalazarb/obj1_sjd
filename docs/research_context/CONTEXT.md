# Scientific context — obj1_sjd

Last initialized: 2026-12-18. This is a compact navigation layer over the repository's authoritative documentation, not a new study protocol. Study objectives, cohort details and official definitions must be checked against their current sources.

## Scientific question
Characterize Sjögren disease (SjD) natural history, clinical heterogeneity, systemic activity, symptom burden, comorbidities, treatment documentation and longitudinal change under routine management. Baseline phenotyping and longitudinal phenotyping are separate research questions. See the [Block A story map](../block_A/story_map.md) for the objective-to-evidence mapping.

## Data structure
Single-institution longitudinal clinical cohort with small sample size relative to the number of variables, irregular clinical assessments, uneven follow-up, heterogeneous modalities, redundant measures and structured missingness. Distinguish clinical episodes, actual measurement dates, observation opportunity, and patient-level independence. Do not assume a fixed cohort count: cite the exact input release, eligible denominator and QC for each result.

## Canonical pipeline and key contracts
- EDA episode assembly/adjudication -> visit spine and domain products -> Step 10 integrated patient × clinical episode data -> semantic harmonization Effective dataset.
- Active Effective input for operational studies: `data/analytic/semantic_harmonization/10_integrated_longitudinal_clinical_episode_effective.parquet`. Use the current documented producer rather than discovering the newest historical run by timestamp.
- Step 11 is the official patient-level baseline; official clinical baseline is the first eligible clinical episode with valid ESSDAI or complete ESSPRI. Step 12 describes follow-up. Step 13 describes activity progression; Step 14 associations; Steps 15–17 secondary trajectories and nonlinear temporal heterogeneity.
- The official clinical baseline, first classifiable POP episode, ESSDAI observed-pattern index and variable-specific trajectory reference dates are distinct. Preserve those definitions and denominators. The Step 13 v2 ESSDAI presentation does not silently extend historical Step 14.
- Step 10 and its context preserve episode and measurement lineage. Source corrections belong upstream in EDA. Effective harmonization does not imply that every value was available by the clinical anchor.

## Study map
| Workstream | Unit / purpose | Authoritative detail |
|---|---|---|
| Block A | Baseline profile, longitudinal activity and associated factors | [Story map](../block_A/story_map.md), [project README](../../README.md) |
| Semantic harmonization | Clinical variable semantics, provenance and canonical Effective product | [Harmonization guide](../semantic_harmonization/README.md) |
| Baseline Graph | Selected baseline observation per patient; exploratory Mapper, imputation/representation sensitivity and stability | [Graph guide](../studies/graph/README.md) |
| Longitudinal Graph / Model A | Visit-level time-blind landscape with actual consecutive intervals overlaid only after review | [Implementation notes](../studies/longitudinal_graph/IMPLEMENTATION_NOTES.md), [review contract](../studies/graph/02_current_pipeline_contract.md) |
| Pharma | Treatment documentation study | [Pharma guide](../studies/pharma/README_stage05.md) |

For baseline Graph, distinguish selected study episode from official clinical baseline and use the documented feature support and reassignment contract. For longitudinal Graph, a Mapper edge represents shared visits, not a transition; resample patients as the independent units. Repeated visits, nodes and connected components are not interchangeable with patients or clinical phenotypes.

## Cross-cutting limitations
Missingness may encode collection opportunities, disease burden and protocol differences; mechanism is not established by simulation. Assess representation sensitivity, confounding, coverage, selection, support, circularity, clinical interpretability, and generalization. Treat structural discovery as exploratory pending independent corroboration. Specific new embeddings, external-cohort integration and transportability are research directions, not approved pipeline steps.

## Where to resume
- [NEXT_STEPS](NEXT_STEPS.md) — current handoff.
- [EXPERIMENTS](EXPERIMENTS.md) — registered families and evidence.
- [DECISIONS](DECISIONS.md) — selected methodological contracts and their rationale.
- [RESULTS_SUMMARY](RESULTS_SUMMARY.csv) — approved aggregate metrics only.
