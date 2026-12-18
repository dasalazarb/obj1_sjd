# Scientific context — obj1_sjd

Updated 2026-12-18. Durable scientific orientation, not a new approved protocol or a results report. The [Block A story map](../block_A/story_map.md) and study-specific contracts remain authoritative for formal objectives, methods and evidence status.

## Project vision
Understand the multidimensional nature and observed natural history of Sjögren disease (SjD): how clinical, biological, symptomatic and functional manifestations vary between patients and evolve within patients, and how they relate to comorbidities, treatment and disease burden under routine management. The project is question-driven, not method-driven. Mapper, graphs and other representations are candidate tools, not the scientific objective.

## Scientific dimensions
| Dimension | Research question |
|---|---|
| Natural history and progression | How do observed activity, manifestations and symptoms evolve, improve, worsen or remain stable? |
| Clinical heterogeneity | How do demographic, clinical and organ-specific profiles differ across patients? |
| Systemic activity | How do ESSDAI total and individual domains behave? |
| Symptoms and patient experience | How do ESSPRI, pain, fatigue, dryness, function and other PROs relate to systemic activity and quality of life? |
| Clinical states and transitions | Which predefined states are observed, how do patients move between them, and over what observed intervals? |
| Organ involvement | How do glandular and extraglandular manifestations co-occur and change? |
| Biology and immunology | How do measured serology, laboratory markers, pathology and other biological modalities relate to clinical variation? |
| Comorbidities | Which coexisting conditions and autoimmune overlaps are observed, and how do they relate to disease course? |
| Treatment | What exposures and treatment changes are documented, and how do they relate temporally to clinical states? |
| Prognostic factors | Which temporally available characteristics are associated with later observed outcomes? |
| Multidimensional phenotypes | Are there interpretable and reproducible patterns beyond predefined clinical states? |
| Clinical and economic burden | What functional or resource-use burden can be supported by available measurements? |

Cross-cutting questions: observation process and selection, measurement availability, robustness, reproducibility and transportability. These are research dimensions, not claims that every endpoint is measured or every analysis approved. Associations are not causal effects; measured biological correlates do not establish mechanisms.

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
| Economic | Clinical and economic burden; verify resource-use inputs | [Story map](../block_A/story_map.md) |

For baseline Graph, distinguish selected study episode from official clinical baseline and use the documented feature support and reassignment contract. For longitudinal Graph, a Mapper edge represents shared visits, not a transition; resample patients as the independent units. Repeated visits, nodes and connected components are not interchangeable with patients or clinical phenotypes.

## Clinical definitions and conceptual distinctions
- ESSDAI measures systemic activity; ESSPRI captures patient-reported symptom burden. Their discordance is a scientific question, not an assumed finding.
- POP1: ESSDAI >=5 regardless of ESSPRI; POP2: ESSDAI <5 and complete ESSPRI >=5; POP3: ESSDAI <5 and complete ESSPRI <5; otherwise unclassifiable. These are operational clinical states, not discovered biological subtypes or remission labels.
- Preserve official baseline, first classifiable POP, diagnosis history, actual measurement dates and analysis-specific indices separately. Pre-baseline history is not post-baseline risk time.
- Distinguish observed consecutive transitions, patient-level proportions, model-based transition intensities and sojourn times. First observed worsening is not exact onset; observed stability does not establish continuous stability.
- Retrospective ESSDAI patterns at absolute change thresholds 3 and 5 describe observed sequences, not prospective phenotypes. Eligibility and observation support must remain explicit.

## Research development and methodological map
This is a thematic history, not a dated execution ledger. Consult EXPERIMENTS.md and the linked producers for run-level evidence.
- Data characterization and reconstruction: variable inventory, availability, redundancy, missingness, source harmonization, episode adjudication, temporal provenance, cohort eligibility and follow-up.
- Baseline characterization: multimodal Table 1, systemic activity, symptoms, serology/laboratories, organ overlap, comorbidities, treatment documentation and PROs (Steps 01, 06–09, 11–12).
- Clinical states and transitions: POP distributions and consecutive episode transitions; multi-state rates and sojourn estimates when supported (Steps 01 and 10).
- Disease progression: repeated-measure models, activity states, domain evolution, first observed events, absolute-change sensitivity and observed patterns (Step 13).
- Associated factors: baseline/index and lagged predictors, survival and repeated-measure models with support and temporal guards (Step 14).
- Secondary trajectories and temporal heterogeneity: pattern-conditioned profiles, longitudinal contrasts, linear versus nonlinear time effects and stability assessment (Steps 15–17).
- Independent downstream studies: Pharma, Economic, baseline Graph and longitudinal Graph. Graph work explores representation, dimensionality reduction, imputation sensitivity, complete-case selection, Mapper topology and patient-level stability. No method is presumed superior.
- Future directions: shared-variable harmonization, cohort-specific extensions, missingness-aware representations, alternative longitudinal models and external validation. Evaluate simple baselines before complex embeddings.

## Scientific lessons and limitations
- Observation is irregular and potentially informative; missingness is not absence of disease. Distinguish patient, episode, measurement date and evaluable outcome denominators.
- Small sample size, high dimensionality, sparse repeated measurements, redundancy and heterogeneous measurement protocols constrain estimability and generalization.
- Assess selection, confounding (including treatment indication), temporal leakage, arithmetic coupling, multiplicity, model assumptions, local support and uncertainty. Avoid causal or predictive claims without appropriate design and validation.
- Separate predefined clinical states, data-driven phenotypes, observed trajectories and biological mechanisms. Internal resampling is not external validation.
- Software execution and QC are distinct from clinical interpretation. The story map documents technical execution through Step 17, but effect estimates and intensive stability review remain to be checked; no clinical verdict is asserted here.

## Manuscript phase
Current investigator direction (2026-12-18): prioritize manuscript development after recent intensive Mapper work. Do not assume Mapper must appear in the first article or that all workstreams belong in one manuscript.
Proposed natural-history narrative: cohort and observation process → baseline multidimensional heterogeneity → systemic activity and symptom evolution → clinical-state transitions and progression → associated factors and supported secondary trajectories → clinical interpretation and limitations. Select the scope and claims with the investigator based on verified evidence.
Use the [story map](../block_A/story_map.md) for objective-to-evidence mapping, figure/table candidates and evidence closure. Reconcile current cohort releases, denominators, effect estimates, confidence intervals, multiplicity, sensitivity and QC before drafting Results. Preserve negative and non-estimable findings. Use observational reporting guidance (e.g. STROBE) as applicable; distinguish exploratory analyses and avoid retroactive hypotheses. Separate future phenotyping or treatment manuscripts where scientifically justified.

## Navigation and handoff
- [NEXT_STEPS](NEXT_STEPS.md): active priorities; current investigator direction takes precedence over older handoffs.
- [EXPERIMENTS](EXPERIMENTS.md): run history and evidence.
- [DECISIONS](DECISIONS.md): methodological rationale and approvals.
- [RESULTS_SUMMARY](RESULTS_SUMMARY.csv): disclosure-approved aggregate metrics only.
- [Project README](../../README.md): canonical contracts and component guides.
Keep clinical outputs, individual records and non-approved aggregates in authorized institutional storage; this public file contains no new clinical results.
