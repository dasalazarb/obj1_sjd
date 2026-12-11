# Story Map — Sjögren Disease Natural History
## Block A: Descriptive and longitudinal characterization

**Research question:** What is the natural history of Sjögren disease (SjD) in terms of clinical heterogeneity, observed disease activity, symptom burden, comorbidities, treatment documentation and longitudinal change under routine management?

**Narrative arc:** Establish the clinical cohort and its observation process; characterize systemic activity, symptoms and multimodal heterogeneity at the official baseline; examine how observed clinical states change; investigate associated factors, secondary trajectories and nonlinear temporal heterogeneity; identify the scientific questions that motivate the downstream studies.

**Status as of 2026-12-11:** Technical execution completed across successive resumed runs. The last master job (38461880, 2026-12-10) completed Steps 14–17 with exit 0; overall WARNING arose from EDA dependency-version differences. Step 17 systematic validation explicitly returned software_qc_status=PASS and canonical input origin. Clinical interpretation is not complete. Deep stability validation remains pending.

### How to use this document

Each section separates the manuscript claim (or a question to resolve), evidence, producer, output and manuscript target. Status conventions:

- **Confirmed:** directly supported by the supplied execution/validation summary.
- **Reported, verify:** aggregate numbers previously reported during cohort reconstruction; re-read current canonical outputs before manuscript use.
- **Pending evidence:** analysis ran, but the actual effect estimates, denominators or clinical results have not been supplied for interpretation.
- **Exploratory:** hypothesis-generating, not a validated prediction or causal result.

Do not turn expected findings into claims or QC acceptance criteria. A model can be non-estimable without a software failure. Do not infer absent disease from missing values. Report observed denominators, uncertainty, actual measurement dates and intrapatient dependence. Individual-level artifacts remain restricted to authorized local use.

### Canonical pipeline and clocks

```text
EDA: raw clinical forms / EHR laboratory records
  -> clinical episode assembly and adjudication
  -> 00_build_visit_spine.py
  -> validated domain products (01, 06, 07, 08, 09)
  -> 01_pop_distribution.py / 10_pop_transitions.py
  -> 10_build_integrated_longitudinal_dataset.py
  -> semantic_harmonization/run_harmonization.sbatch
  -> Effective longitudinal dataset (patient x clinical episode)
       |-> 11_integrated_baseline_characterization.py
       |-> 12_followup_characterization.py
       |-> 13_disease_activity_progression.py
               |-> 14_risk_factors_progression.py
               |-> 15_secondary_trajectories_by_essdai_pattern.py
                      |-> 16_compare_secondary_trajectories.py
                      |-> 17_nonlinear_temporal_heterogeneity.py
                              -> 17_validate_temporal_heterogeneity.py
       |-> independent downstream studies: Pharma, Economic, Graph,
            Longitudinal Graph
```

The official clinical baseline is the first eligible clinical episode with valid ESSDAI **or** complete ESSPRI. The first classifiable POP episode can be later. The ESSDAI index for observed patterns is the official baseline when valid ESSDAI exists there; otherwise it is the first valid ESSDAI strictly after that baseline. Variable-specific reference dates for secondary trajectories are separate again. None should be substituted for another.

Pre-baseline history stays in the canonical episode dataset; dated, signed negative elapsed times are legitimate. Baseline-indexed follow-up models must not include pre-baseline risk time. Actual follow-up is irregular; episode and measurement dates must not be conflated.

**Canonical input:** `data/analytic/semantic_harmonization/10_integrated_longitudinal_clinical_episode_effective.parquet`; local sharing companion `data/analytic/semantic_harmonization/to_share.csv` (privacy review required). Baseline product: `data/analytic/blockA/11_integrated_baseline_characterization/11_integrated_baseline_patient_level.parquet`. Use these stable paths rather than historical run folders.

**Path convention below:** scripts are in `src/block_A/` unless stated otherwise. T = `outputs/tables/block_A/`, F = `outputs/figures/block_A/`, Q = `outputs/qc/block_A/`. Each is followed by its script stem. A = `data/analytic/blockA/`. File names containing v2/v3 are existing functional contracts, not new run versions.

---

## Section 0 — Cohort assembly and eligibility

**Purpose:** Establish what the analytic cohort represents and how observation is constructed before interpreting any outcome.

### 0.1 Clinical cohort and episode construction
- **Claim (reported, verify):** The reconstructed analytic cohort contained 159 patients and 477 clinical episodes (approximately 3 episodes per patient); one episode was before the official baseline and was preserved as history. The 635 patients mentioned in the original planning document were a planning estimate, not the achieved analytic denominator.
- **Evidence needed:** actual Effective dimensions, distinct patient/episode keys, official baseline coverage, exclusion flow from each source cohort, source overlap/deduplication and criteria-specific eligibility. Separate patients with one assessment from longitudinally evaluable patients; do not impose a common follow-up requirement on baseline analyses.
- **Methods:** manual adjudication takes precedence; source interval grouping and approved optional-evaluation attachment rules define clinical episodes. Preserve measurement date and ambiguity. Do not invent an enrollment flow from analytic counts.
- **Producer:** EDA canonical episode pipeline; `src/00_build_visit_spine.py`; Step 10 and semantic harmonization.
- **Output:** `data/intermediate/00_clinical_visit_spine.parquet`, Effective dataset, Step 10 registry/context and structural QC; `outputs/reports/run_all_sjd/execution_report.md`.
- **Manuscript target:** Methods / study population; cohort flow figure (STROBE-style observational flow).

### 0.2 Follow-up and assessment opportunities
- **Claim:** Pending evidence — quantify median and IQR of observed follow-up, assessment counts, gaps, retention and patients with at least two/three valid dates. Compare source-cohort availability descriptively.
- **Producer:** `12_followup_characterization.py`.
- **Output:** T/12_followup_characterization/`12_followup_summary.csv`, `12_followup_summary_long.csv`, `12_retention.csv`, `12_intervisit_gaps.csv`; Q/`12_followup_characterization/12_followup_qc.csv`.
- **Manuscript target:** Methods / observation process; Results / cohort and follow-up.
- **QC:** patient-level denominators; distinguish clinical episodes from distinct dates and valid score measurements; no assumption of equal spacing or complete assessment.

## Section 1 — Baseline characterization (Primary Objective 1)

### 1.1 Demographics and multimodal clinical profile
- **Claim:** Pending evidence — describe sex, age, verified diagnosis history, systemic activity, symptoms, ocular/salivary measures, pathology, SGUS and laboratory availability; report actual estimates and missing counts.
- **Producer:** `01_extended_clinical_phenotype.py`, `11_integrated_baseline_characterization.py`.
- **Output:** T/11_integrated_baseline_characterization/`11_table1_overall.csv`, `11_table1_by_pop.csv`, `11_baseline_variable_availability.csv`, `11_baseline_full_variable_inventory.csv`, `11_table1.xlsx`.
- **Manuscript target:** Table 1; baseline clinical profile. Do not derive diagnosis duration from age or unverified dates.

### 1.2 Serological and laboratory profile
- **Claim:** Pending evidence — quantify anti-Ro/SSA, anti-La/SSB, ANA, RF, cryoglobulins, complement and hematological measures among evaluable patients; characterize distributions and availability rather than asserting expected positive rates.
- **Producer:** `01_serological_profile.py` and Step 11.
- **Output:** T/01_serological_profile/ and F/01_serological_profile/; Step 11 Table 1; canonical `01_labs_episode_wide.parquet` and `01_serology_episode_level.parquet` under the Step 01 serology intermediate directory.
- **Manuscript target:** Table 1 and supplementary laboratory profile.
- **QC:** verified units, measurement dates, test indication, conflicts, structural versus intermittent missingness; do not treat a historical positive or missing test as current negative.

### 1.3 ESSDAI and ESSPRI at baseline
- **Claim:** Pending evidence — report separate score denominators, distributions and active domains. Describe discordance between systemic activity and symptom burden; not a causal relationship.
- **Producer:** `01_essdai_esspri.py`, Step 11.
- **Output:** T/01_essdai_esspri/`01_essdai_esspri_disease_activity_summary.csv`, `01_essdai_esspri_essdai_domain_baseline.csv`; F/01_essdai_esspri/`01_essdai_esspri_essdai_domains_baseline_bar.pdf`.
- **Manuscript target:** Table 1; disease activity figure.

## Section 2 — ESSDAI/ESSPRI-defined populations (Secondary Objective 2)

### 2.1 Official-baseline population distribution
- **Claim (reported, verify):** 129/159 (81.1%) were classifiable at the official clinical baseline. The remaining 30/159 (18.9%) lacked the information necessary for POP assignment.
- **Definitions:** Pop1: ESSDAI >=5 regardless of ESSPRI; Pop2: ESSDAI <5 and complete ESSPRI >=5; Pop3: ESSDAI <5 and complete ESSPRI <5. Otherwise unclassifiable. These are predefined clinical states, not unsupervised phenotypes.

| Clinical baseline | n | % of all 159 | % of 129 classifiable |
|---|---:|---:|---:|
| Pop1 | 37 | 23.3 | 28.7 |
| Pop2 | 55 | 34.6 | 42.6 |
| Pop3 | 37 | 23.3 | 28.7 |
| Unclassifiable | 30 | 18.9 | — |

- **Additional reported evidence:** 148/159 (93.1%) ever classifiable; 129 had coincident clinical and POP baselines, 19 a later distinct POP baseline, 11 never classifiable. At episode level: 104 Pop1, 123 Pop2, 124 Pop3, 126 unclassifiable; 351/477 (73.6%) classifiable. Confirm on current products before quoting.
- **Producer:** `01_pop_distribution.py`.
- **Output:** T/01_pop_distribution/`01_pop_distribution_counts.csv`, `01_pop_distribution_by_visit.csv`, `01_pop_distribution_claim.txt`, `01_pop_unclassifiable_baseline_reason_counts.csv`; Q/01_pop_distribution/`01_pop_distribution_qc.json`, `01_clinical_vs_pop_baseline.csv` (restricted audit).
- **Manuscript target:** POP distribution figure and baseline stratification. Always specify denominator; round percentages independently.

### 2.2 Clinical heterogeneity within and between populations
- **Claim:** Pending evidence — quantify differences in independent clinical modalities, comorbidities and PROs across baseline groups and source cohorts. Do not present differences in group-defining ESSDAI/ESSPRI as independent discoveries.
- **Producer/output:** Step 01 POP and Step 11 stratified tables; Step 09 PRO and Step 07 comorbidity summaries.
- **Manuscript target:** Table 1 stratified columns; supplementary comparisons with available N and multiplicity.

## Section 3 — Observed disease activity and progression (Primary Objectives 2 and 4)

### 3.1 Continuous ESSDAI/ESSPRI trajectories
- **Claim:** Pending evidence — estimate within-patient changes and uncertainty, activity-state distribution and time-varying evaluable denominators. Do not presuppose worsening, improvement or stability.
- **Producer:** `13_disease_activity_progression.py`.
- **Output:** T/13_disease_activity_progression/`13_essdai_longitudinal_model.csv`, `13_essdai_model_sensitivity.csv`, `13_esspri_models.csv`, `13_esspri_change_summary.csv`, `13_progression_measure_availability.csv`; F/13_disease_activity_progression/`13_essdai_trajectory.pdf`, `13_esspri_trajectory_total.pdf`.
- **Manuscript target:** longitudinal activity and symptom trajectories.

### 3.2 Activity-state transitions and time to observed worsening
- **Claim:** Pending evidence — quantify low/moderate/high state changes, first observed worsening and time to threshold crossing in explicitly defined at-risk cohorts; clinical meaningful change and activity-state transition are distinct outcomes.
- **Producer/output:** Step 13: `13_essdai_state_transition_matrix.csv`, `13_essdai_progression_status_summary.csv`, `13_essdai_baseline_to_last_status.csv`, aggregate `13_tte_*.csv`, `13_clinical_change_sensitivity.csv`; Q/13_disease_activity_progression/`13_progression_event_qc.csv`.
- **Manuscript target:** progression rates, time-to-event plots and sensitivity.
- **QC:** first observed detection is not exact onset; unequal observation opportunities, interval censoring, missing scores and censoring at last evaluable measurement matter.

### 3.3 Domain activity
- **Claim:** Pending evidence — identify common active domains and changes in domain activity, not expected rankings.
- **Producer/output:** Step 13: `13_essdai_domain_activity_by_time.csv`, `13_essdai_domain_models.csv`, `13_essdai_domain_change_summary.csv`, `13_progression_domain_support.csv`; F/13_disease_activity_progression/`13_essdai_domain_activity_heatmap.pdf`.
- **Manuscript target:** domain-level activity figure; report observed domain-specific denominators.

### 3.4 Observed ESSDAI patterns (exploratory)
- **Claim:** Pending evidence — classify observed ESSDAI sequences at absolute change thresholds 3 and 5 into within-threshold, worsening, improvement and intermittent patterns. Retain insufficient observation as an eligibility outcome, not a phenotype.
- **Method:** one selected valid score per distinct date; official baseline priority; alternative index strictly later when the official score is missing; >=2 dates for direction, >=3 for intermittence. Separate whole-discordant-date exclusion sensitivity. Labels are retrospective descriptions; they do not demonstrate persistence, remission or continuous disease progression.
- **Producer/output:** Step 13 v2: T/13_disease_activity_progression/`13_essdai_pattern_eligibility_v2.csv`, `13_essdai_observed_pattern_summary_v2.csv`, `13_essdai_pattern_followup_sensitivity_v2.csv`; F/`13_disease_activity_progression/13_essdai_observed_pattern_aggregate_v2.pdf`.
- **Protected downstream products:** A/13_disease_activity_progression/`13_essdai_patient_observed_patterns_v2.parquet`, `13_essdai_pattern_patient_eligibility_v2.parquet`, `13_essdai_pattern_selected_dates_v2.parquet`.
- **Manuscript target:** observed pattern figure; motivates secondary trajectory comparisons, not prospective prediction.

## Section 4 — Glandular and extraglandular overlap (Primary Objective 5)

### 4.1 Baseline overlap and co-occurrence
- **Claim:** Pending evidence — report prevalence of overlap, glandular-only, extraglandular-only, neither and unclassifiable status, using explicit component evaluability.
- **Producer:** `06_overlap_glandular.py`.
- **Output:** T/06_overlap_glandular/`06_overlap_baseline.csv`, `06_glandular_component_prevalence_baseline.csv`, `06_pairwise_domain_associations_clinical_baseline.csv`, `06_glandular_burden_robustness_summary.csv`.
- **Manuscript target:** overlap table and co-occurrence figure.
- **QC:** objective glandular evidence and ESSDAI glandular domain are not interchangeable; tri-state unknown is not absence; inspect component definitions and sensitivity analyses.

### 4.2 New observed extraglandular manifestations
- **Claim:** Pending evidence — estimate observed incident domain activity among evaluable at-risk patients.
- **Output:** T/06_overlap_glandular/`06_incident_extraglandular_domains.csv`, `06_incident_extraglandular.csv`, `06_overlap_by_clinical_visit_number.csv`.
- **Manuscript target:** longitudinal overlap; first observed manifestation rather than exact onset.

## Section 5 — Comorbidities and associated systemic autoimmune disease (Secondary Objectives 1 and 3)

### 5.1 Burden and associations
- **Claim:** Pending evidence — describe comorbidity prevalence and burden overall and by POP; report adjusted longitudinal associations, not causal drivers.
- **Producer:** `07_comorbidities.py`.
- **Output:** T/07_comorbidities/`07_comorbidities_overall.csv`, `07_comorbidities_by_pop.csv`, `07_comorbidity_burden_summary.csv`, `07_comorbidity_essdai_longitudinal_models.csv`, `07_comorbidity_severe5_models.csv`, `07_comorbidity_new_domain_models.csv`; Q/07_comorbidities/`07_comorbidity_model_qc.csv`.
- **Manuscript target:** comorbidity table and supported association estimates.

### 5.2 Associated autoimmune disease
- **Claim:** Pending evidence / definition review — distinguish isolated SjD from SjD with associated systemic autoimmune inflammatory disease (SAID). Historical AECG primary/secondary labels may provide supporting documentation but are not the 2016 ACR/EULAR classification lexicon.
- **Evidence needed:** verified classification and condition-level source fields; known/unknown associated disease status and sample support for comparison. Do not infer SAID from glandular/extraglandular overlap.
- **Producer:** Step 07 condition mapping and Step 01 extended phenotype/Step 11 inventory; dedicated trajectory comparison not established by the execution report.
- **Manuscript target:** Secondary Objective 3; do not claim completion until the definition and estimates are verified.

## Section 6 — Treatment documentation (Primary Objective 1 / Secondary Objective 4)

### 6.1 Exposure availability
- **Claim:** Pending evidence — describe documented medication use, exact-date order information and episode linkage by available source; distinguish documentation from confirmed administration, adherence, active exposure and absence.
- **Producer:** `08_build_medications.py`; Step 10 medication integration; Step 11 for baseline descriptions.
- **Output:** `08_medication_documentation_long.parquet`, `08_medication_order_date_details.parquet`, `08_medication_patient_anytime.parquet`, `data/intermediate/08_medication_episode_features.parquet` and Step 08 linkage/name QC; Step 11 aggregate tables.
- **Manuscript target:** documented treatment profile. Timing before clinical baseline is not inherently a protocol error.

### 6.2 Treatment utilization, sequence and treatment-associated activity
- **Claim:** Pending evidence — evaluate only estimands supported by documented timing, indication and exposure coverage. Treatment effects, treatment gaps and treatment sequencing are not established by the current completion log; Step 14 inclusive treatment predictors are not implemented.
- **Downstream:** Pharma (current medication/clinical contracts); separate exploratory `15_intermittent_essdai_medication_review.py` is not part of the master completion reported here.
- **Manuscript target:** treatment use or explicitly documented evidence gaps; no causal efficacy claim.

## Section 7 — Patient-reported outcomes (Secondary Objective 5)

- **Claim:** Pending evidence — characterize ESSPRI total/components, SF-36 PCS/MCS, PROFAD and MDAFS where available; quantify longitudinal changes and differences in independent PROs by baseline POP.
- **Producer:** `09_pros_longitudinal.py`.
- **Output:** T/09_pros_longitudinal/`09_pros_baseline.csv`, `09_pros_by_baseline_pop.csv`, `09_pros_availability_by_clinical_visit_number.csv`, `09_pros_availability_by_protocol.csv`, `09_pros_longitudinal_change.csv`, `09_pro_longitudinal_models_crude_adjusted.csv`, `09_pro_adjusted_slopes_by_pop.csv`.
- **Manuscript target:** baseline symptom/QoL profile, longitudinal PRO figures and observed ESSDAI–ESSPRI discordance.
- **QC:** instrument versions, validated score ranges, missing components, baseline timing; no assumption that fatigue/dryness is the most persistent symptom.

## Section 8 — POP transitions (Secondary Objective 2; Exploratory Objective 2)

- **Claim:** Pending evidence — describe consecutive observed clinical-state transitions and model-based transition estimates only when supported. Include unclassifiable episodes in coverage accounting; do not reinterpret Pop3 as remission.
- **Producer:** `10_pop_transitions.py`.
- **Output:** T/10_pop_transitions/`10_transition_matrix_consecutive_episodes.csv`, `10_multistate_transition_rates.csv`, `10_multistate_intensity_matrix.csv`, `10_multistate_sojourn_times.csv`; F/10_pop_transitions/`10_transition_heatmap.pdf`, `10_transition_sankey.pdf`; Q/10_pop_transitions transition QC.
- **Manuscript target:** phenotypic transition figure. Separate observed episode-pair proportions from model-based rates/probabilities and patient-level proportions.

## Section 9 — Factors associated with worsening (Primary Objective 3; Exploratory Objectives 1 and 3)

- **Claim:** Pending evidence — identify estimable associations of baseline/index and lagged clinical, serological and organ variables with first observed +3/+5 ESSDAI worsening, later activity and incident domains.
- **Method:** Step 14 inclusive ESSDAI-index analysis includes eligible official and alternative-index routes; Cox, MixedLM/GEE and interval-based Poisson GEE as appropriate. Use temporally available predictors, no pre-index risk time, prespecified support guards and FDR. Official-only comparison, +5 threshold, discordant-date exclusion and prespecified lab windows remain sensitivities. Domain-total arithmetic coupling requires special caution; unverified scoring provenance prevents other-domain sensitivity inference. No treatment predictor or validated causal/prediction claim.
- **Producer:** `14_risk_factors_progression.py`.
- **Output:** T/14_risk_factors_progression/ files prefixed `14_explainwhy_inclusive_v2_`: `cohort_flow.csv`, `first_event_summary.csv`, `predictor_availability.csv`, `model_feasibility.csv`, `delta3_models.csv`, `delta5_sensitivity_models.csv`, `lagged_models.csv`, `trajectory_models.csv`, `index_state_domain_models.csv`, `official_only_comparison.csv`; Q counterpart: temporal leakage, model attempts, FDR, composition and interpretability QC, manifest.
- **Confirmed technical status:** 2026-12-10, SUCCESS, 406 s. Historical temporal QC, previous-result regression and legacy endpoints no longer gate the default execution.
- **Manuscript target:** adjusted association table/forest plot. Extract model N, events, formula, effect scale, CI, p/q, diagnostics and estimability before choosing claims.

## Section 10 — Secondary trajectories conditional on observed ESSDAI patterns (exploratory)

### 10.1 Descriptive profiles and trajectories
- **Claim:** Pending evidence — characterize how independent clinical modalities and laboratory measures behave in the four observed ESSDAI pattern groups.
- **Producer:** `15_secondary_trajectories_by_essdai_pattern.py`.
- **Output:** T/15_secondary_trajectories_by_essdai_pattern/clinical_baseline/delta{3,5}/: `variable_registry.csv`, `group_support_by_variable.csv`, `trajectory_summary_by_window.csv`, `binary_category_summary.csv`, `availability_by_protocol.csv`, `excluded_variables.csv`, `plot_manifest.csv`; corresponding Q/`qc_checks.csv`.
- **Manuscript target:** representative secondary trajectories; supplement with full modality inventory.
- **QC:** fixed group assignments from Step 13; no regrouping based on secondary outcomes. Variable-specific first observations and delayed references remain distinct. Sparse groups and baseline-only measures must be explicit.
- **Confirmed technical status:** SUCCESS, 353 s.

### 10.2 Statistical comparisons of secondary trajectories
- **Claim:** Pending evidence — determine which secondary outcomes have supported differences in trajectories between observed pattern groups.
- **Producer:** `16_compare_secondary_trajectories.py`.
- **Output:** T/16_compare_secondary_trajectories/ under the existing time-axis/threshold/analysis directories: `00_group_observation_support.csv`, `00_variable_feasibility.csv`, `03_global_group_time_tests.csv`, `03_model_qc.csv`, `03_pairwise_trajectory_contrasts.csv`, `04_multiple_testing.csv`, `04_discovery_matrix.csv`; corresponding Q manifests.
- **Method/QC:** native-value repeated models, observed-date and group support, patient dependence, fixed group definition, family-specific adjustment and actual effect contrasts; no naive comparison of changes anchored to different delayed reference dates.
- **Manuscript target:** supported secondary longitudinal contrasts, with effect units and confidence intervals; interpret conditioning on retrospective ESSDAI groups descriptively.
- **Confirmed technical status:** SUCCESS, 2019 s.

## Section 11 — Nonlinear temporal heterogeneity (exploratory)

### 11.1 Main analysis
- **Claim:** Pending evidence — evaluate whether supported secondary trajectories require nonlinear time effects or group-specific curvature, rather than assuming a linear disease course.
- **Producer:** `17_nonlinear_temporal_heterogeneity.py`.
- **Methods:** A = group-specific linear trajectories; B = common nonlinear time component; C = group-specific nonlinear trajectories. Four-knot reference and three-knot exploratory specification; compare appropriate nested-model tests on common samples, supported time regions, model assumptions and FDR. Use both ESSDAI change thresholds. Avoid extrapolation and equating group curves with individual disease progression.
- **Output:** T/17_nonlinear_temporal_heterogeneity/temporal-spline-v3/{four_knots,three_knots}/clinical_baseline/delta{3,5}/main/: `00_variable_eligibility.csv`, `00_local_temporal_support.csv`, `01_model_comparison.csv`, `02_global_temporal_tests.csv`, `03_group_curves.csv`, `04_temporal_derivatives.csv`, `04_pairwise_temporal_differences.csv`, `05_heterogeneity_classification.csv`, `06_sensitivity_and_threshold_consistency.csv`; corresponding F/Q directories.
- **Manuscript target:** nonlinear heterogeneity and representative supported contrasts; all findings exploratory.
- **Confirmed technical status:** SUCCESS, 2633 s. Effects, significant associations and their robustness remain to be inspected.

### 11.2 Systematic validation and outstanding intensive validation
- **Claim (confirmed technical evidence):** Systematic validation covered 287 registered outcomes, three models per outcome and four main configurations (3,444 outcome-model-configuration rows). It published four canonical bundles with software_qc_status PASS. Cutoff: 2026-05-31.
- **Producer:** `17_validate_temporal_heterogeneity.py`.
- **Output:** Q/17_nonlinear_temporal_heterogeneity/temporal-spline-v3/validation_global_v2/{four_knots,three_knots}/clinical_baseline/delta{3,5}/main/`validation_summary.json`; corresponding T directories, including `07_outcome_validation_inventory.csv`, `07_scientific_validation_classification.csv`, `07_fit_stability.csv`, `07_patient_bootstrap_qc.csv`.
- **Evidence (from actual canonical validation summary):**

| Configuration | A candidates | B candidates | C candidates | Deep candidates |
|---|---:|---:|---:|---:|
| Four knots, delta3 | 65 | 45 | 2 | 112 |
| Four knots, delta5 | 50 | 13 | 0 | 63 |
| Three knots, delta3 | 67 | 55 | 55 | 177 |
| Three knots, delta5 | 52 | 44 | 44 | 140 |
| Total | 234 | 157 | 101 | 492 |

Per configuration: 861 inventory rows, 537 INCONCLUSIVE, 279 NOT_ESTIMABLE, 45 NOT_APPLICABLE_TYPE. These are model/configuration rows, not patients. The 492 candidates are 14.3% of all 3,444 rows; they are eligible for intensive validation, not established discoveries.

Deep completed = 0; pending = 492; stability denominator = 0 and stability fraction = null. Zero supported exploratory models in this report does not mean zero true effects or zero stable models: no intensive stability tests were run. Suppressed results must not be recovered through subtraction or treated as failures. More C candidates with three knots indicate broader model feasibility, not proof of scientific superiority; the three-knot specification is exploratory.

- **Next scientific decision:** review main effect estimates and support before prespecifying a clinically relevant, support-aware deep pilot. Deep includes patient-level leave-one-out and bootstrap; 200 bootstrap replicates per eligible nonbinary model by default. Do not prioritize solely on p-values. Same-cohort resampling is internal stability assessment, not independent external validation.
- **Manuscript target:** methods/limitations and supplementary validation results. No stable nonlinear trajectory claim until supported by the actual model results and relevant stability analyses.

---

## Section 12 — Downstream scientific narrative

Block A provides the descriptive and inferential context. The remaining question is whether predefined states sufficiently represent the multidimensional clinical heterogeneity and how states change over time. Do not claim that POP or retrospective ESSDAI groups are discovered biological subtypes.

| Study | Current role | Next action (not executed by this update) |
|---|---|---|
| Pharma | Multimodal clinical/biomarker characterization and treatment context | Verify canonical inputs and regenerate relevant analyses; review coverage and temporal contracts. Entry: src/studies/pharma/01_run_pharma_main.py and existing companion scripts. |
| Economic | Clinical and economic burden | Inspect existing input contracts and actual resource-use evidence; do not infer costs from disease activity alone. |
| Graph | Unsupervised multidimensional patient phenotyping | Reproduce existing analysis on corrected data with frozen parameters first; assess support, missingness, coverage and community stability before changing the method. Entry: src/studies/graph/run_graph_study.py. |
| Longitudinal Graph | Patient-visit representations and observed changes in phenotypic structure | Review existing src/studies/longitudinal_graph/01–04 scripts and temporal contracts; explore trajectory representations with irregular observations. |

The planned expansion to additional cohorts motivates a separate methodological investigation: harmonized shared variables, cohort-specific extensions, small-sample high-dimensional representation learning, missingness-aware embeddings and external transportability. Self-attention and Mapper are candidates, not selected solutions. Deep validation of Step 17 is not a prerequisite to using the independent Effective dataset.

## Manuscript figure/table plan

| Main item | Evidence source |
|---|---|
| Cohort flow and observation coverage | EDA/spine, Steps 01 and 12 |
| Table 1: baseline overall and by POP | Step 11, with Step 01/06/07/08/09 evidence |
| Clinical heterogeneity and overlap | Steps 01 and 06 |
| ESSDAI/ESSPRI trajectories and POP transitions | Steps 09, 10 and 13 |
| Observed ESSDAI patterns and eligibility | Step 13 v2 |
| Factors associated with observed worsening | Step 14 current inclusive analysis |
| Representative secondary trajectories and contrasts | Steps 15 and 16 |
| Supported nonlinear temporal differences | Step 17; exploratory and subject to stability review |

Supplement: variable availability by source and date, full domain/comorbidity/medication/PRO profiles, support and attrition, estimator diagnostics, sensitivity analyses and non-estimability reasons. Final figure numbering follows the manuscript rather than script numbering. Individual trajectories and patient-level outputs remain controlled.

## Evidence closure checklist

- [x] Master technical execution through Steps 14–17 (last run plus earlier successful stages).
- [x] Effective and local sharing companion generated during earlier successful semantic run.
- [x] Step 17 systematic software QC PASS, four canonical bundles.
- [ ] Re-read Effective and POP aggregate counts; verify all reported cohort numbers and baseline clocks.
- [ ] Read Step 11/12 aggregate results and coverage; finalize cohort narrative.
- [ ] Extract Step 06/07/08/09/10/13 clinical summaries, denominators and eligible subsets.
- [ ] Review Step 14 current effect estimates, support and QC; assess Step 15/16 comparisons.
- [ ] Review Step 17 main tests, effect curves, local support and sensitivity before selecting deep validation targets.
- [ ] Resolve associated systemic autoimmune disease definition and remaining treatment evidence.
- [ ] Select manuscript figures/claims based on results, not expected directions.
- [ ] Refresh downstream studies with the current Effective dataset.

## Execution record and limitations

Last resumed run: 2026-12-10 20:23:47–21:56:49 (-05:00), 5,582 s, 8 requested CPUs, 64 GiB requested memory, GPU assigned but measured utilization unavailable. Five stages SUCCESS, 17 earlier stages SKIPPED (reused, not revalidated in this attempt), preflight WARNING (exit 0). 823 table files, 1,926 figure files and 63 QC files modified in the final resumed run; counts are file activity, not unique scientific findings. Earlier reports confirmed Step 10, semantic, Steps 11–13 completed successfully. Effective dimensions were not re-read by the final master report. Current output tables from HPC were not supplied for this story-map update; no clinical effects, p-values or prevalence estimates were invented.

**Source record:** original protocol-based story map and protocol objectives supplied in project; repository source and documentation inspected on main; master execution report and Step 17 validation console summaries supplied 2026-12-11; prior cohort reconstruction aggregate counts marked for verification above. The prior planning story map used obsolete analysis/ paths and expected directions; the canonical paths and evidence status here supersede those descriptions. No code or data changes are required to maintain this document.
