# Current research handoff

Updated 2026-12-18. Investigator direction: close Mapper exploration, consolidate clinical results for the manuscript, and pursue Economics as a separate workstream supporting the systematic review. Manuscript scope follows the revised working outline dated 2026-12-18 (authorized working copy; provisional numbers not reproduced here).

## 1. Current focus — clinical manuscript

Move from exploratory analysis to evidence closure and publication. Test whether clinical state transitions and magnitude, domain composition and observed persistence of ESSDAI change provide complementary information. Clinical states are proxies for stratification, not treatment eligibility or benefit. See [CONTEXT](CONTEXT.md), [DECISIONS](DECISIONS.md), and [experiment register](EXPERIMENTS.md).

## 2. Active tasks

| Priority | Deliverable | Completion condition |
|---|---|---|
| P0 | Freeze corrected Effective release and inventory existing outputs | Match input/code/config hashes, eligibility and time origins; reuse valid corrected runs, regenerate only stale, missing or incompatible outputs after required approval. |
| P0 | 3.1 Cohort and baseline phenotype | Cohort flow, analysis-specific denominators, missingness, classified vs unclassified, baseline treatment context. |
| P0 | 3.2 Population average vs individual change | Mean ESSDAI trajectory, ever vs last change, follow-up and assessment opportunity sensitivity. |
| P0 | 3.3 State mobility | Consecutive episode counts, classified and all-origin denominators, multistate support and diagnostics. |
| P0 | 3.4 Emergence of systemic activity | First documented ESSDAI >=5, risk tables, censoring, first domain and domain-specific incidence. |
| P1 | 3.5 Magnitude and nature of change | Population origin/destination x delta ESSDAI cross-tabulation, within-state change, all eligible interval domain decomposition, observed persistence/reversal/indeterminate, delta5 and >=3-assessment sensitivity. |
| P2 | 3.6 Clinical and immunological correlates | Separate Cox, longitudinal GEE and next-state estimands; dated predictors, support, uncertainty, FDR, non-estimable results and score-coupling sensitivities after certification. |
| P3 | Manuscript production | Five figures, two main tables, supplement, evidence-to-claim mapping, verified references and joint interpretation. |

Conclude remaining clinical, secondary trajectory, nonlinear and Pharma analyses by reviewing existing evidence; include only supported and relevant findings in the paper or supplement. Do not assume every experiment belongs in the manuscript. All pre-correction numerical results and expected stability labels in the outline remain provisional hypotheses until checked.

## 3. Parallel workstream — Economics (pending)

Support the systematic review and compare correlation coefficients from the literature with compatible cohort estimates. This is a distinct deliverable, not a prerequisite for the clinical manuscript. Recover the review protocol, extraction table, economic endpoints, variable definitions and existing analysis artifacts. Establish comparability of constructs, correlation type (Pearson/Spearman or other), sample size, uncertainty, population and time frame; distinguish repeated-measure from cross-sectional estimates. Decide comparison/synthesis method with investigator after inspecting evidence; no pooling or conversion assumed. See [economic evidence gap](experiments/10_economic.md). No Economics results or completed analyses asserted.

## 4. Pending evidence and approvals

- Recover authorized Step 10–17 and relevant Pharma manifests, results and QC listed in REV-01–04; reconcile against corrected release and record effect sizes, intervals, support and sensitivity.
- Confirm ESSDAI version and domain scoring with clinical group/data stewards before own-domain exclusion or published-weight ClinESSDAI sensitivity.
- Resolve A1–A4 and A6 as needed: cohort/time origins, operational change/persistence endpoints, model hierarchy, candidate factors and manuscript scope. Align objective numbering and endpoints with approved protocol; distinguish exploratory analyses.
- Confirm institutional disclosure review, small-count policy and authorized independent reproduction/data-sharing framework before external sharing. Computational reproduction is not external validation.
- Maintain approved aggregate RESULTS_SUMMARY only; restricted results remain in authorized storage.

## 5. Closed / deferred work

- Baseline and longitudinal Mapper: exploratory work closed for now by investigator direction. Preserve frozen references, historical comparisons, complete-case technical review, negative/inconclusive evidence and unresolved provenance; no new tuning, Full runs, candidate promotion or temporal inference. Graph03 N3 remains archived and Graph04 disabled. Reopen only on explicit investigator request and new clinical rationale.
- External cohort corroboration, specimen linkage, molecular studies and new embeddings are future work, not manuscript prerequisites.

## 6. Next session — exact starting point

Read this handoff and the relevant experiment families only. Inventory corrected-release outputs against manuscript sections 3.1–3.6 and identify what is already valid, stale, missing or blocked. Produce a prioritized evidence retrieval checklist and deterministic consolidation plan; begin with cohort/denominator reconciliation. Do not rerun analyses merely because an old outline requests regeneration. Update this handoff after substantive progress; record decisions in DECISIONS and experiment evidence in the relevant family.

No new experiments, pipeline changes, clinical approvals or disclosure approvals occurred in this handoff update.
