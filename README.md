# SjD Analysis Project

This repository supports a Sjögren's disease (SjD) analysis workflow.
It is meant to keep the project organized from raw data to final tables and figures.

## Project goal

Analyze patient data, prepare clean datasets, and generate reproducible results for reporting.

## Main workflow

1. Store original files in `data/raw/`.
2. Prepare analysis-ready data with the project scripts.
3. Save intermediate files in `data/intermediate/` when needed.
4. Save final datasets in `data/analytic/`.
5. Export tables, figures, and logs to `outputs/`.

Block A has a single directional characterization boundary: Step 10 publishes
the canonical `patient_id × clinical_episode_id` integrated dataset; Step 11
selects only `is_clinical_baseline == True` for the canonical patient-level
baseline, Table 1, availability, and baseline QC; Step 12 independently
describes longitudinal follow-up from the same Step 10 product. Downstream
analyses must consume the Step 11 baseline rather than reconstructing one.

Component guides cover the [Block A study map](docs/block_A/story_map.md),
[Pharma deck](docs/studies/pharma/README_stage05.md), and
[Longitudinal Graph](docs/studies/longitudinal_graph/IMPLEMENTATION_NOTES.md).
The [structural cleanup notes](docs/limpieza_estructural.md) record output
paths, archived tests, and the contracts for frozen evidence.
The [modularization notes](docs/modularizacion.md) map the private packages,
entrypoints, and verification.

The [interactive baseline and follow-up explorer](docs/reports/baseline/README.md)
uses the published Step 11, Step 12 and Step 01 descriptive artifacts.

[Semantic harmonization](docs/semantic_harmonization/README.md) runs after Step 10
and publishes the canonical Effective episode parquet directly in
`data/analytic/semantic_harmonization/`, together with its CSV and a
pseudonymized review-only `to_share.csv`. All operational studies use the same
stable Effective path by default; historical runs are not auto-selected.

Step 13 consumes the frozen integrated longitudinal clinical-episode dataset
and produces the canonical Block A disease-activity progression analyses. It
must not rebuild clinical episodes, baseline, ESSDAI, ESSPRI, or Pop states.

Step 13 requires all 12 ESSDAI ordinal domain columns, including
`essdai__glandular_ordinal_score`. Step 06 derives that score exclusively from
`essdai__gland_swell`, independently of the aggregate glandular phenotype;
Step 10 publishes it. Existing inputs without it must be regenerated in order:
Step 06, Step 10, then Step 13. Refresh Step 11 if its baseline schema must
include the new fields; Step 12 does not use the new glandular score.

Continuous ESSDAI and ESSPRI models select a valid random-intercept MixedLM or
fall back to patient-clustered Gaussian GEE when convergence, covariance,
boundary or Hessian checks fail. Both attempts are preserved in QC, and
ESSDAI sensitivities attempt random slopes and quadratic time when supported.
Domain inference uses patient-clustered OrdinalGEE, then active/inactive
binomial GEE if estimable; BH-FDR includes only valid domain models. Trajectory
figures show the selected model's marginal prediction and covariance-based
95% CI.

Descriptive windows use the official baseline and one episode per patient per
follow-up window, selected nearest its center (first eligible after five years).
ESSPRI uses all repeated patients as primary; a span of at least six months is
reported as sensitivity. KM describes first-observed events, reports event
proportions separately from person-time rates, and suppresses the median if
there are fewer than five events or fewer than five patients at risk when the
curve first crosses 0.5. These are explicit descriptive support rules.
Step 13 regenerates its outputs by default, so the standard command can be
rerun after updating upstream inputs. Use `--no-overwrite` to protect existing
outputs; `--dry-run` validates inputs and reports the domain contract without
fitting the final analyses.

Step 13 also reports observed patient-level absolute ESSDAI changes using both
±3 and ±5 prespecified descriptive/sensitivity thresholds. Separate ever-observed
and baseline-to-last endpoints, baseline Low/Moderate/High strata, patient
reconciliation/crosstabs, eligibility/integrity QC and four complementary PDF
figures preserve the existing category-transition analyses and Step 14 legacy
+5 sensitivity. See [absolute ESSDAI change definitions and outputs](docs/block_A/13_essdai_absolute_change.md)
for denominators, same-date selection and observation limitations.

Additional Step 13 products include trajectories colored by never / ever-not-last /
ever-and-last observed worsening, aggregate Wilson summaries by follow-up duration
and assessment count, mathematical baseline change opportunity, and refinement QC.
The original final-change trajectories and primary denominators are preserved.
Follow-up bands describe post-baseline observation opportunity, not fixed-horizon
risk or causal differences. Ever-and-last does not estimate persistent worsening;
ever-not-last does not establish remission. No patient-level data or trajectory
figures should be published without the applicable institutional disclosure review.

Step 14 evaluates associations between earlier clinical, serological, glandular,
laboratory and ESSDAI-domain characteristics and subsequent progression. It uses
the official Step 11 baseline, adjacent Step 10 clinical intervals and Step 13
progression definitions. Baseline Cox/trajectory, lagged Gaussian GEE, incident
domain risk sets and support-gated secondary cross-domain models have separate
outputs, temporal QC and FDR families. See
[Step 14 implementation and review guide](docs/block_A/14_risk_factors_progression.md).
Run `python src/block_A/14_risk_factors_progression.py --dry-run` to validate
contracts and inspect feasibility before fitting the associations.

The explain-why extension adds versioned Step 13 observed-pattern descriptions
(including insufficient dates and discordant-date sensitivity), preserving all
original endpoints. Run Step 14 with `--explainwhy-audit-only` for a separate
availability/feasibility bundle without fitting models. Missing canonical inputs
are reported explicitly; new delta3 association models remain gated. See the
[protocol and reproduction guide](docs/block_A/13_14_explain_why_extension.md) and
[implementation/validation log](docs/block_A/13_14_explain_why_implementation_log.md).

Step 13 has an isolated opt-in observed-patterns v2 mode. It preserves the
official clinical baseline and all historical products, permits a later ESSDAI
observation index when the official score is missing, and classifies direction
from two distinct dates with provisional evidence. Intermittence requires at
least three dates. Step 14 remains unchanged. Run:

```bash
python src/block_A/13_disease_activity_progression.py --observed-patterns-v2 --dry-run
python src/block_A/13_disease_activity_progression.py --observed-patterns-v2 --no-overwrite
```

This mode writes only versioned v2 products; deliberate `--overwrite` reruns
back up prior v2 files. See the [v2 definitions, dictionary, QC and validation](docs/block_A/13_essdai_observed_patterns_v2.md).
Canonical inputs were unavailable during implementation: real-cohort validation
and clinical/disclosure review remain pending.

## Step 13 primary observed-pattern workflow (v2)

A standard Step 13 run now produces the established official-baseline analyses **and**
the v2 observed ESSDAI pattern bundle in the same run:

```bash
python src/block_A/13_disease_activity_progression.py
```

v2 is the **primary presentation** for the four observed pattern labels and
expanded ESSDAI-index cohort. Older official-baseline results remain separately
named and retain their historical denominators; they are not renamed or
silently relabeled as extended-cohort estimates. The new v2 figures appear in
`outputs/figures/block_A/13_disease_activity_progression/`:

- `13_essdai_observed_pattern_aggregate_v2.pdf`
- `13_essdai_index_support_v2.pdf`
- `13_essdai_pattern_by_index_source_v2.pdf`
- `13_essdai_pattern_by_index_state_v2.pdf`
- `13_essdai_pattern_by_baseline_pop_v2.pdf`
- `13_essdai_individual_trajectories_delta3_v2.pdf`
- `13_essdai_individual_trajectories_delta5_v2.pdf`

`--observed-patterns-v2` remains a fast **v2-only** execution path when
the legacy analysis need not be recomputed. `--legacy-only` explicitly
reproduces the old run without publishing v2. Never compare the legacy
143-patient official-baseline figures with the 153-patient extended v2
figures as if they used the same index or estimand. These are **reference
counts from one reviewed run**, not hardcoded cohort expectations.
The v2 plot of individual paths is privacy-sensitive and must not be
disclosed without institutional review. Both 2-date direction labels and
3+-date intermittence labels are observational, not biological persistence.
Step 14 still consumes official Step 11 baselines and unchanged Step 13
endpoint definitions; its cohort must not be silently extended.

## Key folders

Step 14 now also offers an explicitly isolated inclusive ESSDAI-index analysis
with `--explainwhy-inclusive-main`. Both eligible Step 13 v2 index routes are
primary in this new family; historical Step 14 remains unchanged by default.
See [the input contracts, invocation, sensitivities and validation status](docs/block_A/14_explainwhy_inclusive_v2.md).
Canonical clinical inputs were unavailable during implementation; software
validation does not establish real-cohort or institutional closure.

- `data/`: project data files
- `src/`: analysis and processing scripts
- `outputs/`: generated results

Block A commands live in `src/block_A/`. Their helper modules live in
`src/_internal/block_A/`, with one directory per owning command. Each directory
uses the script's filename stem with a leading underscore so Python can import it.
For example, `13_disease_activity_progression.py` uses
`src/_internal/block_A/_13_disease_activity_progression/`.

## Important note

Do not edit the original raw data. Keep all changes reproducible through scripts.

## Baseline Graph02 → Graph03 study

Run `python src/studies/graph/run_graph_study.py` from the repository root to
execute the full configured exploratory baseline study without required flags.
Graph02 freezes topology with artifact hashes; Graph03 consumes that exact release
for descriptive N1/N2 characterization, Pop context, quality checks, and gated
post-index analyses. The [Graph guide](docs/studies/graph/README.md) covers the
active workflow. The [N3 archive](old/graph03_n3/README.md) records phases 03c–03g.

Graph02 incluye seis sensibilidades transversales de missingness R0/R2 (`-I`, `-D`, `-M`),
con panel fijo, refit por réplica y artefactos con hashes; Graph03 conserva las
representaciones históricas. El protocolo y sus límites están en la guía anterior.

## Longitudinal Graph / Model A

Model A asks how observed patients move through a visit-level clinical landscape.
It consumes the canonical Step 10 `patient_id × clinical_episode_id` integrated
longitudinal dataset and the canonical consecutive-episode interval spine. Unlike
the baseline `studies/graph` analysis (one baseline observation per patient), it
first builds a time-blind reference Mapper from eligible clinical visits and only
then overlays actual consecutive visits. Mapper proximity is never treated as a
temporal transition.

The execution order stays **01 → 02 → 03 → 04**. Run only the numbered scripts:
01 prepares inputs, 02 builds Mapper and runs its QC, 03 analyzes temporal flow
after scientific approval, and 04 characterizes transitions. The `_review/`
directory contains internal modules imported by 02/03; it adds no execution steps.

Prepare inputs with Script 01; use Script 02's versioned review commands documented
below to consume the frozen reference and evaluate candidates:

```bash
python src/studies/longitudinal_graph/01_prepare_longitudinal_data.py
python src/studies/longitudinal_graph/02_run_longitudinal_mapper.py --help
```

Historical S3/S2 names and results remain historical references. New review runs
use S4 names for an unchanged visit comparator, hsCRP transformation/winsorization
and ablation, equal patient mass, no PRO, approved PRO-summary/common feature
whitelists, observed-pair redundancy pruning and full80 PCA. Empty or unapproved
clinical whitelists produce `not_applicable`, with a reason. Legacy reproduction
retains its prior S3 sensitivity names in a separate create-only bundle.

Each scenario records exact features, transformation, PCA and Mapper parameters,
status, support and coverage. PC1/PC2 remain the lens and all retained PCs are used
for clustering. Loading fractions use the sum of squared loadings **within a PC**;
they are not percentages of total variance. RobustScaler does not clip extremes.

Before temporal analysis, inspect `02_longitudinal_mapper_summary.json`, the
scenario/representation manifests, loading/family/scale/lens diagnostics, cover
occupancy/noise tables, coverage strata and original interval endpoint QC.
`02_mapper_admin_availability.csv` explicitly marks missing confounders, and
`02_mapper_admin_association.csv` adds patient-vector permutations to descriptive
visit-level V. Missing variables or absence of a flag do not prove no confounding.
01 now retains raw values and an observation mask; 02 contrasts original-pair PRO
correlations against the historical imputed-state pruning, and audits serology
eligibility without changing the eligible upstream feature set.

`02_mapper_bootstrap_replicates.csv` refits preprocessing, representation and the
Mapper after resampling complete patient series. Support counts original unique
patients even for duplicate draws. Matches use patient and then visit Jaccard on
common sampled patients; splits, merges and unmatched structures remain visible.
ARI includes comparable hard visits, patients and label counts; one label or a
small subset cannot establish stability. Components, modularity communities and
macrostates have separate identities. `branch_id` remains undefined until the
researcher documents the topology definition; the branch stability file explicitly
labels its current component QC. See the bootstrap summary for pending checks.

The membership contract is unchanged: `mapper_graph_covered` means any graph node,
while `mapper_covered` means a supported macrostate for Script 03. Weights use
`equal_weight_per_supported_node`, rather than a silently introduced temperature
rule. Exclusive visit/patient coverage categories reconcile to the input universe;
macrostate patient sets may overlap. Endpoint QC uses original consecutive
intervals and never connects across a missing intermediate visit.

The two reference PNGs now show all nodes with the same geometry: one colors
connected components, the other colors communities and labels support. Edges are
shared visits, not temporal transitions. Additional diagnostic figures cover lens
distributions, occupancy, PCA dominance, coverage and sensitivity comparability.
04 records whether each variable was actually used in the post-pruning primary
Mapper; a held-out variable still requires proxy-dependence review.

Script 02 defaults to `candidate-qc`, reads a sealed historical S3-primary and
publishes S4 alternatives under `--output-root/runs/<run-id>`. A bare invocation
generates a unique UTC run ID and uses the only available seal or historical
archive. An archive is audited in place and sealed externally on its first full
run. If there are several references, select one with `--reference-run-id` or
`--reference-root`; it never chooses the latest silently. The seal lives outside
the archive. Existing runs and
historical outputs cannot be overwritten. Missing G0 reference evidence blocks
candidate execution. `--dry-run` does not fit, seal or write outputs. The original
algorithm can be reproduced under `--mode legacy-reproduction` in a new run.
Candidate policy is in `methodology_review.yaml`; historical `config.yaml` remains
unchanged. Run manifests record code/config/input/artifact hashes and seed.

The scientific gate never autoapproves flow. Missing branch evidence blocks branch
inference; other unavailable validations remain explicit. Review coverage,
comparability, patient stability, administration, observability and circularity,
and document the investigator's decision, date, SHA and justification before
using 03/04 for scientific inference. A technically completed run is not approval.
No all-in-one command runs those stages. Script 03 defaults to `reference-only`.
After documented scientific approval, its `approved-temporal` mode requires the
exact reviewed run manifest, scenario readiness and approval record before it
writes an isolated temporal run. An explicit `--allow-blocked-preview` writes a
separate bundle marked `EXPLORATORY_NOT_FOR_INFERENCE` and retains the official gate.

[Current contract and commands](docs/studies/graph/02_current_pipeline_contract.md) and
[validation evidence](docs/studies/graph/02_validation_test_report.md) document full/supported
graph exports, coverage, patient refits, administrative availability, circularity
and open scientific decisions. Clinical data and the historical archive were
unavailable in this workspace; published experiment aggregates are synthetic only.


## Section 5 comorbidity analysis

Section 5 now treats the project Codebook as the source of truth for variable semantics.
`rheumatological_comorbidities__` fields are summarized at baseline with mutually exclusive documented-status categories: confirmed/present, history only, documented with unspecified status, and not documented. Only confirmed/present records contribute to rheumatological prevalence summaries or non-causal progression associations.

`past_medical_history__` fields and `sjogren's_syndrome_history__` fields are summarized separately as documented historical information. They are not used as baseline rheumatological prevalence inputs, longitudinal comorbidity events, risk-set definitions, event dates, cumulative histories, or progression-model exposures.

The required Section 5 outputs are grouped by producing script under `outputs/tables/block_A/<script>`, `outputs/figures/block_A/<script>`, `outputs/qc/block_A/<script>`, and `outputs/logs/block_A/<script>`. Generated intermediate and analytic data follow the same `<script>` subdirectory convention under `data/`. Scripts whose names begin with `00_` retain their shared bootstrap paths. The legacy comorbidity event-rate outputs are intentionally not produced.


### Step 16: comparative secondary trajectories

[Step 16 methodology and CLI](docs/block_A/16_compare_secondary_trajectories.md) describe
read-only comparisons within fixed ESSDAI v2 groups, feasibility gates,
patient-clustered models, sensitivity/FDR, and transactional aggregate exports.
Start with `python src/block_A/16_compare_secondary_trajectories.py --analysis feasibility --dry-run`.

### Step 17: nonlinear temporal heterogeneity

[Step 17 methodology, CLI and validation limits](docs/block_A/17_nonlinear_temporal_heterogeneity.md)
describe a single command for nested linear/common-curvature/group-curvature
models, supported means, changes, velocities and six-pair simultaneous bands.
The ±3/±5 analyses and sensitivities remain separate and upstream products are
read-only. An explicit cutoff is required:
`python src/block_A/17_nonlinear_temporal_heterogeneity.py --data-cutoff 2026-10-27 --dry-run`.
Synthetic validation does not establish real-cohort feasibility or clinical findings.
