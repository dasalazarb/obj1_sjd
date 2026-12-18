# Experiment register

Reconstructed 2026-12-18. Index of scientific questions, analysis designs, controls and historical variants, not a results database. 108 indexed design/control entries across 12 families; BA-NH-001 remains the umbrella. A row may encompass many runs, simulations or parameter combinations; the count is NOT completed experiments.

## How to use (read only relevant family)

| Family | Detail | IDs |
|---|---|---|
| 1 | [Data characterization and harmonization](experiments/01_data_characterization.md) | DC-001–007 |
| 2 | [Cohort and temporal reconstruction](experiments/02_cohort_temporal.md) | CT-001–006 |
| 3 | [Baseline clinical profiles](experiments/03_baseline_profiles.md) | BP-001–008 |
| 4 | [POP states and transitions](experiments/04_states_transitions.md) | ST-001–006 |
| 5 | [Disease activity and progression](experiments/05_progression.md) | PG-001–009 |
| 6 | [Associated factors](experiments/06_associated_factors.md) | AF-001–008 |
| 7 | [Secondary trajectories](experiments/07_secondary_trajectories.md) | TR-001–004 |
| 8 | [Nonlinear trajectories](experiments/08_nonlinear_trajectories.md) | NL-001–005 |
| 9 | [Pharma and translational evidence](experiments/09_pharma.md) | PH-001–014 |
| 10 | [Economic evidence gap](experiments/10_economic.md) | EC-001–002 |
| 11 | [Baseline phenotyping and Mapper](experiments/11_baseline_graph.md) | BG-REP-001, BG-011–035, BG-CC-001 |
| 12 | [Visit-level longitudinal phenotyping](experiments/12_longitudinal_graph.md) | LG-001–010, LG-REV-001, LG-SER-001 |

Original IDs preserved: BA-NH-001 (families 01–08), BG-REP-001, BG-CC-001 (11), LG-REV-001, LG-SER-001 (12). Use the exact run/scenario IDs from producer manifests, not these documentation IDs, for reproduction.

## Evidence and status

- **P** proposed; **I** implemented/design evidenced by source; **D** execution or implementation decision documented by a cited project guide, not independently revalidated here; **B** blocked/not estimable or gated as documented (may be conditional); **H** historical, superseded or archived design; **U** evidence gap. Codes may coexist. D is neither a verified numerical result nor clinical approval.
- For each actual run add separate execution status (not run, failed, completed, completed with limitations), input type (synthetic/real), scientific review (unreviewed, reviewed, inconclusive, null/negative, supported, superseded), and disclosure status. Null/negative means *observed evidence*, not absence of evidence, insufficient support or a blocked model.
- Evidence precedence: exact run manifests, configs, input/code hashes and original QC/results > dated implementation documentation and history > working notes or recollections. A passing test or a commit never proves results on clinical data.
- Preserve historical alternatives, failed and null runs, model fallbacks, non-estimable denominators, changed cohorts, sensitivity/ablation controls and rationale. Never overwrite an old inference with a new cohort result.
- This reconstruction covers accessible repository docs, upstream EDA README, selected historical commits and working-context leads. It is extensive for designs, not an exhaustive audit of all past chats, notebooks, HPC runs, archives or clinically approved findings. Economic work and full run-level history require further sources. No original clinical archive was revalidated, and no new clinical values were added to this public repo.

Phase 2 review (2026-12-18): existing restricted Screen/MNAR and complete-case graph artifacts received a scoped output/decision-rule review; see [family 11](experiments/11_baseline_graph.md) and [REV-05/06](DECISIONS.md#rev-05--baseline-representations-missingness-and-stability). No new experiment or raw-input reproduction, and no newly approved clinical result. Original clinical-family releases remain to be recovered.

## Current priority: manuscript

See [CONTEXT](CONTEXT.md) and [NEXT_STEPS](NEXT_STEPS.md). Begin with families 01–08 and selected Pharma analyses if relevant; verify exact releases and approved evidence before drafting Results. Baseline and longitudinal Mapper remain independent workstreams; do not promote exploratory topology or restart Full solely because an entry exists.

## Maintenance after each substantive change

1. Read the relevant family and existing decision. Add a stable ID only for a distinct question/design; register its sensitivity, control and null comparisons under that ID or linked IDs. Preserve other entries.
2. After a run record the following in the family doc or authorized run ledger, linking the exact producer manifest. Do not repeat raw outputs or patient data.
3. Update [DECISIONS](DECISIONS.md) only for actual decisions and [NEXT_STEPS](NEXT_STEPS.md) for the active handoff. Add disclosure-approved aggregate metrics only to [RESULTS_SUMMARY](RESULTS_SUMMARY.csv); unapproved outcomes remain in authorized storage.

### Run entry template

- Experiment ID / source scenario ID / run ID / date:
- Question and role (primary, secondary, exploratory, sensitivity, ablation, null/control):
- Input release/hash, population and eligibility, time origin, comparator, variable panel, config and code commit, seed and budget:
- Intended estimand/metric and decision criteria:
- Execution / software QC / input type / scientific review / disclosure:
- Authorized evidence pointer; denominator/unit, estimate and uncertainty, missingness, failure and limitations as permitted:
- Prior run or decision, changes from earlier version, next action:

Do not copy clinical or identifying artifacts to this public repository. The index is designed to avoid rereading the entire repository or prior chats for each task.
