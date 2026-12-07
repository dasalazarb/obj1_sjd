# Sjögren’s disease | Baseline & follow-up explorer

A local research application downstream of the official Step 11 baseline. It
uses one patient at the official clinical baseline and consumes separate
Step 12 and Step 01 descriptive products. Clinical labels in the UI are in
English. The report uses Python’s local HTTP server, plain JavaScript and
the Plotly.js bundle shipped with the pinned Python Plotly package.

## Run

From the repository root in an authorized research environment, after the
upstream artifacts have finished publishing:

```bash
python -m pip install -r src/reports/baseline/requirements.lock
python -m src.reports.baseline.app --validate-only
python -m src.reports.baseline.app --host 127.0.0.1 --port 8050
```

Open http://127.0.0.1:8050 on the same computer or through authorized local SSH
forwarding. On HPC, run in an approved interactive environment. Loopback
binding assumes an appropriately isolated compute session. Runtime requires
only local assets and local source files. An offline install can use an
institution-approved wheelhouse.

`--validate-only` exits nonzero for a blocked baseline and lists the status
of optional modules and linkage separately. The application starts in a
diagnostic view if the baseline cannot be loaded. Refresh sources after
the upstream runs have finished. A failed refresh retains the prior
validated snapshot and marks it stale. The report verifies file hashes
before and after reads and reconciles artifacts against their producer
contracts. Upstream code has separate file writes. A coordinated published
release is still needed to establish source lineage for files that happen
to pass the same aggregate reconciliation.

## Source map

| Source | Default location | Required contents and overrides |
|---|---|---|
| Step 11 | `data/analytic/blockA/11_integrated_baseline_characterization/` | Baseline Parquet and its same-stem `.provenance.json`. Use `--baseline` and optionally `--provenance`. |
| Step 11 tables | `outputs/tables/block_A/11_integrated_baseline_characterization/` | Official Overall and By Pop Table 1, dictionary and variable availability. Use `--tables-dir`. |
| Step 11 QC | `outputs/qc/block_A/11_integrated_baseline_characterization/` | Structural and variable QC, when present. Use `--qc-dir`. |
| Step 12 | `outputs/tables/block_A/12_followup_characterization/` and `data/analytic/blockA/12_followup_characterization/` | Official summary, retention, patient metrics and gaps. Use `--followup-tables-dir` and `--followup-analytic-dir`. |
| Step 12 timeline | `outputs/qc/block_A/12_followup_characterization/` plus the stable Effective Parquet | Episode audit checked against the patient–episode spine for official visit sequence. Optional follow-up structural QC uses the same directory. Use `--followup-qc-dir` and `--effective`. |
| Step 01 | `outputs/tables/block_A/01_serological_profile/` and `data/intermediate/block_A/01_serological_profile/` | Numeric and categorical visit summaries, figure manifest and governed plotting Parquet. Use `--lab-tables-dir` and `--lab-plot-data`. `--lab-qc-dir` resolves the optional unit-audit fingerprint. |
| Reviewed linkage | Supplied by the research team | `--input-manifest` accepts the local, reviewed release document described below. |

The Step 01 plotting products are generated with the checkout's
`python src/block_A/01_serological_profile.py --make-longitudinal-plots`
invocation and the study's normal authorized inputs. The app only reads
published outputs. It serves the official Table 1 CSV values, including
producer formatting, and exports an aggregate CSV for the selected table
and cohort. The existing workbook remains the publication workbook.
Clinical fields are explicitly registered in `registry.py`. Unknown Pop
labels remain part of Overall and can be inspected as observed categories.
Missingness and range warnings are kept distinct from evaluability.

## Applying filters

Inspect a chart mark or use its keyboard-accessible summary table. Use
**Filter cohort** to apply the selection. A chip clears each filter.
Different variables use AND, categories of one variable use OR, and a new
selection on a variable replaces the previous selection. Histogram filters
use fixed release-wide edges, with a closed final bin. Edges are rounded
outward for ordinary numeric distributions. The ESSDAI × ESSPRI brush
retains the union of selected rectangles. The sidebar also accepts an
explicit closed numeric range. Both missing and invalid values are
excluded from numeric ranges. Coverage reproduces the Step 11 flags.
Numeric estimates also require a finite numeric measurement.

Native references in the supported charts show the complete module cohort
alongside the selected subset. The two groups overlap. Follow-up retention
uses the producer's exact day thresholds and all eligible patients,
including those with unknown duration. The gap interval plot uses
nonnegative dated intervals and the gap controls select patients with a
strictly greater gap. There are separate patient median and maximum gap
views. Dated and countable episodes have distinct totals.

A/B/C are retrospective history groups. Analyte and visit counts have their
own eligibility. Native lab profiles use published means and intervals.
Filtered means are calculated from governed observations. Filtered
bootstrap intervals require verified run settings and are omitted here.
Median/IQR remains available in the numeric profile. Numeric profiles
with mixed or undocumented units are disabled. Numeric and categorical
profiles consume different eligibility rules. The lab profile displays
unique patients for the chosen analyte and visit-level observation
statuses. All raw-date and patient-level data stay on the server.

## Linkage and release identity

Modules are independently viewable by default. A matching identifier is
one condition for linkage. Before enabling it, the research team must
verify that the artifacts use the same reviewed patient identifier
namespace and compatible lineage, source selection and clinical episode
definitions. Obtain the exact source digests from `--validate-only` after
the runs complete. Store the following manifest locally outside Git, with
the actual source reference and actual hashes:

```json
{
  "schema": 1,
  "key_namespace": "canonical-patient-id",
  "source_version": "reviewed-release-reference",
  "linked_modules": ["followup", "lab"],
  "sha256": {}
}
```

Populate `sha256` with the digests printed by validation. The baseline
requires `baseline`, `provenance`, `overall`, `by_pop`, `dictionary` and
`availability`. For follow-up include `metrics`, `gaps`,
`followup_summary` and `retention`. Include `visit_sequence` and
`episode_audit` when the timeline is enabled. For labs include
`lab_numeric`, `lab_category`, `lab_rows` and `lab_manifest`. A reviewed
manifest can approve either module individually. A stale manifest disables
linkage at startup. A previous linked snapshot is retained as stale if
refresh cannot revalidate it.

A cross-module filter uses unique patient sets and reports native, matched,
unmatched and selected counts. Historical predicates identify views
conditioned by observed follow-up or laboratory history. Multiple lab
predicates default to the same episode. The query API also supports
explicit `lab_join: "any_episode"` for analyses that allow conditions on
different visits. Clearing filters restores the module's native scope.
The lab profile A/B/C groups and the baseline Pop groups use different
source classifications.

The server is intended for authorized institutional use. It returns
aggregates and metadata through fixed routes and uses no-store response
headers. Browser storage contains only saved chart layout configuration.
This implementation supports local internal exploration and aggregate
Table 1 or follow-up CSV exports. External sharing and patient-level
figure exports require a separate reviewed release. No offline public
package, public deployment, swimmer traces or patient points are provided.

## Slide coverage

The crosswalk follows the 19 slides described in the implementation brief.
The deck and its historical numerical labels are reference material. All
analytic values come from the loaded release.

| Slide | Explorer view | Coverage |
|---|---|---|
| 1 | Overview scope, baseline population and release indicators | Implemented |
| 2 | Official baseline day 0 and subsequent episodes | Implemented as an episode schematic |
| 3 | Toggle illustrative raw assessment dates and clinical episodes | Implemented with illustrative labels |
| 4 | Official visit number × elapsed days, including beyond 10 years when present | Aggregate alternative to patient swimmers |
| 5 | Patients, countable and dated episodes, publication and dictionary fields | Implemented with source-specific denominators |
| 6 | Demographics, including selectable sex, race and ethnicity | Implemented |
| 7 | Overall ranked valid coverage and By Pop heatmap | Implemented with observed/evaluable counts and the three-color coverage scale |
| 8 | Disease activity and active domains | Implemented with median/IQR groups and selectable histograms |
| 9 | Activity & PROs by population, with SF-36 measures | Implemented as an interactive estimate matrix |
| 10 | Glandular, ocular, saliva, sicca, SSA/SSB and imaging | Implemented as selectable plots and indicators |
| 11 | Glandular, serology & labs by population | Implemented as an interactive estimate matrix |
| 12 | Phenotype overlap by population | Implemented with count and percent modes |
| 13 | Follow-up duration, visit rate, episode counts and gap distributions | Implemented with official summary and cohort filters |
| 14 | Observed retention and long gaps | Implemented using Step 12 landmarks and gap flags |
| 15 | Anti-Ro/SSA categorical profile by visit and A/B/C | Implemented with counts and full categories |
| 16 | C4 numeric profile | Aggregate mean/CI or median/IQR across A/B/C |
| 17 | IgG numeric profile | Aggregate mean/CI or median/IQR across A/B/C |
| 18 | Rheumatoid factor numeric profile | Aggregate mean/CI or median/IQR with sparse visits retained |
| 19 | WBC numeric profile | Aggregate mean/CI or median/IQR and visit-level coverage |

## Verification and study limitations

The implementation started from repository revision `d396257`. Step 11's
blob matches the brief. The 19-slide deck itself and generated Step 11,
Step 12 and Step 01 clinical artifacts were unavailable in this workspace.
Actual release parity, exact historical differences and field and unit
coverage for the study remain to be checked at the authorized site.
Baseline units that cannot be verified from the registered definition
are shown as unverified. Visit type and protocols require separately
validated mappings. The visit and lab figure alternatives shown above
use only aggregate estimates and counts.

Synthetic tests create producer-shaped artifacts using the read-only
summary helpers, then check release integrity, Table 1 parity, mixed
units, retention, typed links, aggregate-only HTTP routes and export.
Chromium exercises the three linked workflows, keyboard inspection, the
ten-slot workspace, presentation mode, responsive widths and stale request
handling.

```bash
python -m pytest -q tests/test_baseline_report.py
python -m pytest -q tests/test_baseline_report_browser.py
```

The browser suite requires Playwright and Chromium. Set
`SJD_CHROMIUM` for a locally installed executable and
`SJD_REPORT_SCREENSHOTS` if review screenshots should be written to
a scratch folder. The verified browser run used synthetic inputs only.
