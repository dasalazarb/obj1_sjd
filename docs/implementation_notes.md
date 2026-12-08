# Graph02 v2 reconstruction and observation

The versioned protocol is available through the Graph02 entrypoint. It extends the
existing baseline feature catalog, Pharma00 provenance checks, R0–R4 adapters,
Mapper/DBSCAN and community engine, resampling, and Graph03 release reader. The
unit of analysis remains the patient at the existing clinical baseline episode.
The longitudinal source is used for observation profiles only when the
collection and direct-observation evidence is available.

## Run the protocol

Run from the root of the checkout in the study's authorized Python environment.
The Graph dependencies are listed in `src/studies/graph/requirements.txt`.
Optional I5 paths require `Rscript` and the R package `missMDA` already installed
in that environment.

```bash
python src/studies/graph/02_graph_representation_sensitivity.py --help
python src/studies/graph/02_graph_representation_sensitivity.py --profile smoke --output-dir /path/to/authorized/results --resume
python src/studies/graph/02_graph_representation_sensitivity.py --profile full --preflight-only --output-dir /path/to/authorized/results
python src/studies/graph/02_graph_representation_sensitivity.py --profile screen --output-dir /path/to/authorized/results --resume
python src/studies/graph/02_graph_representation_sensitivity.py --profile full --output-dir /path/to/authorized/results --resume
```

The default clinical input is
`data/analytic/semantic_harmonization/10_integrated_longitudinal_clinical_episode_effective.parquet`.
Supply `--input /path/to/effective.parquet` and, where needed, `--pipeline-config`
with the matching Pharma00 candidates and their audit. The CLI reports a missing
canonical source and requires a usable explicit path for an alternate release.
`--config` selects the versioned reconstruction YAML in addition to the Graph
pipeline configuration. `--stage` runs through a named stage. A prior stage
result and a complete release have separate destinations under
`<output-dir>/{clinical,synthetic}/<profile>/<run-key>/<stage>`.

Smoke creates synthetic inputs through the existing Pharma00 producer when
called without `--input`. Screen requests three I1 draws, 25 priority
subsamples, and a reduced Mapper grid. Full requests 20 I1 draws, 200
subsamples for each priority configuration, and the versioned Mapper grid.
Workers are limited to one per process. On an authorized Slurm/HPC checkout,
activate the project environment before submission or set `GRAPH02_PYTHON` to
its interpreter.

```bash
sbatch src/studies/graph/run_graph02_reconstruction.slurm screen /path/to/authorized/results
sbatch src/studies/graph/run_graph02_reconstruction.slurm full /path/to/authorized/results --stage reconstruction
sbatch src/studies/graph/run_graph02_reconstruction.slurm full /path/to/authorized/results
```

The zero-argument Graph02 and existing combined study runner retain their
previous configuration and output contract for existing callers. The
profile-based runner skips R0/R2 `-M`, `-D`, the old factorial sensitivity,
and M1 concatenation. The historical release readers remain available.

## Input and representation decisions

- The existing Graph01/Pharma00 code determines feature eligibility, the
  baseline episode and QC'd values. The new typed panel stores categorical data
  once per original source and expands only the selected Graph01 dummy columns.
  Reserved administrative fields, outcomes and independent validation anchors
  are excluded from reconstruction features. Those exclusions can change a
  candidate panel relative to its frozen historical reference.
- Optional `observation_evidence` is a Parquet file keyed by `patient_id, feature`.
  Its remaining fields are `applicability` with values `APPLICABLE`,
  `NOT_APPLICABLE`, or `UNKNOWN`, nullable Boolean `collection_opportunity`
  and `missing_reason` using the audited reason codes. The feature key is the
  original source column. Effective availability records valid baseline values,
  while direct observation requires documented evidence. Unknown applicability
  is eligible for the main reconstruction under the declared setting
  `allow_unknown`. Design-associated and nonapplicable cells are protected.
- Optional `temporal_evidence` is a Parquet file keyed by
  `clinical_episode_id, feature` and carries Boolean `collection_opportunity`
  and `directly_observed` flags. B4 summarizes verified clinical visits against
  the baseline anchor using the configured relative windows. B2/B3 report
  documented denominators when present and an explicitly labelled raw profile
  where evidence is unavailable. B5/B6 require documented cause evidence.
- The native panels retain the active definition of each representation. R0
  uses family-balanced PCA and R1 uses the existing nested LAB group balance.
  R2 uses the existing construct/subdomain/domain weighting and clinical
  eligibility map. R3 uses one source per variable, Gower for clustering, and
  metric MDS for the lens. R4 uses FAMD scaling and category-frequency weighting.
  The common panel intersects the original selected encodings before applying
  support gates. Every registered R/I combination identifies its panel and
  feature set, including unestimable and inapplicable cases.
- The fusion branch uses PCoA at every weight and passes the matching
  dissimilarity to Mapper. It includes a separate zero-weight lens contrast and
  links reused mask-only endpoints. Partial Gower distances publish the shared
  weight, eligible weight and shared clinical domains. Pairs below either
  threshold have undefined distance. The R3 sensitivity retains native metric
  MDS when the full pairwise matrix is estimable.

## Reconstruction and evidence

| Method | Implementation |
| --- | --- |
| I0 | Training median for continuous values and deterministic modes for typed classes. |
| I1 | Bootstrap Ridge with observed training donors for predictive mean matching. Penalized logistic conditionals for typed classes use a weighted likelihood bootstrap and stochastic category draws. Ordinal draws stay on documented levels. Each draw runs Mapper separately. |
| I2 | Training-fold tuned low-rank completion with projection on fixed loadings. Typed categorical targets use I0, labelled `I2_NUMERIC_PLUS_I0`. |
| I3 | Iterative regression and classification forests, using the preceding sweep when the change worsens in both feature types. Test rows never fit the forests. |
| I4 | Mixed Gower KNN with training donors, family weights, minimum shared weight and a minimum donor count. |
| I5 | Cohort-local regularized missMDA PCA for R0/R1 and FAMD for R4. R3 is inapplicable. R2 reports the absence of a validated hierarchical MFA completion adapter. The inductive benchmark skips these transductive routines. |

The outer folds split patients and rerun feature selection and support on the
training fold against the fixed upstream QC catalog. Shared artificial masks
support MCAR, MAR, family blocks and a simulated MNAR scenario. Metrics expose
the number of hidden, reconstructed and comparable-to-I0 cells. A continuous
delta sensitivity shifts only reconstructed cells. Temporal target hiding
requires upstream evidence that a target can be removed before its derivation or
episode assignment. It is recorded as unestimable under the current lineage
contract. This differs from B4, which can use documented observation counts.

Sampling stability refits the input selection, reconstruction, representation,
lens and Mapper. Imputation stability uses a fixed cohort and a separate
community comparison across I1 draws. Consensus gives equal weight to
representations and then methods, followed by draws within a method. Pair
denominators track valid patient assignments. Exploratory cores require every
within-core pair to satisfy the configured support and co-membership criteria.

## Release and validation

`02_release_manifest.json` records the versioned input and config hashes,
profile, seed, software versions, checksums and scientific status. Where the
historical R0 reference is available, `02_graph_release_manifest.json` freezes
the existing Graph03-compatible membership, graph and observed-baseline
contracts along with the versioned artifact checksums. The alternate
configurations and controls are stored as sensitivities. The profile does not
promote a different reference automatically. Results with an unavailable
historical R0 can still retain their research descriptor without a Graph03
handoff. Use the exact release path for a clinical Graph03 run.

```bash
python -c 'import sys; from src._internal.studies.graph.stage02.s02_contracts import validate_release; validate_release(sys.argv[1])' /path/to/release/02_graph_release_manifest.json
python src/studies/graph/03_graph_community_characterization.py --graph02-release /path/to/release/02_graph_release_manifest.json
python -m pytest -q tests/test_graph02_reconstruction_v2.py
```

Graph03 reads and validates the frozen artifacts without fitting a reconstruction
or topological model. Each released experiment lists its status and coverage
denominators. Patient IDs, masks, pair matrices, reconstructed caches and
patient-level figures stay inside the authorized run or cache directory.
`--resume` verifies complete artifacts and can reuse content-addressed
reconstructions and resampling refits. The versioned run writes under a
dedicated destination and does not replace the canonical Graph03 input.

Only synthetic evidence was generated in the implementation environment
(`CLINICAL_RUN_NOT_EXECUTED`). The canonical clinical input was unavailable.
`Rscript` was also unavailable, so the I5 adapter was checked for its dependency
gates and its runner API was checked against missMDA source. Execution under R,
hierarchical MFA completion, temporal target hiding, and clinical review remain
open. Profile budgets and synthetic topology results do not establish clinical
validity.

The synthetic release test exercises all five native representations with
I0–I4, the 30 logical R/I cells, all six observation-mask requests, the split
Graph03 reader, checksum failure after artifact tampering, and resumability.
It checks that unsupported matrices retain their reported state. The broader
regression run exposed an existing Phase D test that still resolves the
archived `03c_graph_n3_clinical_adjudication.py` at its old path. The same
failure reproduces on the unchanged base revision.
