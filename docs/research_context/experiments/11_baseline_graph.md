# Baseline phenotyping, representation and Mapper robustness

Reconstruction: 2026-12-18. BG-REP-001 and BG-CC-001; method-driven experiments serve clinical questions. Historical releases remain distinct.

Status codes: see [master register](../EXPERIMENTS.md). A design row is not a claim of an executed run. Metrics and clinical results require the original authorized run evidence.

| ID | Question / experiment | Design and comparisons | Status / evidence |
|---|---|---|---|
| BG-REP-001 | Graph02 baseline representation sensitivity | Frozen historical R0=S3 reference, Graph03 descriptive follow-up; do not choose reference by outcome | I; Graph guide |
| BG-011 | Graph01 exploratory phenotype | Baseline clinical feature catalogue and I0 median/mode; historical exploratory Mapper/representation, not directly interchangeable with Graph02 cohort/panel | I/H; Graph guide |
| BG-012 | Historical selection and weighting | S0–S4 selection/scaling/PCA; S3/S4 identical columns, S4 LAB group weights; compare PCA and source lineage | I/H |
| BG-013 | Alternative representations | R0 family-balanced PCA, R1 S4, R2 hierarchical MFA by domain/subdomain, R3 Gower + MDS lens (Gower clustering), R4 FAMD; clinical approval gate for R2 | I; exploratory |
| BG-014 | Geometry/lens/grid sensitivity | D1–D6 lens versus clustering space; 6/8/10 cover cubes × .30/.40/.50 overlap; secondary UMAP if available; frozen geometry replay | I; historical grid |
| BG-015 | Resampling and community alignment | 200×80% subsampling for eligible R0/R2/R3, secondary 60; separate 100 classic bootstrap for R0/R2; full refit, Hungarian/Jaccard, split/merge, Wilson and coassignment | I; historical protocol; newer paired budget below |
| BG-016 | Ablations and controls | A1 clinical domain, A2 family, A5 context exclusion, A6 construct, valid-unit panel, permutation controls preserving marginal/masks; refit entire pipeline | I |
| BG-017 | Non-Mapper comparators | K-medoids/ hierarchical K=2–5 and refit; kNN structural control; geometry and coverage audit | I |
| BG-018 | Observation-only controls | M0 deduplicate masks; N2a clinical mask, N2b verified administration, N2c joint, N2d domain/instrument-balanced; historical N2 mixed, preserve no-variation NOT_ESTIMABLE | I |
| BG-019 | Mask/value fusion and falsification | M1 equal energy; N5 permute mask rows, N6 within protocol/era (199 permutations); logistic coverage diagnostics with training-only prep and repeated CV | I; not mechanism identification |
| BG-020 | Historical missingness I/D/M | R0/R2 fixed panel -I low-rank, -D observed pair distance (2 domains, ≥40% shared weight; 25/50 sensitivity), -M mask fusion .25/.10/.50/0, SVD ranks 2–4; incomplete pairs remain NA | H/I; 5b5a87a4 |
| BG-021 | Factorial missingness v3 | A reference, B value reconstruction, C mask, D same B+C; six contrasts across R0/R2, MDS, -I/-M/-D/-DG; mask provenance and support, weight 0/.10/.25/.50 | H/I; 14a20ec67 |
| BG-022 | Historical imputer benchmark | Median/mode, regularized low rank, ridge/logistic chains, PMM 5 donors; 10/20% artificial MCAR-like, instrument/domain, context-dependent and simulated MNAR masking; paired error/coverage gates, no outcome selection | H/I |
| BG-023 | Historical uncertainty and delta | 20 PMM realizations if supported, fixed cohort vs patient refit, nested draws and ±0.5 MNAR sensitivity by eligible reason; no mechanism inference | H/I |
| BG-024 | Frozen Screen demographic ablation | Single demographic removal and independent original C0 recruitment audit; preserve original reference/panel, reviewed enrollment protocol/year source only | I; frozen Screen plan; real output review pending |
| BG-025 | Current reconstruction methods | I0 median/mode reference; I1/I3/I4/I5 permitted residual ABB after valid fit, I6 ABB directly, I2 regularized continuous NMF plus typed donors, I5 missMDA R0/R1/R4; NATIVE/COMMON fixed definitions | I; current guide |
| BG-026 | NMF targeted diagnosis | 100/300/500 iterations × 3 starts; ROW_ABSTAIN vs EXCLUDE_INCOMPATIBLE; NNLS supported coordinates, retain observed cells; 300 selected NMF only, Smoke 50; SVD historical separate | D/I; documented implementation decision, no new performance value |
| BG-027 | FAMD imputation diagnosis | NOMINAL_ONLY vs NOMINAL_BINARY; retain original schema, drop constant sources only from fit, unresolved targets remain; R retry only documented rank/convergence failure | D/I; documented configuration decision |
| BG-028 | Focused recheck MNAR | MNAR 20% I0/I5 identical panels/masks, identical COMMON links to NATIVE; inductive vs transductive losses separate; no Mapper in diagnostics | I; Screen diagnostics |
| BG-029 | Current fusion factorial | I0 B1/B2/B3 × 0/.05/.10/.20/.30/.50/1; zero fusion geometry not automatically native, one links mask-only; B4/B5/B6 evidence gates; compare matched masks and seeds | I/B as applicable |
| BG-030 | Node and edge stability | Full paired 200 subsamples/100 bootstraps for primary scenarios; size strata, best Jaccard and secondary Hungarian, joint endpoints, connectivity, support fidelity, dual-mode robustness; denominator zero is NA | I; current protocol |
| BG-031 | Clinical profile of frozen maps | Graph03 descriptive N1 defining, N2 related, observation-linked and unreviewed sources; node and edge A-only/shared/B-only, observed denominators, selected anchor and verified windows | I; no independent inference |
| BG-032 | Aligned scenario clinical comparisons | NATIVE/COMMON, I*/I0, R1–R4/R0, history, native/PCoA, fusion/zero/mask; unique matches only, retain split/merge/unmatched and avoid pooled dependent nodes | I; consolidated Graph03 |
| BG-033 | Historical N3 independent endpoint investigation | 03c adjudication, 03d eligibility, 03e controlled inference, 03f dated measurement provenance, 03g readiness; archived 2026-11-24 after blocked estimator readiness | B/H; archive explicitly reports zero estimators in final audit; not null clinical association |
| BG-034 | Smoke/Screen/Full and parallel equivalence | Synthetic Smoke separate from clinical; compare scientific outputs with timing fields excluded; preserve seeds, cache identity, masks and denominators; clinical gates separate | I; do not treat software QC as clinical confirmation |
| BG-CC-001 | Complete-case Mapper, no imputation | Two frozen panels: fixed primary A, B selected by observed availability; all sources observed, selection audit; PC1/PC2/PCA/DBSCAN, 3×3 grid, subsampling + bootstrap, five permuted nulls, compatible vs strict criteria | I; 4aaf27e98; existing restricted output/rule review completed 2026-12-18; Full lineage and approved record pending |
| BG-035 | Bounded feasibility pilot | Independent outcome-blind candidate clinical/encoder representation gates on frozen Graph02 cohort; no automatic selection or clinical validation | I; 359546ad1, 4c1bf372d; inspect exact config and original outputs |

## Interpretation and evidence closure
- Each graph release has its own cohort, input hash and scenario registry; a stable historical community is not a finding for a later Screen/Full release. Do not compare unlike budgets or geometry. Topological coverage, stability and clinical relevance are different.
- Retrieve restricted release manifest, replication and experiment registry, imputation and missingness diagnostics, node/edge stability, nulls, selection summaries and clinical profiles. All member-level files remain restricted. Record unsuccessful/non-estimable fits even when no graph is emitted.
- Graph03 archived N3 can be reopened only with independent, dated evidence and explicit clinical approval; Graph04 disabled. BG-CC compatible/strict criteria are purely technical. Current manuscript priority defers further Mapper search.

## 2026-12-18 scientific review
- BG-028/BG-034: restricted Screen and focused diagnostic snapshots reviewed, including available release metadata and checksums. These are not an approved Full clinical release. The original NMF/FAMD comparisons and paired Full evidence remain required for method promotion.
- BG-CC-001: existing saved technical decision tables reviewed against implemented compatible/strict rules; no new graph, resampling or fitting. Restricted outcome not transcribed here. Upstream source reproducibility and disclosure approval remain outstanding. See [REV-05/06](../DECISIONS.md#rev-05--baseline-representations-missingness-and-stability). This review does not authorize further runs or downstream inference.

## Sources
- [Graph guide](../../studies/graph/README.md)
- [Pipeline config](../../../src/studies/graph/configs/pipeline.yaml)
- [Archived N3](../../../old/graph03_n3/README.md)
- [Complete-case source](../../../src/studies/graph/02_graph_complete_case.py)
- [Feasibility pilot commit](https://github.com/dasalazarb/obj1_sjd/commit/359546ad1462ab22d292150e5430d7f450d01666)
