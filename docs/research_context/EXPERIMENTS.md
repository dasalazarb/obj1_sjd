# Experiment register

Initialized 2026-12-18 from repository documentation and source code. IDs below are documentation index IDs, not existing application scenario IDs. The registry is not an exhaustive audit of prior experiments or evidence of execution.

## Indexed families
| ID | Family / question | Evidence available at initialization | Status |
|---|---|---|---|
| BA-NH-001 | Block A natural history and baseline characterization | [Story map](../block_A/story_map.md) | Documented execution; clinical interpretation incomplete per story map |
| BG-REP-001 | Baseline Graph02 representation, imputation and missingness sensitivity; Graph03 profiles | [Graph guide](../studies/graph/README.md) | Implemented workflow; review run-specific manifests before interpreting |
| BG-CC-001 | Outcome-blind complete-case Mapper on two frozen clinical panels | [Source](../../src/studies/graph/02_graph_complete_case.py), code revision 4aaf27e98fc280ee19dadb2971777d84a5899488 | Implemented; real-run outcomes not verified here |
| LG-REV-001 | Visit-level Mapper reference and candidate sensitivities | [Review contract](../studies/graph/02_current_pipeline_contract.md), [software validation](../studies/graph/02_validation_test_report.md) | Software tests documented; clinical gate not established by that evidence |
| LG-SER-001 | Additive episode serology representation and controls | [Implementation notes](../studies/longitudinal_graph/IMPLEMENTATION_NOTES.md) | Implemented; clinical/temporal provenance and independent validation pending in cited notes |

## BG-CC-001 — latest code-indexed baseline Graph experiment
- Question: can complete observed clinical panels support reproducible Mapper topology without imputation?
- Design: A fixed primary clinical panel; B secondary panel selected by documented observed availability threshold. Consumes the frozen Full release; inclusion requires all selected sources observed; assesses selection and clinical controls separately.
- Code-defined design: PC1/PC2 lens, PCA geometry, DBSCAN, fixed 3×3 cover grid, repeated subsampling and classic bootstrap, five column-permuted nulls. Inspect source for exact parameters and distinguish the compatible and strict criteria.
- Source: `src/studies/graph/02_graph_complete_case.py` (revision above); output producer paths are `outputs/{tables,qc,reports}/studies/graph/02_graph_complete_case/`.
- Evidence to review in authorized storage: QC summary, panel summaries, nodes, nulls, selection, clinical and temporal aggregate outputs; membership and individual artifacts remain restricted.
- Result/interpretation: not verified in this initialization. A GO criterion is technical reproducibility only, not clinical validity or a proof of a phenotype.

## Register maintenance
Add a new entry with a stable ID for a substantive experimental question, then individual run IDs where needed. Use statuses such as proposed, implemented, blocked, executed (unreviewed), reviewed, inconclusive, failed, superseded. Preserve prior runs and failed/negative results; distinguish real clinical inputs from synthetic fixtures. Do not backfill inferred results.

### Run entry template
- Experiment ID / run ID / date:
- Study and scientific question, hypothesis or exploratory objective:
- Design, comparator, selection, representation and parameters (link exact config):
- Input release/version, manifest/hash, code commit and seed:
- Intended metric and decision criteria:
- Execution / software QC / scientific status:
- Evidence pointers (authorized artifacts; public links only if disclosure-approved):
- Findings, denominator/uncertainty, limitations (approved for disclosure only):
- Related decisions and next steps:

Keep large run details in existing manifests, QC and restricted evidence stores. Register only a compact pointer here. Detailed clinical results do not belong in this public repository without disclosure approval.
