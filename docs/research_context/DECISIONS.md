# Methodological decision log

Initialized 2026-12-18. Entries summarize already documented repository contracts; they do not create new investigator approvals. The cited sources are authoritative.

| ID | Documented decision / scope | Rationale and implications | Evidence | Status |
|---|---|---|---|---|
| DEC-001 | Centralize the official clinical baseline in Step 11 | Avoid divergent downstream baseline definitions; use the canonical selection and distinguish other estimand-specific indices | [Story map](../block_A/story_map.md), [README](../../README.md) | Documented contract |
| DEC-002 | Use the stable canonical Effective dataset; source corrections upstream | Keep lineage and a shared input; regenerate dependent products when it changes | [Harmonization guide](../semantic_harmonization/README.md) | Documented contract |
| DEC-003 | Preserve historical Step 13/14 estimands separately from v2 observed patterns | Different eligibility/index definitions cannot be treated as interchangeable; do not silently extend the historical associations | [README](../../README.md), [story map](../block_A/story_map.md) | Documented contract |
| DEC-004 | Preserve frozen Graph02 reference and distinguish stability from approval | Avoid selecting topology by outcomes; evaluate robustness on documented common universes and retain negative/inconclusive evidence | [Baseline Graph guide](../studies/graph/README.md) | Documented contract |
| DEC-005 | Longitudinal graph topology and actual temporal transitions are separate; gate 03/04 | Shared visit membership is not temporal flow; patient-level refits and approved run-specific evidence are prerequisites for inference | [Review contract](../studies/graph/02_current_pipeline_contract.md), [implementation notes](../studies/longitudinal_graph/IMPLEMENTATION_NOTES.md) | Documented contract |
| DEC-006 | Keep complete-case Mapper exploratory and outcome-blind | Evaluate no-imputation stability with separate selection controls; technical GO does not establish clinical phenotypes | [BG-CC-001](EXPERIMENTS.md#bg-cc-001--latest-code-indexed-baseline-graph-experiment), [source](../../src/studies/graph/02_graph_complete_case.py) | Implemented design; results pending review here |

## New decision template
- ID, date, author/reviewer and scope:
- Problem and estimand:
- Alternatives considered:
- Evidence (experiment/run IDs, source revisions, literature where relevant):
- Decision and rationale:
- Limitations, risks and downstream implications:
- Status: proposed / investigator-approved / superseded / rejected / documented contract
- Supersedes / superseded by:

Do not overwrite an earlier decision to hide its history; clarify supersession and preserve references. Record explicit researcher approval where required. A successful software test or an AI recommendation is not approval.
