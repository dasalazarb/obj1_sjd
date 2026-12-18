# Current research handoff

Initialized 2026-12-18. Priorities below are a proposed handoff based on the latest inspected repository code and documentation. Confirm against the investigator's current task and authorized outputs.

## Active candidate task: BG-CC-001
Review the latest baseline Graph complete-case Mapper experiment ([register](EXPERIMENTS.md)). The implementation exists at code revision 4aaf27e98fc280ee19dadb2971777d84a5899488; real-cohort results have not been inspected for this initialization.

1. Identify the exact code, Full release manifest, run/config version and eligible patient denominators.
2. In the authorized environment consolidate panel A/B summaries, coverage and included/excluded selection diagnostics, node stability by resampling method, grid sensitivity, matched null diagnostics and QC failures. Do not export patient membership.
3. Verify eligibility, zero-imputation claim, comparator alignment, evaluable replicates and the code-defined compatible/strict decisions against the summaries and source. Assess selection bias and clinical interpretability.
4. Decide with the investigator whether evidence supports further exploration, a targeted diagnostic, an alternative representation or stopping. If necessary, register a bounded follow-up experiment with explicit criteria before execution.
5. Update EXPERIMENTS.md and DECISIONS.md if supported by evidence; save only disclosure-approved aggregate metrics in RESULTS_SUMMARY.csv.

## Separate workstreams / gates
- Block A: verify current clinical effect estimates and denominators against the [story map](../block_A/story_map.md); confirm interpretation and stability review status.
- Longitudinal Graph: use its own visit-level reference and QC. Clinical/temporal provenance, independent validation and scientific readiness require separate review. Do not infer readiness from baseline Graph complete-case findings; respect the documented gate.
- New embeddings, graph methods, Mapper alternatives and cross-cohort validation: potential later directions. Do not commit to extensive searches solely because they are listed here.

## Blockers and handoff
Current clinical input/output files were not accessed during setup. No current experimental verdict or clinical approval is asserted. The next researcher or agent should replace this section with the active task, remaining blocker, evidence pointer and exact next action after substantive progress. Keep this file short.
