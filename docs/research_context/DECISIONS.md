# Methodological decision log

Reconstructed 2026-12-18 from the experiment register and repository contracts. Reconstruction date is not the original decision date; original dates are retained only where documented. Rationale below summarizes documented design implications, not newly inferred scientific findings. Entries summarize already documented repository contracts; they do not create new investigator approvals. The cited sources are authoritative.

| ID | Documented decision / scope | Rationale and implications | Evidence | Status |
|---|---|---|---|---|
| DEC-001 | Centralize the official clinical baseline in Step 11 | Avoid divergent downstream baseline definitions; use the canonical selection and distinguish other estimand-specific indices | [Story map](../block_A/story_map.md), [README](../../README.md) | Documented contract |
| DEC-002 | Use the stable canonical Effective dataset; source corrections upstream | Keep lineage and a shared input; regenerate dependent products when it changes | [Harmonization guide](../semantic_harmonization/README.md) | Documented contract |
| DEC-003 | Preserve historical Step 13/14 estimands separately from v2 observed patterns | Different eligibility/index definitions cannot be treated as interchangeable; do not silently extend the historical associations | [README](../../README.md), [story map](../block_A/story_map.md) | Documented contract |
| DEC-004 | Preserve frozen Graph02 reference and distinguish stability from approval | Avoid selecting topology by outcomes; evaluate robustness on documented common universes and retain negative/inconclusive evidence | [Baseline Graph guide](../studies/graph/README.md) | Documented contract |
| DEC-005 | Longitudinal graph topology and actual temporal transitions are separate; gate 03/04 | Shared visit membership is not temporal flow; patient-level refits and approved run-specific evidence are prerequisites for inference | [Review contract](../studies/graph/02_current_pipeline_contract.md), [implementation notes](../studies/longitudinal_graph/IMPLEMENTATION_NOTES.md) | Documented contract |
| DEC-006 | Keep complete-case Mapper exploratory and outcome-blind | Evaluate no-imputation stability with separate selection controls; technical GO does not establish clinical phenotypes | [BG-CC-001](experiments/11_baseline_graph.md), [source](../../src/studies/graph/02_graph_complete_case.py) | Implemented design; results pending review here |

| DEC-007 | Canonical episode spine instead of historical date grouping | Preserve patient × episode keys and actual measurement dates; historical grouping remains historical. | [Evidence](experiments/02_cohort_temporal.md); CT-001–002 | Contract |
| DEC-008 | Keep observation opportunity and unknown distinct from negative | Preserve missingness reasons, source lineage and semantic corrections. | [Evidence](experiments/01_data_characterization.md); DC-003–005 | Contract |
| DEC-009 | Separate official baseline, ESSDAI index and first classifiable POP | Maintain distinct eligibility, time origins and denominators; no pre-index risk time. | [Evidence](experiments/02_cohort_temporal.md); CT-003–006 | Contract |
| DEC-010 | Use operational POP definitions and actual adjacent intervals | Keep unclassified observations explicit; distinguish observed probabilities from multistate intensities and sojourn. | [Evidence](experiments/04_states_transitions.md); ST-001–005 | Contract |
| DEC-011 | Preserve ordinal glandular ESSDAI domain separately | Use glandular score rather than aggregate glandular phenotype; retain 12-domain contract. | [Evidence](experiments/05_progression.md); PG-002 | Contract |
| DEC-012 | MixedLM with patient-clustered GEE fallback; ordinal GEE then binary fallback | Retain fit diagnostics and non-estimable outcomes; BH over valid models. | [Evidence](experiments/05_progression.md); PG-001–002 | Contract |
| DEC-013 | One episode per descriptive window; repeated ESSPRI primary | Six-month span is sensitivity; distinguish observed event proportions and person-time rates. | [Evidence](experiments/05_progression.md); PG-003–004 | Contract |
| DEC-014 | Preserve ±3 and ±5 change thresholds and v2 pattern eligibility | v2 primary presentation; insufficient observations remain eligibility outcomes; legacy final-change endpoints retained. | [Evidence](experiments/05_progression.md); PG-005–008 | Contract |
| DEC-015 | Separate historical Step 14 from inclusive ESSDAI-index extension | Change3 primary in extension, change5 and official-only sensitivities; temporal predictor guards, no treatment predictors. | [Evidence](experiments/06_associated_factors.md); AF-002–007 | Documented design |
| DEC-016 | Condition secondary trajectories on fixed observed ESSDAI groups | No reclustering; global group × time and pair contrasts with support and FDR. | [Evidence](experiments/07_secondary_trajectories.md); TR-001–004 | Documented design |
| DEC-017 | Compare nested linear/common nonlinear/group-specific nonlinear models | Four knots reference, three exploratory; both thresholds and local time support; deep review pending. | [Evidence](experiments/08_nonlinear_trajectories.md); NL-001–005 | Documented design |
| DEC-018 | Require coherent Pharma producer hashes and temporal exposure provenance | Recalculate support; distinguish documentation from confirmed exposure; gate competing-risk analysis on verified death. | [Evidence](experiments/09_pharma.md); PH-001–005, PH-010 | Contract |
| DEC-019 | Keep Pharma score ablation and biomarker estimands separate | Matched complete ordinal panel; leave-domain-out comparisons; index, longitudinal mean and within-person correlations with patient bootstrap. | [Evidence](experiments/09_pharma.md); PH-007–009 | Documented design |
| DEC-020 | Freeze R0=S3 baseline Graph reference and compare alternative geometries | Retain historical S0–S4, R1–R4 and geometry/grid comparisons without outcome-based promotion. | [Evidence](experiments/11_baseline_graph.md); BG-REP-001, BG-012–017 | Contract |
| DEC-021 | Separate observation-only, value-only and fused representations | Retain historical I/D/M and factorial comparisons; no inference of missingness mechanism from mask controls. | [Evidence](experiments/11_baseline_graph.md); BG-018–023, BG-029 | Documented design |
| DEC-022 | Adopt 300 NMF iterations for NMF only | Documented choice after 100/300/500 diagnostics; preserve historical results and incompatible-row alternatives; original metrics not rechecked. | [Evidence](experiments/11_baseline_graph.md); BG-026 | Documented implementation choice |
| DEC-023 | Adopt NOMINAL_BINARY for FAMD imputation | Retain NOMINAL_ONLY comparison, original schema and unresolved targets; no silent fallback. | [Evidence](experiments/11_baseline_graph.md); BG-027 | Documented implementation choice |
| DEC-024 | Use paired Full stability budgets and separate node/edge support | 200 subsamples and 100 bootstraps for eligible primary scenarios; preserve denominator and matching rules. | [Evidence](experiments/11_baseline_graph.md); BG-030 | Contract |
| DEC-025 | Archive Graph03 N3 inference; retain descriptive N1/N2 | Archived 2026-11-24 after blocked estimator readiness; not a negative clinical result. Graph04 disabled. | [Evidence](experiments/11_baseline_graph.md); BG-031–033 | Archived |
| DEC-026 | Preserve frozen longitudinal S3 and create-only candidate review | No replacement or automatic approval; patient-series resampling and temporal flow gate. | [Evidence](experiments/12_longitudinal_graph.md); LG-REV-001, LG-006–007 | Contract |
| DEC-027 | Evaluate additive serology with frozen S3 feature list | 12 OHE indicators, missing-indicator and no-serology controls; mapping and temporal approval pending. | [Evidence](experiments/12_longitudinal_graph.md); LG-SER-001, LG-008 | Documented design; gated |
| DEC-028 | Prioritize manuscript over further Mapper exploration | Investigator direction 2026-12-18; manuscript scope remains to be confirmed; no new Full run required. | [Evidence](CONTEXT.md); BA-NH-001 | Investigator direction |

## Deferred scientific review (Medium; not decisions)

| Review | Related decisions | Question requiring evidence or investigator judgment |
|---|---|---|
| REV-01 | DEC-001–003, 007–009 | Reconcile historical cohort changes, exact release denominators and competing time origins for manuscript. |
| REV-02 | DEC-010, 014–015 | Assess transition support, progression definitions and which estimands belong in the article. |
| REV-03 | DEC-012, 016–017 | Review fit validity, effect estimates, multiplicity, nonlinear support and deep stability. |
| REV-04 | DEC-018–019 | Review treatment exposure validity, confounding and score coupling; no causal claim established. |
| REV-05 | DEC-004, 020–024 | Recover original representation/imputation diagnostics and rationale for choices; compare selection and stability evidence. |
| REV-06 | DEC-006, 025 | Review complete-case outputs and conditions for reopening independent inference; archive is not a null result. |
| REV-07 | DEC-005, 026–027 | Review clinical serology mapping, temporal provenance and longitudinal candidate approval. |
| REV-08 | DEC-028 | Confirm manuscript scope and evidence-to-claim mapping with investigator. |

Economic work remains an evidence gap, not a documented methodological decision. See [economic register](experiments/10_economic.md).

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
