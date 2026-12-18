# Visit-level Mapper and temporal phenotyping

Reconstruction: 2026-12-18. LG-REV-001 and LG-SER-001; separate from baseline Graph02.

Status codes: see [master register](../EXPERIMENTS.md). A design row is not a claim of an executed run. Metrics and clinical results require the original authorized run evidence.

| ID | Question / experiment | Design and comparisons | Status / evidence |
|---|---|---|---|
| LG-001 | Initial longitudinal state construction | One row per canonical episode; historical selection, median imputation, robust scaling, family weights, dimensionality reduction and Mapper S2/S3 | I/H; historical reference |
| LG-REV-001 | Frozen S3 review | Verify archive/hash and reference membership semantics; create-only candidate runs, no replacement; comparable S4-visit-comparator | I/B; real archive not available in cited validation |
| LG-002 | hsCRP sensitivity | S4 log1p only for verified units/identity/nonnegative observations, winsor p1/p99 learned on train, S4-no-hscrp ablation | I |
| LG-003 | Patient-weighted representation | Equal total patient mass in weighted robust scaler/PCA, not weighted DBSCAN or epsilon | I |
| LG-004 | PRO sensitivity | No-PRO ablation, reviewed PRO summary allowlist; missing approvals NOT_APPLICABLE | I/B |
| LG-005 | Feature selection comparability | Approved shared feature panel; pairwise observed Spearman pre-imputation (≥20 visits, ≥10 patients); PCA 80% without historical 10 cap; one change at a time | I/B as applicable |
| LG-006 | Patient trajectory resampling | Draw entire patient series; refit imputation, transforms, selection, scaling/PCA, cover, DBSCAN, topology in draw; original patient IDs counted once; no forced hard ties | I; software tests |
| LG-007 | Graph integrity and temporal gates | Distinguish full graph vs supported macrostate coverage, ARI/NMI only common valid assignments, Hungarian Jaccard, overlap vs actual positive-duration adjacent episode flow | I/B; inference requires signed run-specific approval |
| LG-SER-001 | Additive serology OHE | S4-serology-OHE 12 binary indicators for SSA/SSB/ANA; S4-without-missing omits 3 indicators; S4-no-serology historical control; equal marker mass, no robust scaling of OHE, feature list frozen | I/B; mapping shipped unapproved |
| LG-008 | Serology sensitivity and validation | Bootstrap complete patient series, ≥200 per scenario production; all-missing feature fails replicate; temporal dates and source mapping gate, independent endpoints needed; serology itself circular | I/B; synthetic integration only in cited notes |
| LG-009 | Temporal flow and transition characterization | Script 03 flow only after approved candidate and valid adjacency; Script 04 descriptive transition characterization follows; branch_id/H1 not established | B/P; no temporal result asserted |
| LG-010 | Future embeddings and transportability | Candidate self-attention embeddings, alternative graph/longitudinal methods and leave-one-source-out validation; compare simple baselines and audit domain shift | P; not executed by this reconstruction |

## Interpretation and evidence closure
- A visit-level edge is shared visit membership, not a chronological transition. Patient is independent resampling unit. Never infer S3 clinical validation from synthetic or baseline Graph tests.
- Retrieve sealed reference, scenario registry, raw/observability evidence, mapped serology vocabulary and dates, coverage, comparison and bootstrap summaries. A signed approval linked to exact run/membership hashes is required before inference.

## Sources
- [Review contract](../../studies/graph/02_current_pipeline_contract.md)
- [Software validation](../../studies/graph/02_validation_test_report.md)
- [Serology implementation](../../studies/longitudinal_graph/IMPLEMENTATION_NOTES.md)
