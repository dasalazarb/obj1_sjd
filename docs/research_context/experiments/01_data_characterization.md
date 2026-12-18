# Data characterization and harmonization

Reconstruction: 2026-12-18. Cross-cutting EDA, observation process and feature semantics.

Status codes: see [master register](../EXPERIMENTS.md). A design row is not a claim of an executed run. Metrics and clinical results require the original authorized run evidence.

| ID | Question / experiment | Design and comparisons | Status / evidence |
|---|---|---|---|
| DC-001 | Initial measurement inventory and patient/visit coverage | CTDB and BTRIS, variable families, distributions, observed denominators and missingness | D; upstream documentation |
| DC-002 | Serology and lab selection | Nearest-result historical matching, year comparisons, source-priority and cohort preservation | H/I; commits 36eab637, f83bcb1e, 72092123 |
| DC-003 | Missingness and observation process | Distinguish absent, unknown, not applicable, partial, documented opportunity and observed values; patient/episode/instrument strata | I; #120, afb9896e |
| DC-004 | Semantic recovery and harmonization | Source-level rules, derived features, units, lineage, HLA timing, conflicts and retained evidence; Effective publication | I; semantic guide; ccf49f43 |
| DC-005 | Measurement quality and leakage | Date/as-of availability, uncertain units/registry roles, duplicate source/derived columns, missingness reason audits | I; semantic and downstream contracts |
| DC-006 | Medication documentation linkage | CTDB visit text vs BTRIS orders; rituximab unmatched documentation, exception sensitivity, patient-summary recovery | I; e52a4a147, f5abb3b1d |
| DC-007 | Data release equivalence | Canonical Effective vs prior inputs, provenance hashes, semantic sidecars and source corrections; do not pool stale outputs | I; b7403f761; EDA upstream |

## Interpretation and evidence closure
- Do not infer collection mechanisms from blanks or assign negative values to unknown observations. Review the original EDA inventories, source mapping approvals, before/after QC and patient-flow aggregates separately.
- Some upstream experiments reside in eda_sjd; exact historical EDA run IDs and output comparison still require archival reconciliation.

## Sources
- [Block A story map](../../block_A/story_map.md)
- [Harmonization](../../semantic_harmonization/README.md)
- [Upstream EDA repository](https://github.com/dasalazarb/eda_sjd)
- [Observation-process implementation](https://github.com/dasalazarb/obj1_sjd/commit/b26266c18073c34491b55e19bdabd14a8bcb8ae3)
