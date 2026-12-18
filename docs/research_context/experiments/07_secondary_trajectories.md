# Secondary trajectories by observed activity patterns

Reconstruction: 2026-12-18. Step 15 and 16.

Status codes: see [master register](../EXPERIMENTS.md). A design row is not a claim of an executed run. Metrics and clinical results require the original authorized run evidence.

| ID | Question / experiment | Design and comparisons | Status / evidence |
|---|---|---|---|
| TR-001 | Fixed-group secondary trajectories | Step 15 conditions on Step 13 observed ESSDAI patterns; multiple domains and secondary outcomes, no reclustering | D/I; ade571ebd |
| TR-002 | Reference-clock sensitivity | Align secondary outcomes with official baseline or ESSDAI-index clocks as defined; maintain observation windows and support | D/I; story map |
| TR-003 | Group trajectory comparison | Step 16 global group × time model and pair contrasts; FDR family, support and model fit | D/I; a9d4c90cb |
| TR-004 | Visualization and support checks | Observed windows and model-based trajectories, safe aggregate plotting, individual trajectories restricted | I; c44275cb3 |

## Interpretation and evidence closure
- Groups are defined using observed follow-up, not baseline prognostic classes. A secondary outcome shared with grouping may be circular. Conditional trajectories are descriptive, not causal; check covariate/time support and multiplicity.

## Sources
- [Block A story map](../../block_A/story_map.md)
- [Step 15 implementation](https://github.com/dasalazarb/obj1_sjd/commit/ade571ebd)
- [Step 16 comparisons](https://github.com/dasalazarb/obj1_sjd/commit/a9d4c90cb)
