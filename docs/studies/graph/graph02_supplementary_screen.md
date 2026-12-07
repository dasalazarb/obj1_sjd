# Corrected supplementary Screen

The focused v2.4 result remains INCONCLUSIVE. This separately labelled exploratory analysis expands the value representation / imputation matrix; it does not change thresholds or authorize Full or Graph03. The historical runner is unchanged.

- R0–R4 × I0–I6 × COMMON/NATIVE (70 planned configurations, not 70 valid fits).
- COMMON = exact corrected 159 x 103 panel, not a fresh intersection. NATIVE = verified historical eligible native feature fingerprint minus demographic sources; missing lineage or snapshot support blocks the configuration.
- I0 one draw; I1/I2/I3/I4/I6 three draws. I5 is not estimable except Gower (not applicable). R4 is not applicable without nominal variables; nominal FAMD is not validated.
- R0/R2/R3 use v2.4 observed scaling. R1 applies approved observed transformations and construct weights once, then frozen catalog LAB subgroup and family sigma balancing. No completed-data RobustScaler. No new log candidate selection.
- Exact COMMON/NATIVE aliases require equality of values, patient order, evidence, typed metadata, encoding, registry, configuration, settings and reviews. Both definitions remain in panel_manifest.csv; panel_aliases.csv maps aliases to the execution panel. Result tables and counts contain canonical executions only. Different panels still execute separately.
- Share typed completions in process memory across representations only when training values, evidence, metadata, settings, method, seed and draw match. Subset and permutation content are in the key. Clear before and after each permutation. Preserve the seed schedule; no cross-run reuse of completions. Cache counters describe the current process, not historical checkpoint hits.
- I2 remains unchanged. i2_negative_predictions.csv records source-level counts for log-reviewed inputs keyed by unique completion_id; the experiment manifest links I2 attempts to that identifier. No clipping or replacement.
- 25 refits for I0/I1 in each distinct panel; other imputers draw-only. 20 fixed-mask negative controls with 25 subsamples each, I0 per eligible configuration; per-configuration maxima are descriptive and cannot replace the focused global null.
- Historical artificial masking benchmark, observation fusion and legacy release/consensus are not repeated by this runner. No old-scale results are relabelled corrected. All aggregate tables and internal checkpoints are restricted.
- QC gates unchanged: construct 10%, domain 1% for PCA-based geometry; Gower support gate. QC failures remain explicit. Successful completion means artifacts written, not scientific validation.
- Smoke: two draws/refits and one null; Screen: three draws, 25 refits, 20 nulls. `full` is an exact CLI alias for `screen`, not authorization of the focused Full or Graph03; both use the canonical `screen` profile, output directory and checkpoint identity within the same commit. Serial and checkpointed; no runtime guarantee.

```bash
cd /data/salazarda/data/obj1_sjd
PY=/usr/local/Anaconda/envs/py3.10/bin/python
unset PYTHONHOME
umask 077
export PYTHONNOUSERSITE=1 PYTHONPATH="$HOME/.graph02_deps"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY -m pytest tests/test_graph02_observed_scaling.py tests/test_graph02_scaling_diagnosis.py tests/test_graph02_focused_structural_screen.py tests/test_graph02_supplementary_screen.py -q
mkdir -p logs
sbatch src/studies/graph/run_graph02_supplementary.slurm smoke
# Inspect smoke manifests and statuses before the full supplementary Screen:
sbatch src/studies/graph/run_graph02_supplementary.slurm screen
# Equivalent alternative (submit only one of these):
# sbatch src/studies/graph/run_graph02_supplementary.slurm full
```

Output: outputs/graph02_supplementary_screen/<profile>/<identity>/.
Do not change the commit during execution; the same submission resumes exact checkpoints. Never export internal_checkpoints. No tests or clinical data job executed by this implementation change.

## Deduplication validation

The original smoke showed equal feature_set_id for all COMMON/NATIVE pairs. The updated runner also checks raw values and evidence. If all five pairs match, 70 logical configurations become 35 unique planned configurations, including non-applicable ones. Compare updated smoke results against prior COMMON results with unchanged seeds; timings and run identity will differ. New code creates a new checkpoint identity. The focused v2.4 result remains unchanged.
