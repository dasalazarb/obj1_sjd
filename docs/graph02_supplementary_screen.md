# Corrected supplementary Screen

The focused v2.4 result remains INCONCLUSIVE. This separately labelled exploratory analysis expands the value representation / imputation matrix; it does not change thresholds or authorize Full or Graph03. The historical runner is unchanged.

- R0–R4 × I0–I6 × COMMON/NATIVE (70 planned configurations, not 70 valid fits).
- COMMON = exact corrected 159 x 103 panel, not a fresh intersection. NATIVE = verified historical eligible native feature fingerprint minus demographic sources; missing lineage or snapshot support blocks the configuration.
- I0 one draw; I1/I2/I3/I4/I6 three draws. I5 is not estimable except Gower (not applicable). R4 is not applicable without nominal variables; nominal FAMD is not validated.
- R0/R2/R3 use v2.4 observed scaling. R1 applies approved observed transformations and construct weights once, then frozen catalog LAB subgroup and family sigma balancing. No completed-data RobustScaler. No new log candidate selection.
- 25 refits for I0/I1 in both panels; other imputers draw-only. 20 fixed-mask negative controls with 25 subsamples each, I0 per eligible configuration; per-configuration maxima are descriptive and cannot replace the focused global null.
- Historical artificial masking benchmark, observation fusion and legacy release/consensus are not repeated by this runner. No old-scale results are relabelled corrected. All aggregate tables and internal checkpoints are restricted.
- QC gates unchanged: construct 10%, domain 1% for PCA-based geometry; Gower support gate. QC failures remain explicit. Successful completion means artifacts written, not scientific validation.
- Smoke: two draws/refits and one null; Screen: three draws, 25 refits, 20 nulls. Serial and checkpointed; no runtime guarantee.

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
```

Output: outputs/graph02_supplementary_screen/<profile>/<identity>/.
Do not change the commit during execution; the same submission resumes exact checkpoints. Never export internal_checkpoints. No tests or NIH job executed by this implementation change.
