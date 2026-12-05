# Focused structural Screen v2.4

This independent runner preserves all historical releases. The frozen corrected R0 panel is the only COMMON panel. R0 reproduction checks previous Phase C shares and local Phase D membership sets; R2 is explicitly exploratory and refuses incomplete mapping; R3 uses observed-range Gower with pairwise saturation, not PCA gates. R4 and I5 are not run. New shared 25 subsamples are a preregistered repeat, not a selection among R0 runs. The 20 fixed observed-column permutations share masks and sample positions across all eligible representations. The global null maximum must be strictly exceeded. I3 is conditional, 2/3 matching draws; a failed draw is a non-recovery. Full requires an intact Screen manifest and preselected regions. No automatic Graph03.

Use the same Biowulf environment and retain umask 077. Do not export internal_checkpoints; it includes patient positions and membership sets. Only approved aggregates may leave the authorized environment.

```bash
cd /data/salazarda/data/obj1_sjd
PY=/usr/local/Anaconda/envs/py3.10/bin/python
unset PYTHONHOME
umask 077
export PYTHONNOUSERSITE=1 PYTHONPATH="$HOME/.graph02_deps"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY -m pytest tests/test_graph02_observed_scaling.py tests/test_graph02_scaling_diagnosis.py tests/test_graph02_focused_structural_screen.py -q
$PY src/studies/graph/02_graph_focused_structural_screen.py --profile smoke
# Review smoke and preflight before screen:
$PY src/studies/graph/02_graph_focused_structural_screen.py --profile screen
# Only after screen full_required=true:
# $PY src/studies/graph/02_graph_focused_structural_screen.py --profile full --screen-dir <exact-screen-directory>
```

Implementation review pending. Smoke uses 2 refits and 1 null and never makes a structural decision. Screen is serial with per-fit verified JSON checkpoints; no Slurm partitioning yet. Real-only diagnostics are separate from selection. No claim of execution or confirmation.
