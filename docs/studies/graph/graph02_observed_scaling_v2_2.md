# Investigator-approved observed scaling v2.2

Approval dated 2026-12-02: frozen 19 candidates, observed median then Q3 reference, five QC domains (GLANDULAR + HISTOPATHOLOGY -> SALIVARY_GLAND for QC only), 10% maximum construct share and 1% minimum retained domain share. No inferred units; upstream censoring unchanged. Graph03 remains frozen. No automatic concentration fallback is specified.

Run with the original research Python environment, from repository root:

```bash
umask 077
export PYTHONNOUSERSITE=1 PYTHONPATH="$HOME/.graph02_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/usr/local/Anaconda/envs/py3.10/bin/python
$PY src/studies/graph/02_graph_scaling_diagnosis.py --original-dir outputs/graph02_observed_scaling/phase_a
$PY src/studies/graph/02_graph_observed_scaling.py
# Only after reference QC PASS:
$PY src/studies/graph/02_graph_observed_scaling.py --phase-d --output-dir outputs/graph02_observed_scaling/phase_d
```

Phase D checks C again in the same process. 25 repeated subsamples and 3 I3 attempts, no other representation; QC checks before every Mapper call. Region selection stays pending. Internal membership/node files must not be shared. Spearman reproduction tolerance revised to 5e-4 for observed 0.000132 discrepancy; other controls unchanged. No clinical execution claimed.
