#!/usr/bin/env bash
#SBATCH --job-name=graph02_supp
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/graph02_supp_%j.out
#SBATCH --error=logs/graph02_supp_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
umask 077
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONPATH="$HOME/.graph02_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
profile="${1:-screen}"
if (( $# )); then shift; fi
exec "${GRAPH02_PYTHON:-/usr/local/Anaconda/envs/py3.10/bin/python}" -u \
  src/studies/graph/02_graph_supplementary_screen.py --profile "$profile" "$@"
