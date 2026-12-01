#!/usr/bin/env bash
#SBATCH --job-name=graph02
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=48:00:00

set -euo pipefail

if (( $# < 2 )); then
  echo "Usage: sbatch src/studies/graph/run_graph02_reconstruction.slurm PROFILE OUTPUT_DIR [Graph02 flags]" >&2
  exit 2
fi

profile=$1
destination=$2
shift 2
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${GRAPH02_PYTHON:-python}" src/studies/graph/02_graph_representation_sensitivity.py \
  --profile "$profile" --output-dir "$destination" --workers 1 --resume "$@"
