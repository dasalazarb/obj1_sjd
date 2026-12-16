#!/usr/bin/env bash
#SBATCH --job-name=graph02_full
#SBATCH --partition=norm
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=96:00:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -e
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
test -f src/studies/graph/02_graph_representation_sensitivity.py
LOG=outputs/logs/studies/graph/02_graph_representation_sensitivity
mkdir -p "$LOG"
exec > "$LOG/full.log" 2>&1

source /data/salazarda/data/graph_env.sh
set -u -o pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "Job: ${SLURM_JOB_ID:-N/A}"
echo "Node: $(hostname)"
echo "Started: $(date)"
git log -1 --oneline

"$PY" -u src/studies/graph/02_graph_representation_sensitivity.py \
    --profile full \
    --resume \
    --workers "${SLURM_CPUS_PER_TASK:-32}"

echo "Finished: $(date)"
