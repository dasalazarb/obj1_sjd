#!/usr/bin/env bash
# CPU-only launcher for regenerating the published share CSV or HTML report.
set -euo pipefail
umask 077

if [[ $# -ne 1 || ( "$1" != "--share-only" && "$1" != "--report-only" ) ]]; then
    echo "Usage: bash src/semantic_harmonization/run_cpu.sh --share-only|--report-only" >&2
    exit 2
fi
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$here/repository_root.sh"
repo="$(sjd_obj1_root "$here/../..")"

BASE=/data/salazarda
IMAGE="$BASE/containers/vllm-0.11.2.sif"
PYTHON="$BASE/sjd_container_env/bin/python"
base_physical="$(cd -- "$BASE" && pwd -P)"
if [[ "$repo" == "$base_physical/"* ]]; then
    repo="$BASE/${repo#"$base_physical/"}"
fi

module load apptainer
export APPTAINER_CACHEDIR="$BASE/cache/apptainer"
export APPTAINER_TMPDIR="$BASE/tmp/apptainer"
export APPTAINERENV_PYTHONNOUSERSITE=1
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TRANSFORMERS_OFFLINE=1
export APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1
export APPTAINERENV_DO_NOT_TRACK=1
export APPTAINERENV_WANDB_MODE=disabled
export APPTAINERENV_SJD_CANONICAL_REPO="$repo"
export APPTAINERENV_XDG_CACHE_HOME="$BASE/cache"
export APPTAINERENV_TMPDIR="$BASE/tmp"
export APPTAINERENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export APPTAINERENV_MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
mkdir -p "$BASE/cache/container-home" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
test -f "$IMAGE"
test -x "$PYTHON"
bind_args=(--bind "$BASE:$BASE")
if [[ "$repo" != "$BASE/"* ]]; then
    bind_args+=(--bind "$repo:$repo")
fi
exec apptainer exec --cleanenv \
    --home "$BASE/cache/container-home:/home/salazarda" \
    "${bind_args[@]}" --pwd "$repo" \
    "$IMAGE" "$PYTHON" -u -m src.semantic_harmonization.run_pipeline "$1"
