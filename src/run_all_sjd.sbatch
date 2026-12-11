#!/usr/bin/env bash
#SBATCH --job-name=sjd_master
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=outputs/run_all_sjd.scheduler.log
#SBATCH --error=outputs/run_all_sjd.scheduler.log
#SBATCH --open-mode=append

# Submit from obj1_sjd: sbatch src/run_all_sjd.sbatch
# Scope: EDA -> Block A (through Step 10) -> Semantic Harmonization -> Block A (11-17).
# No independent study pipelines are launched. Each producer owns its scientific defaults.
set -Eeuo pipefail
umask 077
PLAN=(preflight eda 00_legacy_input 00_spine 01_essdai_esspri 01_pop_distribution 01_extended_clinical 01_serological_profile 06_overlap 07_comorbidities 08_medications 09_pros 10_pop_transitions 10_integrated semantic 11_baseline 12_followup 13_progression 14_risk 15_secondary_trajectories 16_secondary_comparison 17_temporal_heterogeneity 17_temporal_validation)
MODE=full
RESUME_FROM=''
declare -A SKIPPED=()
usage() {
    printf 'Usage: sbatch src/run_all_sjd.sbatch [--check | --resume-from STAGE]\n'
    printf 'Resume reuses existing upstream outputs; preflight always runs.\n'
    printf 'Stages (in order):\n'
    printf '  %s\n' "${PLAN[@]:1}"
}
case "$#:${1:-}" in
    0:) ;;
    1:--check) MODE=check; PLAN=(preflight) ;;
    1:--help) usage; exit 0 ;;
    2:--resume-from)
        MODE=resume; RESUME_FROM="$2"
        found=0
        for stage in "${PLAN[@]:1}"; do
            if [[ "$stage" == "$RESUME_FROM" ]]; then found=1; break; fi
            SKIPPED["$stage"]=1
        done
        if (( ! found )); then
            printf 'Unknown resume stage: %s\n' "$RESUME_FROM" >&2
            usage >&2; exit 2
        fi
        ;;
    *) usage >&2; exit 2 ;;
esac
OBJ1_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$OBJ1_ROOT"
[[ -f common.py && -f src/semantic_harmonization/run_harmonization.sbatch ]] || { echo 'Submit from obj1_sjd.' >&2; exit 2; }
OBJ1_ROOT="$PWD"
export OBJ1_ROOT
export EDA_SJD_ROOT="${EDA_SJD_ROOT:-/data/salazarda/data/eda_sjd}"
OBJ1_PYTHON="${OBJ1_PYTHON:-/usr/local/Anaconda/envs/py3.10/bin/python}"
if [[ -x /usr/local/Anaconda/envs/py3.12/bin/python ]]; then
    EDA_PYTHON="${EDA_PYTHON:-/usr/local/Anaconda/envs/py3.12/bin/python}"
else
    EDA_PYTHON="${EDA_PYTHON:-python3.12}"
fi

# Do not inherit a personal Python overlay or the 3.10 C++ runtime into EDA
# or the container launcher, even when submitted from an interactive shell.
unset PYTHONHOME PYTHONPATH PYTHONNOUSERSITE
IFS=: read -r -a inherited_libs <<< "${LD_LIBRARY_PATH:-}"
clean_libs=()
for lib in "${inherited_libs[@]}"; do
    [[ -n "$lib" && "${lib%/}" != /usr/local/Anaconda/envs/py3.10/lib ]] || continue
    clean_libs+=("$lib")
done
if (( ${#clean_libs[@]} )); then
    LD_LIBRARY_PATH="$(IFS=:; printf '%s' "${clean_libs[*]}")"
    export LD_LIBRARY_PATH
else
    unset LD_LIBRARY_PATH
fi
unset inherited_libs clean_libs lib

# Use the existing, validated 3.10 overlay for all OBJ1 consumers.
# Limit these settings to the child command and its descendants.
python310_runtime() {
    local interpreter="$1" resolved bin_dir lib_dir
    shift
    resolved="$(command -v "$interpreter")" || return 127
    bin_dir="$(dirname "$resolved")"
    lib_dir="$(dirname "$bin_dir")/lib"
    env -u PYTHONHOME \
        PYTHONNOUSERSITE=1 \
        PYTHONPATH="${GRAPH02_PYTHONPATH:-$HOME/.graph02_deps}" \
        LD_LIBRARY_PATH="$lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        PATH="$bin_dir:$PATH" \
        "$@"
}
export -f python310_runtime
# An override may point to an already provisioned environment; never install packages here.
export MPLBACKEND=Agg PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
LOG="$OBJ1_ROOT/outputs/logs/run_all_sjd"
REPORT="$OBJ1_ROOT/outputs/reports/run_all_sjd"
mkdir -p "$LOG" "$REPORT"
# Lock the master before replacing its logs/reports. Does not lock standalone jobs.
exec 9>"$LOG/.lock"
flock -n 9 || { echo 'Another master is running.' >&2; exit 3; }
REPORT_NAME=execution_report.md
if [[ "$MODE" == check ]]; then
    LOG="$LOG/check"
    REPORT_NAME=preflight_report.md
    mkdir -p "$LOG"
fi
START=$(date +%s)
START_ISO=$(date -Is)
MARKER="$LOG/.started"
touch "$MARKER"
TSV="$LOG/stages.tsv"
MASTER="$LOG/execution.log"
: > "$MASTER"
exec > >(tee -a "$MASTER") 2>&1
printf 'stage\tstatus\texit_code\twall_seconds\tuser_cpu_seconds\tsystem_cpu_seconds\tmax_rss_kib\tlog\n' > "$TSV"
ACTIVE=''
WARN=0
FAIL=0
CURRENT_START=0

record() {
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$@" >> "$TSV"
}
run_stage() {
    local name="$1" root="$2"; shift 2
    if [[ "${SKIPPED[$name]:-0}" == 1 ]]; then
        record "$name" SKIPPED NA NA NA NA NA "Existing outputs reused; not rerun or verified"
        printf '[%s] %s SKIPPED (resume from %s)\n' "$(date -Is)" "$name" "$RESUME_FROM"
        return 0
    fi
    local rc=0 status=SUCCESS user=NA sys=NA rss=NA
    local logfile="$LOG/$name.log" stats="$LOG/.time"
    ACTIVE="$name"; CURRENT_START=$(date +%s)
    : > "$logfile"; : > "$stats"
    printf '\n[%s] START %s\n' "$(date -Is)" "$name"
    (cd "$root" && /usr/bin/time -f '%U\t%S\t%M' -o "$stats" -- "$@") > "$logfile" 2>&1 || rc=$?
    if [[ "$rc" == 0 ]]; then
        # Only explicit producer status markers, never a guessed scientific verdict.
        if grep -Eiq 'Status: WARNING' "$logfile" ||
           { [[ "$name" == eda && -f "$root/outputs/logs/00_super_main/execution.log" ]] &&
             grep -Eq 'Status: WARNING|completed with warnings' "$root/outputs/logs/00_super_main/execution.log"; }; then
            status=WARNING; WARN=1
        fi
    else status=FAILED; fi
    if [[ -s "$stats" ]]; then
        IFS=$'\t' read -r user sys rss < <(tail -n 1 "$stats") || true
        [[ "$user" =~ ^[0-9.]+$ && "$sys" =~ ^[0-9.]+$ && "$rss" =~ ^[0-9]+$ ]] || { user=NA; sys=NA; rss=NA; }
    fi
    record "$name" "$status" "$rc" "$(( $(date +%s)-CURRENT_START ))" "$user" "$sys" "$rss" "$logfile"
    ACTIVE=''
    printf '[%s] %s %s (exit %s)\n' "$(date -Is)" "$name" "$status" "$rc"
    return "$rc"
}
# The existing producer's log is authoritative for its 14 substeps.
finish() {
    local rc=$? final=SUCCESS end stamp stage
    trap - EXIT TERM INT
    set +e
    end=$(date +%s); stamp=$(date -Is)
    if [[ -n "$ACTIVE" ]]; then
        record "$ACTIVE" FAILED "$rc" "$((end-CURRENT_START))" NA NA NA "$LOG/$ACTIVE.log"
    fi
    for stage in "${PLAN[@]}"; do
        if ! awk -F '\t' -v s="$stage" '$1==s{found=1} END{exit !found}' "$TSV"; then
            record "$stage" NOT_RUN NA NA NA NA NA 'Stopped upstream'
        fi
    done
    if ((rc != 0)); then final=FAILED; elif ((WARN)); then final=WARNING; fi
    # Count only files with modification times newer than this attempt's start.
    # Counts describe touched files, not scientific validity or complete output inventories.
    {
        printf '# SjD master execution report\n\n'
        printf '**Status: %s** | Mode: %s | Job: %s\n\n' "$final" "$MODE" "${SLURM_JOB_ID:-N/A}"
        if [[ "$MODE" == resume ]]; then
            printf 'Resume from: `%s`  \nEarlier producer outputs are reused by explicit request. Skipped stages are not validated or counted as successful in this attempt.\n\n' "$RESUME_FROM"
        fi
        printf 'Start: %s  \nEnd: %s  \nWall time: %s seconds  \n' "$START_ISO" "$stamp" "$((end-START))"
        printf 'Requested CPUs: %s  \nRequested memory (MB/node): %s  \nAllocated GPU IDs (SLURM_JOB_GPUS): %s  \nMeasured GPU utilization/memory: N/A\n\n' "${SLURM_CPUS_PER_TASK:-N/A}" "${SLURM_MEM_PER_NODE:-N/A}" "${SLURM_JOB_GPUS:-N/A}"
        printf '## Stage execution\n\n| Stage | Status | Exit | Wall s | User CPU s | System CPU s | Max RSS KiB | Log / reason |\n|---|---|---:|---:|---:|---:|---:|---|\n'
        awk -F '\t' 'NR>1 {printf "| %s | %s | %s | %s | %s | %s | %s | `%s` |\n",$1,$2,$3,$4,$5,$6,$7,$8}' "$TSV"
        printf '\nCPU and RSS are GNU time measurements for each invoked command and its waited-for descendants; not whole-job peak memory. A zero exit means technical completion, not clinical validation.\n'
        printf '\n## Stage counts\n\n'
        awk -F '\t' 'NR>1 {n[$2]++} END {for (s in n) printf "- %s: %d\n",s,n[s]}' "$TSV"
        printf '\n## Preflight checks\n\n'
        if [[ -f "$LOG/preflight.log" ]]; then
            grep -E '^(PASS|FAILED|Status: WARNING):?' "$LOG/preflight.log" | sed 's/^/- /' || true
            printf '\nFull diagnostic: %s/preflight.log\n' "$LOG"
        fi
        if [[ "$MODE" == check ]]; then
            printf '\nNo analytical producers executed. This is an environment and input-readiness check, not scientific validation.\n'
        else
        printf '\n## Output activity (modified files during this attempt)\n\n| Repository | Tables | Figures | QC | Reports |\n|---|---:|---:|---:|---:|\n'
        for root in "$EDA_SJD_ROOT" "$OBJ1_ROOT"; do
            printf '| %s ' "$(basename "$root")"
            for category in tables figures qc reports; do
                if [[ -d "$root/outputs/$category" ]]; then
                    printf '| %s ' "$(find "$root/outputs/$category" -type f -newer "$MARKER" ! -path "$REPORT/*" -printf '.' 2>/dev/null | wc -c)"
                else printf '| 0 '; fi
            done
            printf '|\n'
        done
        printf '\n## Cohort dimensions (current published Effective only)\n\n'
        if awk -F '\t' '$1=="semantic" && ($2=="SUCCESS" || $2=="WARNING"){ok=1} END{exit !ok}' "$TSV"; then
            python310_runtime "$OBJ1_PYTHON" "$OBJ1_PYTHON" - "$OBJ1_ROOT" <<'PY' || printf 'N/A — unable to read current cohort metadata.\n'
import sys
from pathlib import Path
import pyarrow.parquet as pq
root=Path(sys.argv[1])
p=root/'data/analytic/semantic_harmonization/10_integrated_longitudinal_clinical_episode_effective.parquet'
f=pq.ParquetFile(p)
t=f.read(columns=['patient_id','clinical_episode_id']).to_pandas()
print(f'- Patients: {t.patient_id.nunique():,}')
print(f'- Patient–episode rows: {len(t):,}')
print(f'- Columns (including identifiers and metadata): {f.metadata.num_columns:,}')
print(f'- Effective: `{p}`')
PY
        else printf 'N/A — Effective not republished successfully in this attempt.\n'; fi
        printf '\n## Existing reports and provenance\n\n'
        printf -- '- EDA producer details: `%s/outputs/logs/00_super_main/execution.log`\n' "$EDA_SJD_ROOT"
        printf -- '- Semantic child log (existing launcher): `%s/work/semantic_harmonization/job-%s.log`\n' "$OBJ1_ROOT" "${SLURM_JOB_ID:-N/A}"
        printf -- '- Semantic HTML: `%s/outputs/reports/semantic_harmonization/run_pipeline/semantic_harmonization_final.html`\n' "$OBJ1_ROOT"
        printf -- '- Logs / stage table: `%s`\n' "$LOG"
        printf '\nExisting files may be from previous attempts. Do not treat a FAILED report as a complete refreshed publication. Earlier producer outputs may already have been updated before a failure. Raw logs may contain restricted information; keep all outputs local.\n'
        fi
    } > "$REPORT/.$REPORT_NAME.tmp"
    mv -f "$REPORT/.$REPORT_NAME.tmp" "$REPORT/$REPORT_NAME"
    printf '\nFinal status: %s\nReport: %s/%s\n' "$final" "$REPORT" "$REPORT_NAME"
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
printf 'SjD master | mode: %s | started: %s\n' "$MODE" "$START_ISO"
if [[ "$MODE" == resume ]]; then
    printf 'Resume from %s | earlier outputs reused without regeneration; verify upstream consistency.\n' "$RESUME_FROM"
fi
# Read-only checks except for the master's own private logs/report.
# Reuse declared requirements and actual runtime environments; never install packages.
preflight() {
    set -uo pipefail
    export PYTHONDONTWRITEBYTECODE=1
    local eda="$1" obj="$2" ep="$3" op="$4"
    local base=/data/salazarda bad=0
    probe() {
        local label="$1"; shift
        if "$@"; then printf 'PASS: %s\n' "$label"
        else printf 'FAILED: %s\n' "$label"; bad=1; fi
    }
    probe 'SLURM allocation' test -n "${SLURM_JOB_ID:-}"
    probe 'EDA canonical path (legacy importer contract)' test "$(realpath "$eda")" = "$(realpath /data/salazarda/data/eda_sjd)"
    probe 'GNU time' test -x /usr/bin/time
    probe 'EDA interpreter' command -v "$ep"
    probe 'OBJ1 interpreter' command -v "$op"
    # EDA's own ordered list is authoritative. Do not invoke the producers.
    probe 'EDA producer files and declared dependencies' bash -c 'cd "$1" && PYTHONNOUSERSITE=1 "$2" -B -' _ "$eda" "$ep" <<'PY'
import importlib, importlib.metadata as md, pathlib, runpy, sys
from packaging.requirements import Requirement
assert sys.version_info[:2] == (3, 12), sys.version
root = pathlib.Path.cwd()
commands = runpy.run_path(str(root/'src/00_super_main.py'))['_build_pipeline_commands']()
for command in commands:
    assert (root/command[1]).is_file(), command[1]
for name in ('numpy','pandas','pyarrow','openpyxl','matplotlib','scipy','seaborn','tqdm'):
    importlib.import_module(name)
for line in (root/'requirements.txt').read_text().splitlines():
    line = line.strip()
    if not line or line.startswith('#'):
        continue
    req = Requirement(line)
    if req.name.lower() in ('pytest','pluggy','iniconfig','pygments'):
        continue
    try:
        version = md.version(req.name)
    except md.PackageNotFoundError:
        print('Status: WARNING: EDA distribution missing:', req.name)
        continue
    print(req.name, version)
    if not req.specifier.contains(version, prereleases=True):
        print('Status: WARNING: EDA pin differs:', req, 'installed:', version)
print('EDA Python:', sys.version)
PY
    probe 'Original EDA inputs and writable roots' python310_runtime "$op" "$op" -B - "$eda" "$obj" <<'PY'
from pathlib import Path
import os, sys, shutil
eda, obj = map(Path, sys.argv[1:])
raw = eda/'data_raw'
required = [
    (raw/'CTDB Data Download 11D.xlsx', raw/'CTDB_Data_Download_11D.xlsx'),
    (raw/'CTDB Data Download 15D.xlsx', raw/'CTDB Data Download 15D.xslx', raw/'CTDB_Data_Download_15D.xlsx'),
    (raw/'unique_OrderSets.csv',),
    (eda/'btris_lab_rule_families.xlsx',),
]
missing = []
for choices in required:
    if not any(p.is_file() and os.access(p, os.R_OK) for p in choices):
        missing.append(' / '.join(str(p) for p in choices))
for protocol in ('11D','15D'):
    folder = raw/'BTRIS'/protocol
    if not folder.is_dir() or not any(p.is_file() and os.access(p,os.R_OK) for p in folder.rglob('*.csv')):
        missing.append(str(folder)+' (readable CSV input)')
for root in (eda,obj):
    for relative in ('outputs','data_raw','data_intermediate','data_analytic') if root == eda else ('outputs','data','data/raw','data/intermediate','data/analytic','work'):
        target = root/relative
        while not target.exists():
            target = target.parent
        if not target.is_dir() or not os.access(target,os.W_OK|os.X_OK):
            missing.append(str(target)+' (write permission)')
    free = shutil.disk_usage(root).free
    print(f'{root}: free {free/2**30:.2f} GiB')
    if free == 0:
        missing.append(str(root)+' (no free space)')
if missing:
    raise SystemExit('Missing/unreadable/unwritable: '+ '; '.join(missing))
PY
    probe 'OBJ1 Block A imports, producer files and configs' python310_runtime "$op" "$op" -B - "$obj" <<'PY'
import importlib, importlib.metadata, pathlib, re, sys
root = pathlib.Path(sys.argv[1])
print('OBJ1 Python:', sys.version)
assert sys.version_info >= (3,10), sys.version
for name in ('numpy','pandas','pyarrow','openpyxl','scipy','statsmodels','sklearn','matplotlib','seaborn','plotly','yaml','pydantic','pydantic_core','numexpr','bottleneck','lifelines'):
    mod = importlib.import_module(name)
    print(name, getattr(mod,'__version__','N/A'), getattr(mod,'__file__','N/A'))
# Step 14 imports these lazily and records the installed distribution version.
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.exceptions import ConvergenceError, ConvergenceWarning
print('lifelines distribution:', importlib.metadata.version('lifelines'))
# Check the explicit master plan, not an automatic recursive execution.
text = (root/'src/run_all_sjd.sbatch').read_text().split('# Keep the upstream repo')[1]
paths = set(re.findall(r'src/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.(?:py|sh|sbatch)',text))
paths.update(('src/semantic_harmonization/run_pipeline.py',
              'src/semantic_harmonization/repository_root.sh'))
for name in sorted(paths):
    assert (root/name).is_file(), name
from src._internal.semantic_harmonization.settings import load_config
cfg = load_config()
codebook = pathlib.Path(cfg['paths']['codebook'])
assert codebook.is_file(), codebook
PY
    probe 'Apptainer image' test -r "$base/containers/vllm-0.11.2.sif"
    probe 'Container Python' test -x "$base/sjd_container_env/bin/python"
    if module load apptainer && command -v apptainer; then
        local binds=(--bind "$base:$base")
        if [[ "$obj" != "$base/"* ]]; then binds+=(--bind "$obj:$obj"); fi
        export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1
        export APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1
        export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
        export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
        export APPTAINERENV_SJD_CANONICAL_REPO="$obj"
        probe 'Apptainer Python, vLLM extensions and CUDA (no model loading)' apptainer exec --nv --cleanenv "${binds[@]}" --pwd "$obj" "$base/containers/vllm-0.11.2.sif" "$base/sjd_container_env/bin/python" -B - <<'PY'
import torch, vllm, vllm._C, vllm._moe_C, transformers, openai_harmony
from src._internal.semantic_harmonization.settings import load_config, inference_mode
assert torch.cuda.is_available(), 'CUDA unavailable inside the container'
print('GPU:', torch.cuda.get_device_name(0), 'torch:', torch.__version__, 'vLLM:', vllm.__version__)
cfg = load_config()
if inference_mode(cfg) == 'auto':
    from pathlib import Path
    for name in ('gpt_oss','knowledge_dir'):
        value = cfg['paths'].get(name)
        if not value or not Path(value).exists():
            print('Status: WARNING: Configured local inference resource unavailable:', name)
PY
    else
        printf 'FAILED: Apptainer module or executable unavailable\n'; bad=1
    fi
    git -C "$eda" rev-parse HEAD || true
    git -C "$obj" rev-parse HEAD || true
    return "$bad"
}
export -f preflight
run_stage preflight "$OBJ1_ROOT" bash -c 'preflight "$@"' _ "$EDA_SJD_ROOT" "$OBJ1_ROOT" "$EDA_PYTHON" "$OBJ1_PYTHON"
if [[ "$MODE" == check ]]; then exit 0; fi
# Keep the upstream repo's own dependency order and fail-fast behavior.
run_stage eda "$EDA_SJD_ROOT" env PYTHONNOUSERSITE=1 "$EDA_PYTHON" -u src/00_super_main.py
py() { local stage="$1"; shift; run_stage "$stage" "$OBJ1_ROOT" bash -c 'python310_runtime "$@"' _ "$OBJ1_PYTHON" "$OBJ1_PYTHON" -u "$@"; }
py 00_legacy_input src/00_input_data.py
py 00_spine src/00_build_visit_spine.py
py 01_essdai_esspri src/block_A/01_essdai_esspri.py
py 01_pop_distribution src/block_A/01_pop_distribution.py
py 01_extended_clinical src/block_A/01_extended_clinical_phenotype.py
py 01_serological_profile src/block_A/01_serological_profile.py --make-longitudinal-plots
py 06_overlap src/block_A/06_overlap_glandular.py
py 07_comorbidities src/block_A/07_comorbidities.py
py 08_medications src/block_A/08_build_medications.py
py 09_pros src/block_A/09_pros_longitudinal.py
py 10_pop_transitions src/block_A/10_pop_transitions.py
py 10_integrated src/block_A/10_build_integrated_longitudinal_dataset.py
# Reuse the existing GPU launcher synchronously INSIDE this allocation, not sbatch again.
run_stage semantic "$OBJ1_ROOT" bash src/semantic_harmonization/run_harmonization.sbatch

# Complete Block A using the refreshed canonical inputs. Preserve producer defaults
# and explicit backup contracts. No independent study pipelines follow.
py 11_baseline src/block_A/11_integrated_baseline_characterization.py
py 12_followup src/block_A/12_followup_characterization.py
py 13_progression src/block_A/13_disease_activity_progression.py
py 14_risk src/block_A/14_risk_factors_progression.py
# The existing producers explicitly require backups on replacement; keep their contract.
py 15_secondary_trajectories src/block_A/15_secondary_trajectories_by_essdai_pattern.py --overwrite --backup-root "$OBJ1_ROOT/outputs/backups/15_secondary_trajectories_by_essdai_pattern" || FAIL=1
py 16_secondary_comparison src/block_A/16_compare_secondary_trajectories.py --overwrite --backup-root "$OBJ1_ROOT/outputs/backups/16_compare_secondary_trajectories" || FAIL=1
if py 17_temporal_heterogeneity src/block_A/17_nonlinear_temporal_heterogeneity.py --overwrite --backup-root "$OBJ1_ROOT/outputs/backups/17_nonlinear_temporal_heterogeneity"; then
    py 17_temporal_validation src/block_A/17_validate_temporal_heterogeneity.py || FAIL=1
else FAIL=1; fi

exit "$FAIL"
