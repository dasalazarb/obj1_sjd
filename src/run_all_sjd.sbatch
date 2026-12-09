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
# No scientific parameters are changed here; each producer owns its defaults.
set -Eeuo pipefail
umask 077
MODE=full
case "$#:${1:-}" in
    0:) ;;
    1:--check) MODE=check ;;
    1:--help) printf "Usage: sbatch src/run_all_sjd.sbatch [--check]\n"; exit 0 ;;
    *) echo "Usage: sbatch src/run_all_sjd.sbatch [--check]" >&2; exit 2 ;;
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
GRAPH02_PYTHON="${GRAPH02_PYTHON:-$OBJ1_PYTHON}"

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

# Explicit plan: no recursive scanning of Python files, archived code or tests.
PLAN=(preflight eda 00_legacy_input 00_spine 01_essdai_esspri 01_pop_distribution 01_extended_clinical 01_serological_profile 06_overlap 07_comorbidities 08_medications 09_pros 10_pop_transitions 10_integrated semantic 11_baseline 12_followup 13_progression 14_risk 15_secondary_trajectories 16_secondary_comparison 17_temporal_heterogeneity 17_temporal_validation baseline_report pharma00 pharma01 pharma02 pharma03 pharma03b pharma04 pharma05 pharma_package graph_study longitudinal01 longitudinal02 longitudinal03 longitudinal04 medication_review economic)
if [[ "$MODE" == check ]]; then PLAN=(preflight); fi
record() {
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$@" >> "$TSV"
}
run_stage() {
    local name="$1" root="$2"; shift 2
    local rc=0 status=SUCCESS user=NA sys=NA rss=NA
    local logfile="$LOG/$name.log" stats="$LOG/.time"
    ACTIVE="$name"; CURRENT_START=$(date +%s)
    : > "$logfile"; : > "$stats"
    printf '\n[%s] START %s\n' "$(date -Is)" "$name"
    (cd "$root" && /usr/bin/time -f '%U\t%S\t%M' -o "$stats" -- "$@") > "$logfile" 2>&1 || rc=$?
    if [[ "$rc" == 0 ]]; then
        # Only explicit producer status markers, never a guessed scientific verdict.
        if grep -Eiq 'Status: WARNING|Graph study (PARTIAL|COMPLETE_WITH_LIMITATIONS)' "$logfile" ||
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
blocked() { WARN=1; record "$1" BLOCKED NA NA NA NA NA "$2"; }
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
        printf 'Start: %s  \nEnd: %s  \nWall time: %s seconds  \n' "$START_ISO" "$stamp" "$((end-START))"
        printf 'Requested CPUs: %s  \nRequested memory (MB/node): %s  \nAllocated GPUs: %s  \nMeasured GPU utilization/memory: N/A\n\n' "${SLURM_CPUS_PER_TASK:-N/A}" "${SLURM_MEM_PER_NODE:-N/A}" "${SLURM_JOB_GPUS:-N/A}"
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
        printf '- EDA producer details: `%s/outputs/logs/00_super_main/execution.log`\n' "$EDA_SJD_ROOT"
        printf '- Semantic child log (existing launcher): `%s/work/semantic_harmonization/job-%s.log`\n' "$OBJ1_ROOT" "${SLURM_JOB_ID:-N/A}"
        printf '- Semantic HTML: `%s/outputs/reports/semantic_harmonization/run_pipeline/semantic_harmonization_final.html`\n' "$OBJ1_ROOT"
        printf '- Logs / stage table: `%s`\n' "$LOG"
        printf '\nExisting files may be from previous attempts. Do not treat a FAILED report or BLOCKED stages as a complete refreshed publication. Independent producer outputs may already have been updated before a failure. Raw logs may contain restricted information; keep all outputs local.\n'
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
# Read-only checks except for the master's own private logs/report.
# Reuse declared requirements and actual runtime environments; never install packages.
preflight() {
    set -uo pipefail
    export PYTHONDONTWRITEBYTECODE=1
    local eda="$1" obj="$2" ep="$3" op="$4" gp="$5"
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
    probe 'Graph interpreter' command -v "$gp"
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
    probe 'OBJ1 and Pharma imports, producer files and configs' python310_runtime "$op" "$op" -B - "$obj" <<'PY'
import importlib, pathlib, re, sys
root = pathlib.Path(sys.argv[1])
print('OBJ1 Python:', sys.version)
assert sys.version_info >= (3,10), sys.version
for name in ('numpy','pandas','pyarrow','openpyxl','scipy','statsmodels','sklearn','matplotlib','seaborn','plotly','yaml','pydantic','pydantic_core','numexpr','bottleneck'):
    mod = importlib.import_module(name)
    print(name, getattr(mod,'__version__','N/A'), getattr(mod,'__file__','N/A'))
from src.semantic_harmonization.study_input import active_study_input
print('Semantic study input: import OK')
# Check the explicit master plan, not an automatic recursive execution.
text = (root/'src/run_all_sjd.sbatch').read_text().split('# Keep the upstream repo')[1]
paths = set(re.findall(r'src/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.(?:py|sh|sbatch)',text))
paths.update(('src/reports/baseline/app.py','src/studies/pharma/config.yaml',
              'src/studies/graph/config.yaml','src/studies/graph/requirements.txt',
              'src/studies/longitudinal_graph/config.yaml',
              'src/studies/longitudinal_graph/methodology_review.yaml'))
for name in sorted(paths):
    assert (root/name).is_file(), name
from src._internal.semantic_harmonization.settings import load_config
cfg = load_config()
codebook = pathlib.Path(cfg['paths']['codebook'])
assert codebook.is_file(), codebook
for name in ('src/studies/pharma/config.yaml','src/studies/graph/config.yaml',
             'src/studies/longitudinal_graph/config.yaml','src/studies/longitudinal_graph/methodology_review.yaml'):
    import yaml
    assert isinstance(yaml.safe_load((root/name).read_text()),dict), name
PY
    probe 'Graph and Longitudinal Graph production requirements' python310_runtime "$gp" env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$gp" -B - "$obj" <<'PY'
import importlib, importlib.metadata as md, pathlib, sys
from packaging.requirements import Requirement
print('Graph Python:', sys.version)
for line in (pathlib.Path(sys.argv[1])/'src/studies/graph/requirements.txt').read_text().splitlines():
    line = line.strip()
    if not line or line.startswith('#'):
        continue
    req = Requirement(line)
    if req.name.lower() == 'pytest':
        continue
    version = md.version(req.name)
    importlib.import_module({'scikit-learn':'sklearn','PyYAML':'yaml'}.get(req.name,req.name))
    print(req.name, version)
    if not req.specifier.contains(version,prereleases=True):
        raise SystemExit(f'Graph requirement {req}; installed {version}')
try:
    import umap
except ImportError:
    print('Status: WARNING: Optional UMAP unavailable; producer may report NOT_ESTIMABLE')
PY
    # Use the existing read-only reference resolver; never seal or approve here.
    if ! python310_runtime "$gp" env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$gp" -B - <<'PY'
from types import SimpleNamespace
import common
from src._internal.studies.longitudinal_graph._review.review_cli import resolve_review_options
from src._internal.studies.longitudinal_graph._review.reference import verify_reference
args = SimpleNamespace(output_root=None, run_id=None, mode='candidate-qc',
                       reference_run_id=None, reference_root=None, freeze_reference=False)
resolved = resolve_review_options(args, common)
seal = resolved.output_root/'references'/f'{resolved.reference_run_id}.json'
if seal.is_file():
    verify_reference(seal)
    print('PASS: Longitudinal Graph historical seal and archive integrity')
else:
    print('Status: WARNING: Historical archive discovered; not sealed/verified by check mode')
PY
    then printf 'Status: WARNING: Longitudinal Graph reference missing, ambiguous or invalid; scientific review remains required\n'; fi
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
run_stage preflight "$OBJ1_ROOT" bash -c 'preflight "$@"' _ "$EDA_SJD_ROOT" "$OBJ1_ROOT" "$EDA_PYTHON" "$OBJ1_PYTHON" "$GRAPH02_PYTHON"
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
# Independent branches may continue if another analytical branch fails.
# Validate the existing local explorer. Never start a blocking web server in batch.
py baseline_report -m src.reports.baseline.app --validate-only || FAIL=1
if py pharma00 src/studies/pharma/00_profile_labs.py &&
   py pharma01 src/studies/pharma/01_run_pharma_main.py &&
   py pharma02 src/studies/pharma/02_pharma_sensitivity.py &&
   py pharma03 src/studies/pharma/03_pharma_multistate_biomarkers.py &&
   py pharma03b src/studies/pharma/03b_pharma_history_feasibility.py &&
   py pharma04 src/studies/pharma/04_pharma_history_aware.py &&
   py pharma05 src/studies/pharma/05_pharma_deck_evidence.py; then
    run_stage pharma_package "$OBJ1_ROOT" bash -c 'python310_runtime "$@"' _ "$OBJ1_PYTHON" bash src/studies/pharma/collect_pharma_deck.sh || FAIL=1
else FAIL=1; fi
graph_py() {
    local stage="$1"; shift
    run_stage "$stage" "$OBJ1_ROOT" bash -c 'python310_runtime "$@"' _ "$GRAPH02_PYTHON" env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$GRAPH02_PYTHON" -u "$@"
}
graph_py graph_study src/studies/graph/run_graph_study.py || FAIL=1
if graph_py longitudinal01 src/studies/longitudinal_graph/01_prepare_longitudinal_data.py; then
    # Candidate QC may be blocked by the historical reference contract; never autoapprove.
    graph_py longitudinal02 src/studies/longitudinal_graph/02_run_longitudinal_mapper.py || FAIL=1
else FAIL=1; fi
blocked longitudinal03 'Requires exact reviewed candidate and scientific approval'
blocked longitudinal04 'Depends on scientifically approved temporal analysis'
blocked medication_review 'Optional restricted individual review; requires separate authorized publication'
blocked economic 'No executable producer in main (only __init__.py)'

exit "$FAIL"
