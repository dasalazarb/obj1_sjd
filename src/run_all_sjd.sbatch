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
        printf '**Status: %s** | Mode: canonical production | Job: %s\n\n' "$final" "${SLURM_JOB_ID:-N/A}"
        printf 'Start: %s  \nEnd: %s  \nWall time: %s seconds  \n' "$START_ISO" "$stamp" "$((end-START))"
        printf 'Requested CPUs: %s  \nRequested memory (MB/node): %s  \nAllocated GPUs: %s  \nMeasured GPU utilization/memory: N/A\n\n' "${SLURM_CPUS_PER_TASK:-N/A}" "${SLURM_MEM_PER_NODE:-N/A}" "${SLURM_JOB_GPUS:-N/A}"
        printf '## Stage execution\n\n| Stage | Status | Exit | Wall s | User CPU s | System CPU s | Max RSS KiB | Log / reason |\n|---|---|---:|---:|---:|---:|---:|---|\n'
        awk -F '\t' 'NR>1 {printf "| %s | %s | %s | %s | %s | %s | %s | `%s` |\n",$1,$2,$3,$4,$5,$6,$7,$8}' "$TSV"
        printf '\nCPU and RSS are GNU time measurements for each invoked command and its waited-for descendants; not whole-job peak memory. A zero exit means technical completion, not clinical validation.\n'
        printf '\n## Stage counts\n\n'
        awk -F '\t' 'NR>1 {n[$2]++} END {for (s in n) printf "- %s: %d\n",s,n[s]}' "$TSV"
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
            "$OBJ1_PYTHON" - "$OBJ1_ROOT" <<'PY' || printf 'N/A — unable to read current cohort metadata.\n'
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
    } > "$REPORT/.execution_report.md.tmp"
    mv -f "$REPORT/.execution_report.md.tmp" "$REPORT/execution_report.md"
    printf '\nFinal status: %s\nReport: %s/execution_report.md\n' "$final" "$REPORT"
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
printf 'SjD master | mode: canonical | started: %s\n' "$START_ISO"
# Validate interpreter availability and environment versions before data changes.
run_stage preflight "$OBJ1_ROOT" bash -c '
    set -e
    test -f "$1/src/00_super_main.py"
    # Some legacy producers still read the fixed HPC upstream path.
    test "$(realpath "$1")" = "$(realpath /data/salazarda/data/eda_sjd)"
    command -v "$2" >/dev/null
    command -v "$3" >/dev/null
    command -v "$4" >/dev/null
    test -x /usr/bin/time
    test -n "${SLURM_JOB_ID:-}"
    test -f /data/salazarda/containers/vllm-0.11.2.sif
    test -x /data/salazarda/sjd_container_env/bin/python
    "$2" -c "import sys; assert sys.version_info >= (3,12), sys.version; import pandas, pyarrow, openpyxl; print(sys.version)"
    "$3" -c "import pandas, pyarrow, numpy, scipy, statsmodels; import sys; print(sys.version)"
    "$4" -c "import sys; print(sys.version)"
    git -C "$1" rev-parse HEAD || true
    git rev-parse HEAD || true
' _ "$EDA_SJD_ROOT" "$EDA_PYTHON" "$OBJ1_PYTHON" "$GRAPH02_PYTHON"
# Keep the upstream repo's own dependency order and fail-fast behavior.
run_stage eda "$EDA_SJD_ROOT" "$EDA_PYTHON" -u src/00_super_main.py
py() { local stage="$1"; shift; run_stage "$stage" "$OBJ1_ROOT" "$OBJ1_PYTHON" -u "$@"; }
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
    run_stage pharma_package "$OBJ1_ROOT" bash src/studies/pharma/collect_pharma_deck.sh || FAIL=1
else FAIL=1; fi
graph_py() {
    local stage="$1"; shift
    local graph_path="${GRAPH02_PYTHONPATH:-$HOME/.graph02_deps}"
    run_stage "$stage" "$OBJ1_ROOT" env -u PYTHONHOME PYTHONNOUSERSITE=1 PYTHONPATH="$graph_path" "$GRAPH02_PYTHON" -u "$@"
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
