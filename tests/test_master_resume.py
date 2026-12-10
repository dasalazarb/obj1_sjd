"""Exercise master dispatch with synthetic producers, never real clinical data."""
from pathlib import Path
import os
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "src/run_all_sjd.sbatch"


def test_master_rejects_invalid_resume_before_writing_logs(tmp_path):
    result = subprocess.run(["bash", str(SCRIPT), "--resume-from", "unknown"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 2
    assert "Unknown resume stage" in result.stderr
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("args,first", [
    ([], "eda"),
    (["--resume-from", "07_comorbidities"], "07_comorbidities"),
    (["--resume-from", "17_temporal_validation"], "17_temporal_validation"),
])
def test_master_resume_dispatch(tmp_path, args, first):
    source = SCRIPT.read_text()
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
    # Preserve the real dispatch, lock, status recording and report code.
    # Stub only the actual environment probes and producers.
    marker = "export -f preflight\nrun_stage preflight "
    assert source.count(marker) == 1
    source = source.replace(marker, """preflight() { echo 'PASS synthetic'; }
python310_runtime() { printf '%s\\n' "$*"; }
export -f python310_runtime preflight
run_stage preflight """)
    script = tmp_path / "master.sbatch"
    script.write_text(source)
    (tmp_path / "common.py").touch()
    semantic = tmp_path / "src/semantic_harmonization/run_harmonization.sbatch"
    semantic.parent.mkdir(parents=True)
    semantic.write_text("exit 0\n")
    logs = tmp_path / "outputs/logs/run_all_sjd"
    logs.mkdir(parents=True)
    previous = logs / "06_overlap.log"
    previous.write_text("previous log\n")
    env = dict(os.environ, SLURM_SUBMIT_DIR=str(tmp_path), EDA_SJD_ROOT=str(tmp_path),
               OBJ1_PYTHON="/bin/true", EDA_PYTHON="/bin/true")
    result = subprocess.run(["bash", str(script), *args], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    rows = [line.split("\t") for line in (logs / "stages.tsv").read_text().splitlines()[1:]]
    assert rows[0][:2] == ["preflight", "SUCCESS"]
    executed = [row[0] for row in rows[1:] if row[1] == "SUCCESS"]
    assert executed[0] == first
    assert executed[-1] == "17_temporal_validation"
    assert all(row[1] in {"SUCCESS", "SKIPPED"} for row in rows)
    if args:
        assert previous.read_text() == "previous log\n"
        assert "Resume from: " in (tmp_path / "outputs/reports/run_all_sjd/execution_report.md").read_text()
        assert all(row[1] == "SKIPPED" for row in rows[1:rows.index(next(row for row in rows if row[0] == first))])
