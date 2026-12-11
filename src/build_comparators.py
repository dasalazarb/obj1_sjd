#!/usr/bin/env python3
"""Run the comparator pipeline against the existing EDA and OBJ1 checkouts."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

# Support running this file directly from the editor as well as from the project.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import common


def main() -> int:
    """Resolve canonical roots and launch the EDA phases with this interpreter."""
    eda = common.EDA_SJD_ROOT.expanduser().resolve()
    if "EDA_SJD_ROOT" not in os.environ and not eda.is_dir():
        eda = ROOT.with_name("eda_sjd")
    worker = eda / "src/_internal/comparators/pipeline.py"
    if not worker.is_file():
        print(f"FAILED: Comparator EDA modules not found at {worker}. Check EDA_SJD_ROOT and the EDA checkout.", file=sys.stderr)
        return 2
    return subprocess.run(
        [sys.executable, "-m", "_internal.comparators.pipeline", "--obj1-root", str(ROOT)],
        cwd=eda / "src", check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
