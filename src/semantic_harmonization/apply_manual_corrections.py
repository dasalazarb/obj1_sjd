"""Apply the local manual corrections to the canonical Effective (CPU only)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "src.semantic_harmonization"

from src._internal.semantic_harmonization.active_publication import apply_manual_active
from src._internal.semantic_harmonization.settings import pipeline_config


def main():
    start = time.monotonic()
    cpu_start = time.process_time()
    status = "FAILED"
    print(f"apply_manual_corrections.py | mode=CPU | start={datetime.now().isoformat()}")
    try:
        target = apply_manual_active(pipeline_config())
        print(f"Effective: {target}")
        status = "SUCCESS"
    finally:
        print(f"End={datetime.now().isoformat()} | duration_s={time.monotonic()-start:.2f}"
              f" | process_cpu_s={time.process_time()-cpu_start:.2f} | RAM=N/A | GPU=N/A"
              f" | status={status}")


if __name__ == "__main__":
    main()
