#!/usr/bin/env python3
"""Graph02: run the full configured study without required arguments.

The historical Python helpers remain available for callers during migration.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src._internal.studies.graph.stage02.s02_legacy import *  # noqa: F401,F403
from src._internal.studies.graph.stage02 import s02_legacy

def __getattr__(name):
    return getattr(s02_legacy, name)

def main(argv=None):
    from src._internal.studies.graph.stage02.s02_pipeline import main as full_main
    return full_main(argv)

if __name__ == "__main__":
    main()
