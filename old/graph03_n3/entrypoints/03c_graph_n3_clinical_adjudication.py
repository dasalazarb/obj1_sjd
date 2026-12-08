#!/usr/bin/env python3
"""Phase C audit of the current Graph02 and Graph03 results; no estimators."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from src._internal.studies.graph.stage03.s03_n3_phasec_adjudication import run_phasec
from src._internal.studies.graph.stage03.s03_run_resolution import current_dependencies


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph03-run',type=Path,help='Explicit Graph03 result directory')
    parser.add_argument('--graph02-release',type=Path,help='Explicit frozen Graph02 manifest or directory')
    parser.add_argument('--output-dir',type=Path,help='Override the current diagnostic directory')
    parser.add_argument('--config',type=Path,default=Path(__file__).parent/'configs/n3_phasec_review.yaml')
    parser.add_argument('--strict', action='store_true', help='Also check optional historical pins and documentary code drift')
    parser.add_argument('--verbose', action='store_true', help='Show traceback on failure')
    args = parser.parse_args(argv)
    try:
        graph03, release, phasec = current_dependencies(args, ROOT, phase='C')
        result = run_phasec(graph03, release, args.output_dir, args.config, ROOT,
            strict=args.strict)
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        if args.verbose:
            raise
        parser.exit(1, f'[Graph03] {exc}\n')
    print(f'[Graph03] Phase C: {result["phasec_status"]}')
    print(f'[Graph03] Resultado: {result["output_dir"]}')


if __name__ == '__main__':
    main()
