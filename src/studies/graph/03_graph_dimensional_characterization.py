#!/usr/bin/env python3
"""Graph03A v2 structural validation of frozen baseline clinical geometry."""
from argparse import ArgumentParser
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from threadpoolctl import threadpool_limits

from src._internal.studies.graph.stage03.dimensional.d03_missingness import reason
from src._internal.studies.graph.stage03.dimensional.d03_pipeline import CONFIG, OUTPUT, STAGES, run
from src._internal.studies.graph.stage03.dimensional.d03_reference import DEFAULTS


def parse_args(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('smoke', 'screen'), required=True)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--stop-after', choices=STAGES[1:4])
    parser.add_argument('--resume-from', choices=STAGES[2:])
    parser.add_argument('--parent-run-dir', type=Path)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--review-key', type=Path)
    parser.add_argument('--review-key-sha256')
    parser.add_argument('--technical-only', action='store_true')
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--protocol-metadata', type=Path)
    parser.add_argument('--protocol-sha256')
    for key, default in DEFAULTS.items():
        parser.add_argument('--' + key.replace('_', '-'), type=Path, default=default)
    args = parser.parse_args(argv)
    # Signed adjudication remains optional; exploratory computation needs no signature.
    review_set = (args.review, args.review_key, args.review_key_sha256)
    if bool(args.resume_from) != bool(args.parent_run_dir):
        parser.error('--resume-from and --parent-run-dir must be supplied together')
    if any(review_set) and (not all(review_set) or args.resume_from not in ('null', 'interpretation')):
        parser.error('Optional signed review requires all three review arguments and null/interpretation resume')
    if args.preflight_only and (args.resume_from or args.stop_after):
        parser.error('--preflight-only cannot be combined with phase controls')
    if args.resume_from and args.profile == 'smoke':
        parser.error('Smoke is a technical run and uses its own checkpoints')
    if args.resume_from and args.stop_after and STAGES.index(args.stop_after) < STAGES.index(args.resume_from):
        parser.error('--stop-after cannot precede --resume-from')
    if args.resume_from == 'interpretation' and args.technical_only:
        parser.error('Technical-only runs cannot request interpretation')
    if bool(args.protocol_metadata) != bool(args.protocol_sha256):
        parser.error('--protocol-metadata and --protocol-sha256 must be supplied together')
    for checksum in (args.protocol_sha256, args.review_key_sha256):
        if checksum and not re.fullmatch(r'[a-f0-9]{64}', checksum):
            parser.error('Expected a lowercase SHA-256 checksum')
    return args


def main(argv=None):
    args = parse_args(argv)
    os.umask(0o077)
    with threadpool_limits(limits=1):
        try:
            return run(args)
        except (ValueError, KeyError, OSError, RuntimeError, TypeError) as exc:
            print('FAILED', reason(exc), file=sys.stderr, flush=True)
            return 1


if __name__ == '__main__':
    sys.exit(main())
