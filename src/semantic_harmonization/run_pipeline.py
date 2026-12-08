"""Materialize the Step 10 Effective dataset."""
from __future__ import annotations

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "src.semantic_harmonization"


import common

from src._internal.semantic_harmonization.effective_values import EFFECTIVE
from src._internal.semantic_harmonization.inference import InferenceUnavailable
from src._internal.semantic_harmonization.inventory import inventory
from src._internal.semantic_harmonization.settings import load_config, pipeline_config


from src._internal.semantic_harmonization.active_cache import (
    _active_cache_identity,
    _read_active_cache,
    _write_active_cache,
)
from src._internal.semantic_harmonization.active_publication import (
    _active_review,
    promote_existing,
    refresh_active,
    _refresh_active_outputs,
    report_active,
    share_active,
    _write_active_csv,
    _write_active_html,
)
from src._internal.semantic_harmonization.historical_run import run
from src._internal.semantic_harmonization.run_identity import (
    build_identity,
    completed,
    inputs_for,
    now,
)


def main() -> None:
    """Run using YAML and surface safe error types in scheduler output."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--promote-existing", metavar="RUN_ID",
                      help="Publish one explicitly selected historical Effective without rerunning inference")
    mode.add_argument("--report-only", action="store_true",
                      help="Regenerate active QC and HTML without changing the dataset or share CSV")
    mode.add_argument("--share-only", action="store_true",
                      help="Regenerate only to_share.csv and privacy QC using Step 00 subject numbers")
    args = parser.parse_args()
    try:
        cfg = pipeline_config() if args.report_only or args.share_only else load_config()
    except (ValueError, RuntimeError) as error:
        # Configuration is resolved before reading clinical inputs.
        raise SystemExit(f"Harmonization configuration is incomplete ({error}).") from None
    try:
        if args.share_only:
            print(f"Pseudonymized review-only CSV: {share_active(cfg)}")
            return
        if args.report_only:
            print(f"Effective HTML: {report_active(cfg)}")
            return
        effective = (promote_existing(cfg, args.promote_existing)
                     if args.promote_existing else refresh_active(cfg))
    except PermissionError as error:
        raise SystemExit(f"Harmonization stopped because an input or staging path is inaccessible ({error.filename}).") from None
    except (FileNotFoundError, FileExistsError) as error:
        raise SystemExit(f"Harmonization stopped because a required file is missing ({error}).") from None
    except InferenceUnavailable as error:
        raise SystemExit(f"Harmonization stopped before publication ({error}).") from None
    except (ValueError, RuntimeError) as error:
        import traceback

        print(f"ERROR TYPE: {type(error).__name__}", file=sys.stderr)

        for frame in traceback.extract_tb(error.__traceback__):
            print(
                f"{frame.filename}:{frame.lineno} in {frame.name}",
                file=sys.stderr,
            )

        raise SystemExit(
            "Harmonization stopped before publication."
        ) from None
    print(f"Effective Parquet: {effective.resolve()}")


if __name__ == "__main__":
    main()
