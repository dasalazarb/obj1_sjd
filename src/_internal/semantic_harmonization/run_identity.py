"""Input and run identity for semantic harmonization."""

from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import distributions, PackageNotFoundError, version
import os
from pathlib import Path
from src._internal.semantic_harmonization.effective_values import RULE as EFFECTIVE_CONTRACT
from src._internal.semantic_harmonization.report_sources import published
from src._internal.semantic_harmonization.settings import (
    digest,
    file_hash,
    inference_contract,
    inference_mode,
    MODULE,
)
from src.semantic_harmonization.study_input import EFFECTIVE_PUBLICATION


def now() -> str:
    """Return an ISO UTC provenance timestamp."""
    return datetime.now(timezone.utc).isoformat()


def executable_source_hashes() -> dict[str, str]:
    paths = (*MODULE.iterdir(), *Path(__file__).parent.iterdir())
    return {path.name: file_hash(path) for path in sorted(paths)
            if path.is_file() and path.suffix in {".py", ".lock", ".sbatch", ".sh"}}


def build_identity(cfg: dict, resources: dict, inputs: dict) -> dict:
    """Bind cache identity to original bytes, executable code and dependencies."""
    source = executable_source_hashes()
    effective_config = {name: value for name, value in cfg.items()
                        if name not in {"comparison", "report", "validation", "paths", "active_cache_compatibility"}}
    effective_config["paths"] = {name: value for name, value in cfg["paths"].items()
                                 if name not in {"baseline", "audit", "gold"}}
    packages = {}
    for name in ("pandas", "pyarrow", "pydantic", "numpy", "torch", "transformers", "vllm", "rank-bm25", "rapidfuzz"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    resource_identity = {name: {k: item.get(k) for k in ("revision", "version", "sha256", "status")}
                         for name, item in resources["resources"].items()}
    return dict(publication=EFFECTIVE_PUBLICATION, effective_contract=EFFECTIVE_CONTRACT,
                inference_profile=digest(inference_contract(cfg)), inference_mode=inference_mode(cfg),
                comparison={"status": "not_used"}, baseline={"status": "not_used"},
                inputs=inputs, source=digest(source), config=digest(effective_config),
                resources=resource_identity, dependencies=packages,
                execution_environment={
                    "container_sha256": os.environ.get("SJD_CONTAINER_SHA256"),
                    "runtime_sha256": digest(sorted((item.metadata["Name"], item.version) for item in distributions()
                                                    if item.metadata["Name"])),
                })


def inputs_for(cfg: dict) -> dict:
    """Hash the required Step 10 input and configured optional sources."""
    paths = cfg["paths"]
    if not Path(paths["integrated"]).is_file():
        raise FileNotFoundError(f"Step 10 input missing: {paths['integrated']}")
    hashes = {}
    for name in ("integrated", "context", "source_events"):
        path = Path(paths[name]) if paths.get(name) else None
        if path is not None and path.is_file():
            hashes[name] = file_hash(path)
        elif path is not None and name == "source_events":
            raise FileNotFoundError(f"Configured source events missing: {path}")
    return hashes


def completed(out: Path, analytic: Path, identity: dict) -> None:
    """Verify an existing completed run before reusing it."""
    if published(out, analytic.parent, expected_id=analytic.name).manifest["identity"] != identity:
        raise ValueError("Published run failed identity verification")
