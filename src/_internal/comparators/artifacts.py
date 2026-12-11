"""Paths and provenance shared by the OBJ1 comparator phases."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
FEATURES = Path("data/intermediate/build_comparators/clinical_features")
INTEGRATION = Path("data/analytic/10_build_integrated_longitudinal_dataset/comparators")
SEMANTIC = Path("data/analytic/semantic_harmonization/comparators")
QC = Path("outputs/qc/build_comparators")
MASTER = "10_integrated_longitudinal_clinical_episode.parquet"
CONTEXT = "10_integrated_longitudinal_context.parquet"
REGISTRY = "10_variable_registry.csv"
MEMBERS = "10_comparator_membership.parquet"
KEYS = ["patient_id", "clinical_episode_id"]
SOURCE_BASELINE = ["clinical_baseline_episode_id", "clinical_baseline_date", "is_clinical_baseline"]
VIEW_METADATA = ["cohort_group", "protocols", "reference_baseline_episode_id",
                 "reference_baseline_date", "is_reference_baseline", "baseline_provenance", "pop_applicable",
                 *(f"source_{name}" for name in SOURCE_BASELINE)]


class Blocked(RuntimeError):
    """An unavailable dependency prevents a valid phase publication."""


def hash_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(paths: dict[str, Path]) -> dict[str, str | None]:
    return {name: hash_file(path) for name, path in sorted(paths.items())}


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class PhaseContext:
    root: Path
    eda: Path
    work: Path
    phase: str
    inputs: dict[str, Path]
    protected: dict[str, str | None]

    @property
    def manifest(self) -> Path:
        return QC / self.phase / "validation.json"

    def staged(self, path: Path) -> Path:
        target = self.work / path
        target.parent.mkdir(parents=True, exist_ok=True)
        return target


def runtime() -> dict[str, str]:
    from importlib.metadata import version

    return {"python": sys.version.split()[0],
            **{name: version(name) for name in ("numpy", "pandas", "pyarrow")}}
