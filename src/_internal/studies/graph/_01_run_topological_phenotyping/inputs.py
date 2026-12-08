"""Input reading and validation."""

from __future__ import annotations

import logging
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.studies._shared import load_parquet, validate_integrated_dataset
from src.studies.graph import _lab_contract as LAB
from src.studies.graph._lab_contract import load_current_profile


def load_config(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read the Graph configuration") from exc
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Graph configuration must be a mapping")
    return config


def load_real_inputs(integrated: Path, candidates_path: Path, analysis_mode: str | None = "exploratory") -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if analysis_mode is None or isinstance(analysis_mode, dict):
        summary = analysis_mode if isinstance(analysis_mode, dict) else json.loads(candidates_path.with_name("00_pharma_profile_summary.json").read_text())
        master = load_parquet(integrated)
        candidates, report = LAB.validate_graph_lab_contract(master, pd.read_csv(candidates_path), summary,
            integrated_path=integrated, candidates_path=candidates_path)
        return master, candidates, report
    master = load_parquet(integrated)
    contract = validate_integrated_dataset(master)
    candidates, profile_report = load_current_profile(master, integrated, candidates_path, analysis_mode)
    contract.update(profile_report)
    return master, candidates, contract


def load_age_at_diagnosis(path: Path) -> pd.DataFrame:
    """Load Block A's diagnosis age, retaining missingness when unavailable.

    Curated episode inputs need not contain diagnosis history, so Block A
    cannot always derive this feature. Never substitute visit or baseline age.
    """
    if not path.exists():
        logging.warning("Diagnosis age unavailable: %s; continuing without age_dx", path)
        return pd.DataFrame({"patient_id": pd.Series(dtype="object"), "age_dx": pd.Series(dtype=float)})
    metrics = pd.read_csv(
        path, usecols=lambda column: column in {"patient_id", "age_dx", "age_at_diagnosis"})
    missing = {"patient_id"} - set(metrics)
    if missing:
        raise ValueError(f"Baseline metrics missing required columns: {sorted(missing)}")
    if metrics["patient_id"].duplicated().any():
        raise ValueError("Baseline metrics must contain one row per patient")
    if "age_dx" not in metrics:
        if "age_at_diagnosis" in metrics:
            metrics["age_dx"] = metrics["age_at_diagnosis"]
        else:
            metrics["age_dx"] = np.nan
    if metrics["age_dx"].isna().all():
        logging.warning(
            "Age at diagnosis unavailable in baseline metrics %s; "
            "excluding age_dx from Graph features. Visit/baseline age is not a substitute.",
            path,
        )
    return metrics[["patient_id", "age_dx"]]


def select_baseline(master: pd.DataFrame) -> pd.DataFrame:
    baseline = master.loc[master["is_clinical_baseline"].fillna(False).astype(bool)].copy()
    if baseline["patient_id"].duplicated().any():
        raise ValueError("Clinical baseline must contain at most one row per patient")
    if baseline.empty:
        raise ValueError("No clinical baseline observations")
    return baseline.reset_index(drop=True)
