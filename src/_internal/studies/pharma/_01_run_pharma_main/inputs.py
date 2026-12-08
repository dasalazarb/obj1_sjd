"""Input reading and validation."""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd
import common
from .datasets import DOMAIN_NAMES, FEATURES


DEFAULT_LAB_PROFILE = (common.STUDIES_TABLES_DIR / "pharma" /
                       "00_profile_labs" / "00_pharma_lab_profile.csv")


def load_config(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read the Pharma configuration") from exc
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Pharma configuration must be a mapping")
    return config


def load_lab_profile(path: Path) -> pd.DataFrame:
    """Read and minimally validate the laboratory profiler's data contract."""
    from src.studies.graph._lab_contract import current_profile_path
    from src.studies.graph._pipeline import output_lock

    path = current_profile_path(path)
    with output_lock(path.parent, shared=True):
        profile = pd.read_csv(path)
    required = {"lab", "recommended_use", "result_source", "value_column"}
    missing = required.difference(profile.columns)
    if missing:
        raise ValueError(f"Laboratory profile missing required columns: {sorted(missing)}")
    duplicated = profile.lab.astype(str).duplicated()
    if duplicated.any():
        raise ValueError("Laboratory profile contains duplicate lab names")
    return profile


def _profile_column(row: pd.Series) -> str:
    """Resolve the episode column selected by the profiler without guessing."""
    source = str(row["result_source"])
    key = {"value": "value_column", "text": "text_column",
           "reference_status": "reference_status_column"}.get(source)
    if key is None or key not in row or pd.isna(row[key]):
        return ""
    return str(row[key]).strip()


def _lab_specs(profile: pd.DataFrame, master: pd.DataFrame, use: str) -> list[dict]:
    specs = []
    for _, row in profile.loc[profile.recommended_use.eq(use)].iterrows():
        column = _profile_column(row)
        if not column or column not in master:
            logging.warning("Profiled lab %s has no usable source column %s", row.lab, column)
            continue
        unit_column = str(row.get("unit_column", "")).strip()
        specs.append({"lab": str(row.lab), "column": column,
                      "result_source": str(row.result_source),
                      "unit_column": unit_column if unit_column in master else ""})
    return specs


def _resolve(master: pd.DataFrame) -> tuple[dict[str, tuple[str, str]], list[str]]:
    resolved: dict[str, tuple[str, str]] = {}
    for feature, (family, choices) in FEATURES.items():
        found = [column for column in choices if column in master.columns]
        if found:
            resolved[feature] = (family, found[0])
    domains = []
    for domain in DOMAIN_NAMES:
        score = [f"essdai__{domain}_ordinal_score", f"eg_{domain}_ordinal_score", f"essdai_{domain}_score",
                 f"{domain}_domain_score"]
        flag = [f"essdai_{domain}_active", f"eg_{domain}_active", f"{domain}_active"]
        found = next((x for x in score if x in master.columns), None)
        found = found or next((x for x in flag if x in master.columns), None)
        if found and found not in domains:
            domains.append(found)
            resolved[f"essdai_domain_{domain}"] = ("essdai_domain", found)
    return resolved, domains
