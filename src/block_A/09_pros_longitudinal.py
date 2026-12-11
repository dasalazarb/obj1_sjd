#!/usr/bin/env python3
"""ITEMS 7.1–7.3: canonical episode-level PRO analysis.

Scoring is delegated exclusively to :mod:`src.derivations.pro_scoring`.  This
entry point consumes upstream episode assignments and clinical timing; it never
matches assessments by date or reconstructs visits/baseline.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import common  # noqa: E402
from src.derivations.pro_scoring import PRO_PRIMARY_MEASURES
from src._internal.block_A.baseline_time import validate_signed_baseline_time

from src._internal.block_A._09_pros_longitudinal.datasets import (
    AGE_CANDIDATES,
    attach_baseline_covariates,
    attach_baseline_pop,
    attach_parent_protocol,
    canonical_episode_data,
    instrument_columns,
    load_spine,
    OVERLAP_DEFINITION,
    POP_LEVELS,
    PROTOCOL_COLUMNS,
    read,
    SEX_CANDIDATES,
    SPINE_COLUMNS,
)
from src._internal.block_A._09_pros_longitudinal.figures import (
    FIGURES,
    make_figures,
    make_longitudinal_forest,
)
from src._internal.block_A._09_pros_longitudinal.models import fit_model, LOG, longitudinal_tables
from src._internal.block_A._09_pros_longitudinal.qc import range_violations, scoring_qc
from src._internal.block_A._09_pros_longitudinal.summaries import (
    availability_table,
    baseline_table,
    by_pop_table,
    by_visit_table,
    CLINICAL_VISIT_DESCRIPTIVE_NOTE,
    describe,
    ESSPRI_COMPARISON_NOTE,
    fdr,
    LABELS,
    measures,
    NORM,
)
OUT_STEM = common.INTERMEDIATE_DATA_DIR / "09_pros_longitudinal" / "09_pros_episode_level"
TABLES = common.BLOCKA_TABLES_DIR / "09_pros_longitudinal"
QC = common.BLOCKA_QC_DIR / "09_pros_longitudinal"
OVERLAP_DEFAULT = common.OVERLAP_LONGITUDINAL_PARQUET


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--responses", type=Path, default=common.SOURCE_EPISODE_SPINE,
                   help="Canonical episode-assigned dataset containing raw PRO responses")
    p.add_argument("--spine", type=Path, default=common.CLINICAL_VISIT_SPINE_PARQUET)
    p.add_argument("--pop", type=Path, default=common.POP_LONGITUDINAL_PARQUET)
    p.add_argument("--overlap", type=Path, default=OVERLAP_DEFAULT)
    p.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def write(df: pd.DataFrame, path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite: raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    (df.to_parquet(path,index=False) if path.suffix==".parquet" else df.to_csv(path,index=False))


def main() -> None:
    args=parse_args(); logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    for d in (OUT_STEM.parent,TABLES,QC,FIGURES): d.mkdir(parents=True,exist_ok=True)
    raw=read(args.responses)
    spine=attach_baseline_covariates(
        attach_parent_protocol(attach_baseline_pop(load_spine(args.spine),args.pop), raw),
        raw, args.overlap)
    episode,conflicts,violations,mapping=canonical_episode_data(raw,spine)
    duplicates=int(episode.duplicated(["patient_id","clinical_episode_id"]).sum())
    multiple=int(episode.loc[episode.is_clinical_baseline.eq(True)].patient_id.duplicated().sum())
    score_range=range_violations(episode)
    if duplicates or multiple or score_range:
        raise ValueError(f"Hard PRO QC failed: duplicates={duplicates}, multiple_baseline={multiple}, range={score_range}")
    negative=validate_signed_baseline_time(episode)
    if negative:
        LOG.warning("Retaining %d pre-baseline clinical episodes in the canonical PRO product; excluded from baseline-relative longitudinal analyses", negative)
    base=baseline_table(episode); pop=by_pop_table(episode); visit=by_visit_table(episode)
    avail_visit=availability_table(episode,"clinical_visit_number")
    avail_protocol=availability_table(episode,"parent_protocol")
    longitudinal,model_qc,eligible,models,adjusted_slopes=longitudinal_tables(episode)
    score_qc=scoring_qc(raw,episode,violations)
    summary={"n_patients_clinical_spine":spine.patient_id.nunique(),"n_clinical_episodes":len(spine),"n_pro_episode_rows":len(episode),
             "n_baseline_patients":int(episode.is_clinical_baseline.sum()),
             **{f"n_{inst.lower().replace('-','')}_baseline_available":int(episode.loc[episode.is_clinical_baseline.eq(True),primary].notna().sum()) for inst,primary in PRO_PRIMARY_MEASURES.items()},
             **{f"n_{inst.lower().replace('-','')}_longitudinal_eligible":eligible.get(inst,0) for inst in PRO_PRIMARY_MEASURES},
             "n_duplicate_patient_episode":duplicates,"n_multiple_baseline":multiple,
             "n_nonclinical_source_episodes_excluded":mapping["n_nonclinical_episodes_excluded"],
             "n_true_episode_mapping_failures":mapping["n_true_episode_mapping_failures"],
             "n_clinical_episodes_parent_protocol_known":int(episode.parent_protocol.notna().sum()),
             "n_clinical_episodes_parent_protocol_unknown":int(episode.parent_protocol.isna().sum()),
             "n_11d_episodes":int(episode.parent_protocol.astype("string").str.upper().eq("11D").sum()),
             "n_15d_episodes":int(episode.parent_protocol.astype("string").str.upper().eq("15D").sum()),
             "n_11d_patients":int(episode.loc[episode.parent_protocol.astype("string").str.upper().eq("11D"),"patient_id"].nunique()),
             "n_15d_patients":int(episode.loc[episode.parent_protocol.astype("string").str.upper().eq("15D"),"patient_id"].nunique()),
             "n_scoring_range_violations":score_range,
             "n_prebaseline_episodes_retained":negative,
             "n_prebaseline_patients":int(episode.loc[episode.time_since_clinical_baseline_years.lt(0), "patient_id"].nunique())}
    artifacts=[(episode,OUT_STEM.with_suffix(".parquet")),(episode,OUT_STEM.with_suffix(".csv")),(base,TABLES/"09_pros_baseline.csv"),(pop,TABLES/"09_pros_by_baseline_pop.csv"),(visit,TABLES/"09_pros_by_clinical_visit_number.csv"),(avail_visit,TABLES/"09_pros_availability_by_clinical_visit_number.csv"),(avail_protocol,TABLES/"09_pros_availability_by_protocol.csv"),(longitudinal,TABLES/"09_pros_longitudinal_change.csv"),(models,TABLES/"09_pro_longitudinal_models_crude_adjusted.csv"),(adjusted_slopes,TABLES/"09_pro_adjusted_slopes_by_pop.csv"),(pd.DataFrame([summary]),QC/"09_pros_qc_summary.csv"),(score_qc,QC/"09_pros_scoring_qc.csv"),(pd.DataFrame([mapping]),QC/"09_pros_episode_mapping_qc.csv"),(conflicts,QC/"09_pros_duplicate_conflicts.csv"),(model_qc,QC/"09_pros_model_qc.csv")]
    for frame,path in artifacts: write(frame,path,args.overwrite)
    make_figures(visit,pop); make_longitudinal_forest(models)
    LOG.info("Wrote canonical PRO analysis for %d clinical episodes",len(episode))

if __name__ == "__main__": main()
