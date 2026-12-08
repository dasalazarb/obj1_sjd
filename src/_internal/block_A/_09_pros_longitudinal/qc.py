"""Quality checks and diagnostic summaries."""

from __future__ import annotations

import pandas as pd
from src.derivations.pro_scoring import PRO_PRIMARY_MEASURES, PRO_SCORE_RANGES, score_all_pros


def scoring_qc(raw: pd.DataFrame, episode: pd.DataFrame, violations: pd.DataFrame) -> pd.DataFrame:
    rows=[]; normalized = score_all_pros(raw)
    for inst, primary in PRO_PRIMARY_MEASURES.items():
        stem=inst.lower().replace("-","")
        rows.append({"instrument":inst,"n_raw_responses":int(normalized[f"{stem}_any_item_present"].sum()),"n_scored":int(episode[primary].notna().sum()),
                     "n_invalid":int((violations.instrument.eq(inst)).sum()) if len(violations) else 0,
                     "n_out_of_range":int((violations.instrument.eq(inst)).sum()) if len(violations) else 0,
                     "n_partial":int((episode[f"{stem}_available"] & ~episode[f"{stem}_complete"]).sum()),"n_complete":int(episode[f"{stem}_complete"].sum())})
    return pd.DataFrame(rows)


def range_violations(df: pd.DataFrame) -> int:
    return sum(int((pd.to_numeric(df[c],errors="coerce").notna() & ~pd.to_numeric(df[c],errors="coerce").between(lo,hi)).sum()) for c,(lo,hi) in PRO_SCORE_RANGES.items() if c in df)
