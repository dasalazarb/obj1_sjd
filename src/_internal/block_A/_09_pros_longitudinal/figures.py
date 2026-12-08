"""Analysis figures from computed results."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import common
from .summaries import LABELS, measures


FIGURES = common.OUTPUTS_DIR / "figures" / "block_A" / "09_pros_longitudinal"


def make_figures(by_visit: pd.DataFrame, by_pop: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True,exist_ok=True)
    primary={"ESSPRI":"esspri_total","SF-36":"sf36_pcs","PROFAD":"profad_total","MDAFS":"mdafs_global"}
    for inst,measure in primary.items():
        d=by_visit.loc[by_visit.measure.eq(measure)].sort_values("clinical_visit_number")
        fig,ax=plt.subplots(figsize=(7,4)); ax.plot(d.clinical_visit_number,d["mean"],marker="o")
        for _,r in d.iterrows(): ax.annotate(f"n={int(r.n_available)}",(r.clinical_visit_number,r["mean"]),xytext=(0,6),textcoords="offset points",ha="center",fontsize=7)
        ax.set(xlabel="Clinical visit number (descriptive only)",ylabel=LABELS.get(measure,measure),title=f"{inst} trajectory")
        fig.tight_layout(); fig.savefig(FIGURES/f"09_{inst.lower().replace('-','')}_trajectory.pdf"); plt.close(fig)
    d=by_pop.loc[by_pop.measure.isin(primary.values())]
    fig,ax=plt.subplots(figsize=(9,5))
    for i,(measure,g) in enumerate(d.groupby("measure")):
        ax.plot(np.arange(3)+i*.06,g.set_index("baseline_pop").reindex(["Pop1","Pop2","Pop3"])["mean"],marker="o",label=LABELS.get(measure,measure))
    ax.set_xticks(range(3),["Pop1","Pop2","Pop3"]); ax.set_ylabel("Baseline mean (instrument scale)"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(FIGURES/"09_pros_by_pop.pdf"); plt.close(fig)


def make_longitudinal_forest(models: pd.DataFrame) -> None:
    """Plot crude and adjusted reference-Pop slopes without significance filtering."""
    order = [measure for _, measure in measures()]
    plot = models.loc[models.model.isin(["crude", "adjusted"])].copy()
    plot["order"] = pd.Categorical(plot.measure, categories=order, ordered=True)
    plot = plot.sort_values(["order", "model"])
    fig_height = max(5, .38 * len(order) + 1.5)
    fig, ax = plt.subplots(figsize=(9, fig_height)); ybase = {measure:i for i,measure in enumerate(order)}
    styles = {"crude":(-.11,"o","Crude"), "adjusted":(.11,"s","Adjusted")}
    for specification,(offset,marker,label) in styles.items():
        d=plot.loc[plot.model.eq(specification) & plot.annual_change_estimate.notna()]
        y=np.array([ybase[m]+offset for m in d.measure])
        ax.errorbar(d.annual_change_estimate,y,
                    xerr=np.vstack([d.annual_change_estimate-d.CI95_low,d.CI95_high-d.annual_change_estimate]),
                    fmt=marker,capsize=2,linestyle="none",label=label)
    ax.axvline(0,color="0.4",linewidth=1)
    ax.set(yticks=range(len(order)),yticklabels=[LABELS.get(x,x) for x in order],
           xlabel="Annual change (instrument units / year)")
    ax.invert_yaxis(); ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES/"09_pro_annual_change_crude_adjusted.pdf"); plt.close(fig)
