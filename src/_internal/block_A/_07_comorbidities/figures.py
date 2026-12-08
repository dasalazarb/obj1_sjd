"""Analysis figures from computed results."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import common
from .conditions import Condition
from .qc import _nonnegative_interval_errors


FIGURES_DIR = common.OUTPUTS_DIR / "figures" / "block_A" / "07_comorbidities"


def _plot_save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", metadata={"Title": "Section 5 comorbidity analysis"}); plt.close(fig)
    if path.stat().st_size < 1000: raise IOError(f"Generated figure appears empty: {path}")


def create_dotplot(overall: pd.DataFrame) -> None:
    d = overall.sort_values(["pct_total_cohort", "display_label"], ascending=[True, False])
    fig, ax = plt.subplots(figsize=(10, max(6, .45*len(d))))
    y = np.arange(len(d)); pct = d["pct_total_cohort"].to_numpy(dtype=float)
    bars = ax.barh(y, pct, color="#2c7fb8")
    ax.set_yticks(y, d["display_label"]); ax.set_xlabel("Patients at baseline (%)"); ax.grid(axis="x", alpha=.25)
    xmax = max(5.0, float(np.nanmax(pct)) if len(pct) else 5.0)
    ax.set_xlim(0, xmax * 1.25)
    for bar, (_, r) in zip(bars, d.iterrows()):
        ax.annotate(f"{int(r.n_positive)}/{int(r.n_total_cohort)} ({r.pct_total_cohort:.1f}%)",
                    (bar.get_width(), bar.get_y() + bar.get_height()/2),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
    fig.text(.01, .01, "Bars use the total baseline cohort denominator; empty condition fields are coded as absent.", fontsize=8)
    fig.subplots_adjust(bottom=.1, left=.3); _plot_save(fig, FIGURES_DIR/"07_comorbidities_dotplot.pdf")


def create_grouped_barplot(by_pop: pd.DataFrame) -> None:
    d = by_pop.sort_values(["pct_total_cohort", "display_label"], ascending=[True, False]).reset_index(drop=True)
    values = d[[f"pct_pop{i}" for i in range(1, 4)]].to_numpy(dtype=float)
    masked = np.ma.masked_invalid(values)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#d9d9d9")
    fig, ax = plt.subplots(figsize=(8, max(7, .45*len(d))))
    image = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=0, vmax=max(1.0, float(np.nanmax(values)) if np.isfinite(values).any() else 1.0))
    ax.set_xticks(range(3), ["Pop 1", "Pop 2", "Pop 3"])
    ax.set_yticks(range(len(d)), d["display_label"])
    for row_idx, r in d.iterrows():
        for col_idx in range(3):
            pct = r[f"pct_pop{col_idx+1}"]; n = r[f"n_pop{col_idx+1}"]; N = r[f"N_pop{col_idx+1}"]
            label = "Not estimable" if pd.isna(pct) else f"{pct:.1f}%\n({int(n)}/{int(N)})"
            ax.text(col_idx, row_idx, label, ha="center", va="center", fontsize=7,
                    color="white" if pd.notna(pct) and pct > 0.6*np.nanmax(values) else "black")
    ax.set_title("Baseline comorbidity prevalence by Pop")
    cbar = fig.colorbar(image, ax=ax); cbar.set_label("Prevalence (%)")
    fig.text(.01, .01, "Cells use baseline Pop denominators; empty condition fields are coded as absent. Grey cells are not estimable.", fontsize=8)
    fig.subplots_adjust(left=.35, bottom=.12); _plot_save(fig, FIGURES_DIR/"07_comorbidities_grouped_bar.pdf")


def create_progression_forestplot(
    progression: pd.DataFrame,
    sections: Sequence[tuple[str, Sequence[Condition]]],
    path: Path,
) -> None:
    """Create one forest plot with clinical group headers and separators."""
    panels = [("Longitudinal ESSDAI trajectory", "Difference in annual ESSDAI slope", 0, False), ("Progression to ESSDAI >=5", "Progression to ESSDAI ≥5", 1, True), ("New ESSDAI-domain involvement", "Development of new ESSDAI-domain involvement", 1, True)]
    plot_rows: list[tuple[str, Condition | None]] = []
    for section, conditions in sections:
        plot_rows.append((section, None))
        plot_rows.extend((condition.label, condition) for condition in conditions)
    plot_rows = plot_rows[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(20, max(8, .42*len(plot_rows))), sharey=True)
    for ax, (outcome, title, null, logscale) in zip(axes, panels):
        d = progression[(progression["outcome"] == outcome) & ((progression["effect_measure"] == "Beta per year") if "trajectory" in outcome else True)].set_index("comorbidity")
        for y, (_, condition) in enumerate(plot_rows):
            if condition is None:
                ax.axhline(y - .5, color="#bdbdbd", lw=.8, zorder=0)
                continue
            name = condition.name
            if name in d.index and np.isfinite(d.loc[name, ["estimate", "ci95_low", "ci95_high"]].astype(float)).all():
                r=d.loc[name]; errors = _nonnegative_interval_errors([r.estimate], [r.ci95_low], [r.ci95_high])
                ax.errorbar(r.estimate, y, xerr=errors, fmt="o", color="#2166ac" if r.model_status=="fitted" else "#b2182b", capsize=2)
                counts = (f"exposed={int(r.n_exposed)}" if pd.notna(r.n_exposed)
                          else f"n={int(r.n_patients)}")
                if pd.notna(r.n_exposed_events):
                    counts += f", exposed events={int(r.n_exposed_events)}"
                if pd.notna(r.get("fdr_bh_q_value", np.nan)):
                    counts += f", q={float(r.fdr_bh_q_value):.3g}"
                elif pd.notna(r.p_value):
                    counts += f", p={float(r.p_value):.3g}"
                ax.annotate(counts, (r.estimate,y), xytext=(5,4), textcoords="offset points", fontsize=6)
            else: ax.plot(null, y, marker="x", color="gray")
        ax.axvline(null, color="black", ls="--", lw=.8); ax.set_title(title); ax.grid(axis="x", alpha=.2)
        if logscale: ax.set_xscale("log"); ax.set_xlabel("Hazard ratio (log scale)")
        else: ax.set_xlabel("Adjusted beta per year")
    axes[0].set_yticks(range(len(plot_rows)), [label for label, _ in plot_rows])
    for tick, (_, condition) in zip(axes[0].get_yticklabels(), plot_rows):
        if condition is None:
            tick.set_fontweight("bold"); tick.set_color("#333333")
    fig.text(.01,.01,"Rheumatologic exposure is general OR history OR confirmed, with blank source fields treated as false. Models adjust for baseline ESSDAI, baseline Pop, age, and sex when support permits. X marks not estimable; red denotes reduced models. Associations are not causal.",fontsize=8)
    fig.subplots_adjust(left=.24,bottom=.08,wspace=.12); _plot_save(fig, path)


def create_family_plot(table: pd.DataFrame, path: Path, historical: bool=False) -> None:
    value="percent_documented_total_cohort" if historical else "pct_confirmed"
    d=table.sort_values(value); fig,ax=plt.subplots(figsize=(10,max(5,.32*len(d))))
    ax.barh(np.arange(len(d)),d[value],color="#2c7fb8"); ax.set_yticks(np.arange(len(d)),d.display_label)
    ax.set_xlabel("Patients with documented history (%)" if historical else "Patients with confirmed condition (%)")
    ax.grid(axis="x",alpha=.25); _plot_save(fig,path)


def create_sectioned_comorbidity_plot(base: pd.DataFrame,
                                      sections: Sequence[tuple[str, Sequence[Condition]]],
                                      path: Path, xlabel: str) -> None:
    """Plot one condition figure with labeled clinical sections and separators."""
    rows: list[tuple[str, Condition | None, float]] = []
    for section, conditions in sections:
        rows.append((section, None, np.nan))
        for condition in conditions:
            prevalence = 100 * base[condition.name].fillna(False).astype(bool).mean() if len(base) else np.nan
            rows.append((condition.label, condition, prevalence))
    fig, ax = plt.subplots(figsize=(11, max(7, .34 * len(rows))))
    y = np.arange(len(rows))[::-1]
    for ypos, (label, condition, prevalence) in zip(y, rows):
        if condition is None:
            ax.text(0, ypos, label, va="center", ha="left", fontweight="bold",
                    transform=ax.get_yaxis_transform())
            ax.axhline(ypos - .5, color="#bdbdbd", lw=.7)
        else:
            ax.barh(ypos, prevalence, color="#2c7fb8", height=.72)
    ax.set_yticks([pos for pos, (_, condition, _) in zip(y, rows) if condition is not None],
                  [label for label, condition, _ in rows if condition is not None])
    ax.set_xlabel(xlabel); ax.grid(axis="x", alpha=.25)
    fig.subplots_adjust(left=.35, bottom=.08)
    _plot_save(fig, path)


def create_standard_figures(overall: pd.DataFrame, by_pop: pd.DataFrame, burden: pd.DataFrame) -> None:
    """Create requested figures exclusively from their published tables."""
    d=overall.sort_values("pct")
    fig,ax=plt.subplots(figsize=(10,max(6,.25*len(d))))
    ax.scatter(d.pct,np.arange(len(d))); ax.set_yticks(np.arange(len(d)),d.display_label)
    ax.set_xlabel("Baseline prevalence (%)"); ax.grid(axis="x",alpha=.25)
    _plot_save(fig,FIGURES_DIR/"07_comorbidities_dotplot.pdf")
    x=np.arange(len(by_pop)); fig,ax=plt.subplots(figsize=(max(12,.22*len(x)),7))
    for i,pop in enumerate((1,2,3)): ax.bar(x+(i-1)*.25,by_pop[f"pct_pop{pop}"],.25,label=f"Pop{pop}")
    ax.set_xticks(x,by_pop.display_label,rotation=90); ax.set_ylabel("Baseline prevalence (%)"); ax.legend()
    _plot_save(fig,FIGURES_DIR/"07_comorbidities_by_pop_grouped_bar.pdf")
    b=burden.loc[burden.group.eq("Overall")]
    fig,ax=plt.subplots(figsize=(10,5)); ax.bar(b.burden,b["mean"],yerr=b.SD.fillna(0))
    ax.tick_params(axis="x",rotation=35); ax.set_ylabel("Mean baseline condition count")
    _plot_save(fig,FIGURES_DIR/"07_comorbidity_burden_by_family.pdf")
