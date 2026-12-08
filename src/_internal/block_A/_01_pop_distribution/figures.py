"""Analysis figures from computed results."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from .classification import MISSINGNESS_MARKERS, MISSINGNESS_ORDER
from .summaries import POP_ORDER


POP_COLORS = {"Pop1": "#d95f02", "Pop2": "#7570b3", "Pop3": "#1b9e77", "Unclassifiable": "#9e9e9e"}


def make_pop_swimmer_plot(longitudinal: pd.DataFrame, baseline: pd.DataFrame, output_path: Path, warnings: list[str]) -> int:
    plot_df = longitudinal.dropna(subset=["patient_id", "time_years"]).copy()
    if plot_df.empty:
        warnings.append("No valid dated longitudinal rows available for swimmer plot.")
        return 0
    max_time = float(plot_df["time_years"].max())
    x_limit = max_time
    outside = 0
    if max_time > 15:
        x_limit = float(plot_df["time_years"].quantile(0.99))
        outside = int((plot_df["time_years"] > x_limit).sum())
        warnings.append(f"Swimmer plot x-axis limited to 99th percentile ({x_limit:.2f} years); {outside} points outside.")
    summary = plot_df.groupby("patient_id").agg(first=("time_years", "min"), last=("time_years", "max"), visits=("time_years", "count")).reset_index()
    base_status = baseline.set_index("patient_id")["pop_status"].to_dict()
    summary["baseline_pop"] = summary["patient_id"].map(base_status).fillna("Unclassifiable")
    summary["pop_rank"] = summary["baseline_pop"].map({p: i for i, p in enumerate(POP_ORDER)}).fillna(99)
    summary = summary.sort_values(["pop_rank", "last", "visits"], ascending=[True, False, False]).reset_index(drop=True)
    grouped_summaries = {pop: summary[summary["baseline_pop"] == pop].copy() for pop in POP_ORDER}
    for pop, group in grouped_summaries.items():
        grouped_summaries[pop]["y"] = np.arange(len(group), 0, -1)
    y_map = pd.concat(grouped_summaries.values(), ignore_index=True).set_index("patient_id")["y"].to_dict()
    plot_df["y"] = plot_df["patient_id"].map(y_map)
    plot_df["baseline_pop"] = plot_df["patient_id"].map(base_status).fillna("Unclassifiable")
    x_ticks = [(0, "baseline"), (0.5, "6 mo"), (1, "1y"), (2, "2y"), (4, "4y"), (6, "6y"), (8, "8y"), (10, "10y")]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for baseline_pop in POP_ORDER:
        group = grouped_summaries[baseline_pop]
        panel_df = plot_df[plot_df["baseline_pop"] == baseline_pop]
        height = min(18, max(6, len(group) * 0.07 + 3))
        fig, ax = plt.subplots(figsize=(13, height))
        for _, row in group.iterrows():
            ax.hlines(row["y"], row["first"], row["last"], color="#d0d0d0", linewidth=0.8, zorder=1)
        for pop in POP_ORDER:
            pop_sub = panel_df[panel_df["pop_status"] == pop]
            for missingness_label in MISSINGNESS_ORDER:
                sub = pop_sub[pop_sub["pop_missingness_label"].eq(missingness_label)]
                if sub.empty:
                    continue
                is_complete = missingness_label == "ESSDAI and ESSPRI available"
                ax.scatter(
                    sub["time_years"],
                    sub["y"],
                    s=12 if is_complete else 24,
                    marker=MISSINGNESS_MARKERS[missingness_label],
                    color=POP_COLORS[pop],
                    edgecolors="none" if is_complete else "#222222",
                    linewidths=0 if is_complete else 0.45,
                    label=pop if is_complete else None,
                    alpha=0.9,
                    zorder=2 if is_complete else 3,
                )
        for x, label in x_ticks:
            ax.axvline(x, color="#777777", linestyle="--", linewidth=0.7, alpha=0.6)
            if x <= max(x_limit, 10):
                ax.text(x, 1.01, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color="#555555")
        ax.set_xlim(left=-0.05, right=max(x_limit, 10) * 1.02)
        ax.set_ylim(0, max(len(group), 1) + 1)
        ax.set_yticks([])
        ax.set_ylabel("Patients")
        ax.set_xlabel("Time since baseline (years)")
        ax.set_title(
            f"Longitudinal classification for baseline {baseline_pop} patients (n={len(group)})\n"
            "Time since first recorded visit; points colored by ESSDAI/ESSPRI-defined population",
            loc="left",
            fontsize=11,
            color=POP_COLORS[baseline_pop],
            pad=18,
        )
        if group.empty:
            ax.text(0.5, 0.5, "No patients", transform=ax.transAxes, ha="center", va="center", color="#777777")
        pop_handles = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor=POP_COLORS[pop], markeredgecolor="none", markersize=6, label=pop)
            for pop in POP_ORDER
        ]
        missingness_handles = [
            Line2D(
                [0],
                [0],
                marker=MISSINGNESS_MARKERS[label],
                color="none",
                markerfacecolor="#ffffff",
                markeredgecolor="#222222",
                markeredgewidth=0.8,
                markersize=6,
                label=label,
            )
            for label in MISSINGNESS_ORDER
        ]
        # Keep both legends inside the figure canvas.  Anchoring them below the
        # axes (and then relying on ``bbox_inches='tight'``) made the legend
        # titles and entries collide in short panels.
        fig.legend(
            handles=pop_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.32),
            frameon=False,
            ncol=4,
            columnspacing=2.5,
            handletextpad=0.8,
            borderaxespad=0,
            title="Population color",
            fontsize=9,
            title_fontsize=10,
        )
        fig.legend(
            handles=missingness_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.17),
            frameon=False,
            ncol=3,
            columnspacing=1.8,
            handletextpad=0.6,
            borderaxespad=0,
            title="ESSDAI/ESSPRI availability marker",
            fontsize=9,
            title_fontsize=10,
        )
        fig.text(
            0.02,
            0.025,
            "Pop1 = ESSDAI ≥5; Pop2 = ESSDAI <5 and ESSPRI ≥5; Pop3 = ESSDAI <5 and ESSPRI <5; grey = insufficient data. Marker shape shows which score is missing and the available score's <5 vs ≥5 side.",
            fontsize=8,
        )
        # Reserve a dedicated lower band for the two legends and footnote.
        # This is deliberately explicit instead of ``tight_layout`` because
        # the legends are figure-level artists.
        fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.42)
        suffix = baseline_pop.lower()
        panel_path = output_path.with_name(f"{output_path.stem}_{suffix}{output_path.suffix}")
        fig.savefig(panel_path, bbox_inches="tight")
        plt.close(fig)
    return outside
