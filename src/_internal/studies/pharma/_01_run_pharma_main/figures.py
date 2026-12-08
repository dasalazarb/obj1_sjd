"""Analysis figures from computed results."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from .datasets import _numeric


def _plot_heatmap(table: pd.DataFrame, row: str, value: str, path: Path, title: str) -> bool:
    if table.empty:
        return False
    plot_table = table.copy()
    plot_table[value] = pd.to_numeric(plot_table[value], errors="coerce")
    if plot_table[value].notna().sum() == 0:
        return False
    import matplotlib.pyplot as plt
    pivot = plot_table.pivot(index=row, columns="transition_pair", values=value)
    pivot = pivot.apply(pd.to_numeric, errors="coerce").astype(float)
    fig, ax = plt.subplots(figsize=(max(8, .9*len(pivot.columns)), max(3, .55*len(pivot))))
    image = ax.imshow(pivot.to_numpy(dtype=float),
                      aspect="auto", cmap="RdBu_r")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index); ax.set_title(title)
    fig.colorbar(image, ax=ax, label=value.replace("_", " ")); fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return True


def _plot_longitudinal_trajectory(master: pd.DataFrame, source: str, path: Path,
                                  title: str, ylabel: str) -> bool:
    """Plot observations relative to each patient's canonical clinical baseline."""
    baseline = master.loc[master.is_clinical_baseline.fillna(False).astype(bool),
                          ["patient_id", "clinical_anchor_date"]].rename(
                              columns={"clinical_anchor_date": "baseline_date"})
    work = master[["patient_id", "clinical_anchor_date", source]].merge(
        baseline, on="patient_id", how="left", validate="many_to_one")
    work["value"] = _numeric(work[source])
    work.dropna(subset=["value", "clinical_anchor_date", "baseline_date"], inplace=True)
    if work.empty:
        return False
    work["clinical_anchor_date"] = pd.to_datetime(work.clinical_anchor_date)
    work["time_years"] = (work.clinical_anchor_date -
                          pd.to_datetime(work.baseline_date)).dt.days / 365.25

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    for _, patient in work.sort_values("time_years").groupby("patient_id"):
        ax.plot(patient.time_years, patient.value, color="tab:blue", alpha=.12,
                linewidth=.7, marker="o", markersize=2)

    if work.time_years.nunique() == 1:
        aggregate = work.groupby("time_years", as_index=False).value.median()
    else:
        bins = min(12, max(2, int(np.sqrt(len(work)))))
        edges = np.linspace(work.time_years.min(), work.time_years.max(), bins + 1)
        work["time_bin"] = pd.cut(work.time_years, bins=np.unique(edges), include_lowest=True)
        aggregate = work.groupby("time_bin", observed=True).agg(
            time_years=("time_years", "median"), value=("value", "median")).dropna()
    ax.plot(aggregate.time_years, aggregate.value, color="black", linewidth=2.2,
            marker="o", markersize=4, label="Median trajectory")
    ax.set_xlabel("Years since canonical clinical baseline")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n{work.patient_id.nunique()} patients; {len(work)} observations")
    ax.legend(); fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return True


def make_plots(frame: pd.DataFrame, associations: pd.DataFrame, essdai: pd.DataFrame,
               domains: pd.DataFrame, components: pd.DataFrame, labs: pd.DataFrame,
               master: pd.DataFrame, resolved: dict, figures: Path) -> set[str]:
    import matplotlib.pyplot as plt
    made = set(); success = associations[
        associations.model_status.eq("success") &
        associations.interpretability_status.eq("interpretable")]
    path = figures / "01_pharma_transition_associations_forest.pdf"
    if len(success):
        labels = success.from_pop + "→" + success.to_pop + ": " + success.exposure
        y = np.arange(len(success)); fig, ax = plt.subplots(figsize=(9, max(4, .3*len(success))))
        ax.errorbar(success.estimate, y, xerr=[success.estimate-success.ci95_low, success.ci95_high-success.estimate], fmt="o")
        ax.axvline(1, color="grey", ls="--"); ax.set_xscale("log"); ax.set_yticks(y, labels); ax.set_xlabel("Intensity ratio (95% CI)")
        fig.tight_layout(); fig.savefig(path); plt.close(fig); made.add(path.name)
    path = figures / "01_pharma_essdai_change_by_transition.pdf"
    if "delta_essdai" in frame and frame.delta_essdai.notna().any():
        groups = [(name, g.delta_essdai.dropna()) for name, g in frame.groupby("transition_pair") if g.delta_essdai.notna().any()]
        fig, ax = plt.subplots(figsize=(10, 5)); ax.boxplot([x[1] for x in groups], labels=[f"{x[0]}\nn={len(x[1])}" for x in groups])
        ax.axhline(0, color="grey", ls="--"); ax.set_ylabel("Change in ESSDAI"); ax.tick_params(axis="x", rotation=45)
        fig.tight_layout(); fig.savefig(path); plt.close(fig); made.add(path.name)
    specs = [(domains, "domain", "median_change", "01_pharma_essdai_domains_heatmap.pdf", "ESSDAI domain change"),
             (components, "variable", "median_change", "01_pharma_esspri_components_heatmap.pdf", "ESSPRI component change")]
    for table, row, value, name, title in specs:
        if _plot_heatmap(table, row, value, figures/name, title): made.add(name)
    name = "01_pharma_lab_change_heatmap.pdf"
    if not labs.empty:
        displayed = labs.copy()
        displayed.loc[displayed.n_paired < 5, "median_standardized_change"] = np.nan
        if _plot_heatmap(displayed, "lab", "median_standardized_change", figures/name,
                         "Median individual standardized laboratory change"):
            made.add(name)
        else:
            fig, ax = plt.subplots(figsize=(8, 3)); ax.axis("off")
            ax.text(.5, .5, "No lab/transition cells have at least 5 paired measurements",
                    ha="center", va="center")
            fig.tight_layout(); fig.savefig(figures/name); plt.close(fig); made.add(name)
    else:
        fig, ax = plt.subplots(figsize=(8, 3)); ax.axis("off")
        ax.text(.5, .5, "No numeric longitudinal laboratories selected by profile",
                ha="center", va="center")
        fig.tight_layout(); fig.savefig(figures/name); plt.close(fig); made.add(name)
    longitudinal_specs = [
        ("essdai_total", "01_pharma_essdai_longitudinal_trajectory.pdf",
         "Longitudinal ESSDAI trajectory", "ESSDAI total"),
        ("esspri_total", "01_pharma_esspri_longitudinal_trajectory.pdf",
         "Longitudinal ESSPRI trajectory", "ESSPRI total observed"),
    ]
    for feature, name, title, ylabel in longitudinal_specs:
        if feature in resolved and _plot_longitudinal_trajectory(
                master, resolved[feature][1], figures/name, title, ylabel):
            made.add(name)
    return made


def _save(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False)
