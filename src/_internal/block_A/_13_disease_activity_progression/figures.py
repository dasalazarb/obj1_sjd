"""Analysis figures from computed results."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import (
    ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS,
    ESSDAI_HIGH_CUTOFF,
    ESSDAI_MODERATE_OR_HIGH_CUTOFF,
)
from .continuous_models import continuous_model_data, marginal_predictions
from .contracts import DOMAIN_LABELS, ESSDAI, STATE_ORDER
from .endpoints import DELTA_STATUSES, EVER_WORSENING_CATEGORIES, ever_worsening_categories
from .survival import km_estimate, MIN_KM_EVENTS


DELTA_COLORS = {"improved": "#0072B2", "stable": "#999999", "worsened": "#D55E00"}
EVER_WORSENING_COLORS = {"never_observed": "#999999", "ever_not_last": "#0072B2",
                         "ever_and_last": "#D55E00"}
EVER_WORSENING_STYLES = {"never_observed": "-", "ever_not_last": "--", "ever_and_last": "-"}


def plot_ever_worsening_trajectories(df: pd.DataFrame, endpoints: pd.DataFrame, k: int, path: Path) -> None:
    """Plot observed ESSDAI trajectories by ever/last worsening category."""
    fig, axes = plt.subplots(1, len(STATE_ORDER), figsize=(15, 6), sharey=True, squeeze=False)
    ordered = df.sort_values(["patient_id", "clinical_anchor_date", "clinical_episode_id"], kind="stable")
    groups = {pid: g for pid, g in ordered.groupby("patient_id", sort=False)}
    categories = ever_worsening_categories(endpoints, k)
    labels = {"never_observed": f"Never observed ≥{k}", "ever_not_last": f"No longer ≥{k} at last observed visit",
              "ever_and_last": f"Observed ≥{k} ever and at last visit"}
    for ax, state in zip(axes[0], STATE_ORDER):
        subset = endpoints.loc[endpoints.baseline_state.eq(state)].sort_values("patient_id", kind="stable")
        # Background first; event trajectories remain visible in dense Low panels.
        for zorder, category in enumerate(EVER_WORSENING_CATEGORIES, start=2):
            for row in subset.loc[categories.loc[subset.index].eq(category)].itertuples():
                g = groups[row.patient_id]
                g = g.loc[g[ESSDAI].notna() & (g.clinical_episode_id.eq(row.baseline_clinical_episode_id)
                                              | g.clinical_anchor_date.gt(row.baseline_date))]
                time = (g.clinical_anchor_date - row.baseline_date).dt.total_seconds() / (365.25 * 86400)
                alpha = (.15 if state == "Low" else .35) if category == "never_observed" else .8
                ax.plot(time, g[ESSDAI], color=EVER_WORSENING_COLORS[category],
                        linestyle=EVER_WORSENING_STYLES[category], alpha=alpha,
                        linewidth=.8 if category == "never_observed" else 1.1,
                        marker="o", markersize=2.5, zorder=zorder)
        for cutoff in (ESSDAI_MODERATE_OR_HIGH_CUTOFF, ESSDAI_HIGH_CUTOFF):
            ax.axhline(cutoff, color="#555555", alpha=.45, linestyle=":", linewidth=.7, zorder=1)
            ax.text(.98, cutoff, f"ESSDAI {cutoff}", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8)
        followup = f"Median follow-up {subset.followup_years.median():.2f} years" if len(subset) else "Follow-up not estimable"
        ax.set(title=f"Baseline {state}: n={len(subset)}\n{followup}", xlabel="Years since official clinical baseline")
        counts = categories.loc[subset.index].value_counts()
        ax.text(.5, -.25, "\n".join(f"{labels[c]}: n={counts.get(c, 0)}" for c in EVER_WORSENING_CATEGORIES),
                transform=ax.transAxes, ha="center", va="top", fontsize=8)
        ax.margins(y=.1)
    axes[0, 0].set_ylabel("Observed ESSDAI total (points)")
    handles = [plt.Line2D([0], [0], color=EVER_WORSENING_COLORS[c], linestyle=EVER_WORSENING_STYLES[c],
                         label=labels[c]) for c in EVER_WORSENING_CATEGORIES]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(.5, .08), fontsize=9)
    fig.suptitle(f"Individual ESSDAI trajectories: ever-observed versus last worsening ≥{k}")
    fig.text(.5, .035, "Markers are intermittent observations; connecting lines do not establish continuous or monotonic change.", ha="center", fontsize=9)
    fig.text(.5, .005, "No longer meeting the threshold does not imply remission; ever and last does not establish persistent worsening.", ha="center", fontsize=9)
    fig.subplots_adjust(left=.06, right=.99, bottom=.36, top=.83, wspace=.10)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_absolute_change_summary(summary, path):
    """Render exactly the published baseline-to-last summary rows."""
    fig, axes = plt.subplots(1, len(ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS), figsize=(12, 7), sharey=True, squeeze=False)
    for ax, k in zip(axes[0], ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS):
        data = summary.loc[summary.threshold_abs.eq(k) & summary.assessment.eq("baseline_to_last") & summary.stratum_type.eq("baseline_state")]
        bottom = np.zeros(len(STATE_ORDER))
        for status, direction in (("improved", "improvement"), ("stable", "stable"), ("worsened", "worsening")):
            part = data.loc[data.direction.eq(direction)].set_index("stratum").reindex(STATE_ORDER)
            heights = part.pct_patients.fillna(0).to_numpy()
            ax.bar(STATE_ORDER, heights, bottom=bottom, color=DELTA_COLORS[status], label=status.capitalize())
            for x, (height, n) in enumerate(zip(heights, part.n_patients_event)):
                if height >= 12:
                    ax.text(x, bottom[x]+height/2, f"{height:.1f}%\n(n={n})", ha="center", va="center", color="white" if status != "stable" else "black", fontsize=9)
            bottom += heights
        denoms = data.groupby("stratum").n_patients_evaluable.first()
        for x, state in enumerate(STATE_ORDER):
            n = denoms.loc[state]
            ax.text(x, 103, f"n={n}" if n else "n=0; not estimable", ha="center", fontsize=9)
        ax.set(title=f"Baseline-to-last change: ±{k} points", xlabel="Baseline ESSDAI state", ylim=(0, 113))
        ax.set_yticks([0, 25, 50, 75, 100])
        cells = []
        for direction in ("improvement", "stable", "worsening"):
            part = data.loc[data.direction.eq(direction)].set_index("stratum").reindex(STATE_ORDER)
            cells.append([f"{r.n_patients_event} ({r.pct_patients:.1f}%)" if r.n_patients_evaluable else "0 (NE)" for r in part.itertuples()])
        table = ax.table(cellText=cells, rowLabels=["Improved", "Stable", "Worsened"],
                         colLabels=STATE_ORDER, cellLoc="center", bbox=(.12, -.50, .88, .30))
        table.auto_set_font_size(False)
        table.set_fontsize(8)
    axes[0, 0].set_ylabel("Evaluable patients (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(.5, .07))
    fig.suptitle("Absolute ESSDAI change from official baseline")
    fig.text(.5, .025, "Colors describe final absolute change; activity-state transitions are a separate analysis.", ha="center", fontsize=9)
    fig.subplots_adjust(left=.07, right=.98, bottom=.41, top=.88, wspace=.18)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_ever_vs_last_worsening(summary, path):
    fig, axes = plt.subplots(1, len(ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS), figsize=(12, 5), sharey=True, squeeze=False)
    strata = ["Overall", *STATE_ORDER]
    x = np.arange(len(strata))
    visible = summary.loc[summary.direction.eq("worsening"), "pct_patients"].dropna()
    peak = visible.max() if len(visible) else 0.
    ymax = min(100., max(10., peak + max(8., .35 * peak)))
    for ax, k in zip(axes[0], ESSDAI_ABSOLUTE_CHANGE_THRESHOLDS):
        data = summary.loc[summary.threshold_abs.eq(k) & summary.direction.eq("worsening")]
        for shift, assessment, label, color in ((-.2, "ever_observed", "Ever observed", "#0072B2"), (.2, "baseline_to_last", "Last assessment", "#D55E00")):
            part = data.loc[data.assessment.eq(assessment)].set_index("stratum").reindex(strata)
            heights = part.pct_patients.fillna(0).to_numpy()
            ax.bar(x+shift, heights, width=.38, label=label, color=color)
            for xx, height, row in zip(x+shift, heights, part.itertuples()):
                if row.n_patients_evaluable:
                    inside = height > .7 * ymax
                    ax.text(xx, height + (-.02 if inside else .02) * ymax,
                            f"{row.pct_patients:.1f}% ({row.n_patients_event}/{row.n_patients_evaluable})",
                            ha="center", va="top" if inside else "bottom", fontsize=8, rotation=90,
                            color="white" if inside else "black")
        ticks = []
        for state in strata:
            n = int(data.loc[data.stratum.eq(state), "n_patients_evaluable"].iloc[0])
            ticks.append(f"{state}\nn={n}" if n else f"{state}\nn=0; NE")
        ax.set(xticks=x, xticklabels=ticks, ylim=(0, ymax), title=f"Worsening ≥{k} points", xlabel="Baseline ESSDAI state")
    axes[0, 0].set_ylabel("Evaluable patients (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(.5, .07))
    fig.suptitle("Observed worsening from official baseline: ever versus last")
    fig.text(.5, .025, "Identical patient denominators; unequal follow-up and visit frequency affect ever-observed proportions.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .18, 1, .93))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_individual_absolute_change_trajectories(df, endpoints, k, path):
    fig, axes = plt.subplots(1, len(STATE_ORDER), figsize=(15, 5), sharey=True, squeeze=False)
    ordered = df.sort_values(["patient_id", "clinical_anchor_date", "clinical_episode_id"], kind="stable")
    groups = {pid: g for pid, g in ordered.groupby("patient_id", sort=False)}
    for ax, state in zip(axes[0], STATE_ORDER):
        subset = endpoints.loc[endpoints.baseline_state.eq(state)]
        for row in subset.itertuples():
            g = groups[row.patient_id]
            g = g.loc[g[ESSDAI].notna() & (g.clinical_episode_id.eq(row.baseline_clinical_episode_id) | g.clinical_anchor_date.gt(row.baseline_date))]
            time = (g.clinical_anchor_date - row.baseline_date).dt.total_seconds() / (365.25*86400)
            ax.plot(time, g[ESSDAI], color=DELTA_COLORS[getattr(row, f"last_status_pm{k}")],
                    alpha=.6 if len(subset) < 30 else .15, linewidth=.8, marker="o", markersize=2)
        for cutoff in (ESSDAI_MODERATE_OR_HIGH_CUTOFF, ESSDAI_HIGH_CUTOFF):
            ax.axhline(cutoff, color="#555555", alpha=.45, linestyle="--", linewidth=.7)
            ax.text(.98, cutoff, f"ESSDAI {cutoff}", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8)
        counts = subset[f"last_status_pm{k}"].value_counts()
        labels = ", ".join(f"{s}: {counts.get(s, 0)}" for s in DELTA_STATUSES)
        followup = f"Median follow-up {subset.followup_years.median():.2f} years" if len(subset) else "Not estimable"
        ax.set(title=f"Baseline {state}: n={len(subset)}\n{followup}", xlabel="Years since official clinical baseline")
        ax.text(.5, -.32, labels, transform=ax.transAxes, ha="center", fontsize=9)
        ax.margins(y=.1)
    axes[0, 0].set_ylabel("Observed ESSDAI total (points)")
    handles = [plt.Line2D([0], [0], color=DELTA_COLORS[s], label=s.capitalize()) for s in DELTA_STATUSES]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(.5, .065))
    fig.suptitle(f"Individual ESSDAI trajectories; final absolute change ±{k} points")
    fig.text(.5, .02, "All evaluable patients shown at observed times. Color indicates final change; paths need not be monotonic.", ha="center", fontsize=9)
    fig.subplots_adjust(left=.06, right=.99, bottom=.32, top=.80, wspace=.08)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _trajectory_axis(ax, df, outcome, fit, model_type, title):
    z = continuous_model_data(df, outcome)
    for _, g in z.groupby("patient_id"):
        g = g.sort_values("time")
        ax.plot(g.time, g.y, color="0.75", alpha=.3, lw=.6)
    ax.scatter(z.time, z.y, s=8, alpha=.25, color="0.5")
    if fit is not None and len(z):
        pred = marginal_predictions(fit, np.linspace(z.time.min(), z.time.max(), 100))
        ax.plot(pred.time, pred.prediction, color="#9c2f45", lw=2, label="Model marginal trajectory")
        ax.fill_between(pred.time, pred.ci95_low, pred.ci95_high, color="#9c2f45", alpha=.2, label="95% CI")
        ax.legend(fontsize=7)
    ax.set(xlabel="Years since clinical baseline", ylabel=title,
           title=f"{title}\nSelected model: {model_type}; {z.patient_id.nunique()} patients; {len(z)} observations")
    if fit is None:
        ax.text(.02, .95, "No valid inferential model; observed data only", transform=ax.transAxes, fontsize=8)


def plot_continuous_trajectory(df, outcome, fit_result, model_type, path, title):
    fig, ax = plt.subplots(figsize=(8, 5))
    _trajectory_axis(ax, df, outcome, fit_result, model_type, title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_km(tte, path, title):
    curve, stats = km_estimate(tte)
    fig, ax = plt.subplots(figsize=(8, 6))
    if len(curve):
        ax.step([0, *curve.time], [1, *curve.survival], where="post")
    events = int(tte.event.sum()) if len(tte) else 0
    if events < MIN_KM_EVENTS:
        title += f"\nOnly {events} observed event{'s' if events != 1 else ''}; descriptive and unstable"
    ax.set(xlabel="Years since clinical baseline", ylabel="Event-free probability", ylim=(0, 1.02), title=title)
    times = [0, 1, 2, 5]
    risk = [int(tte.time_years.ge(t).sum()) if len(tte) else 0 for t in times]
    ax.table(cellText=[times, risk], rowLabels=["Years", "At risk"],
             cellLoc="center", bbox=[0, -.37, 1, .2])
    fig.text(.08, .025, "First-observed-event KM; biological changes are interval censored.\n"
             f"Median: {stats['median_time_to_event']} ({stats['median_time_to_event_status']}). "
             "Small risk sets limit precision.", fontsize=8)
    fig.subplots_adjust(bottom=.34, top=.85)
    fig.savefig(path)
    plt.close(fig)


def save_heatmap(matrix, path, title, fmt=".1f", denominators=None):
    fig, ax = plt.subplots(figsize=(9, 7))
    a = np.asarray(matrix, dtype=float)
    image = ax.imshow(a, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    fig.colorbar(image, ax=ax, label="Percent")
    labels = [DOMAIN_LABELS.get(d, d) for d in matrix.index]
    ax.set(xticks=range(matrix.shape[1]), xticklabels=matrix.columns,
           yticks=range(matrix.shape[0]), yticklabels=labels, title=title)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            text = format(a[i, j], fmt) + "%" if np.isfinite(a[i, j]) else "NA"
            if denominators is not None:
                text += f"\nn={int(denominators.iloc[i, j])}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_domain_forest(models, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    for ax, model, null, label in (
        (axes[0], "OrdinalGEE", 0, "Ordinal log-odds per year"),
        (axes[1], "GEE binomial", 1, "Active/inactive odds ratio per year")):
        ok = models.loc[models.valid_for_inference & models.model.eq(model)]
        ax.axvline(null, color="0.5", ls="--")
        if len(ok):
            ax.errorbar(ok.effect, range(len(ok)),
                        xerr=[ok.effect - ok.ci95_low, ok.ci95_high - ok.effect], fmt="o")
        else:
            ax.text(.5, .5, "No valid models", transform=ax.transAxes, ha="center")
        if model == "GEE binomial":
            ax.set_xscale("log")
        ax.set(yticks=range(len(ok)), yticklabels=ok.domain_label, xlabel=label,
               title=f"{model}: patient-clustered")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
