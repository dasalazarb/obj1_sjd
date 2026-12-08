"""Analysis figures from computed results."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .contracts import DOMAIN_LABELS, DOMAINS, LOG, STEM


def _plot_forest(data, path, title, xlabel, exponential=False):
    use = data.loc[data.valid_for_inference.fillna(False)].copy()
    if "primary_canonical" in use:
        use = use.loc[use.primary_canonical.eq(True)]
    use = use.loc[np.isfinite(use[["estimate", "ci95_low", "ci95_high"]]).all(axis=1)]
    use = use.sort_values(["predictor_family", "predictor_label"], kind="stable")
    fig, ax = plt.subplots(figsize=(9, max(3, .33*len(use)+1.8)))
    if use.empty:
        ax.text(.5, .5, "No associations met support and inference checks", ha="center", va="center", transform=ax.transAxes)
        ax.set_yticks([])
    else:
        labels = []
        for y, row in enumerate(use.itertuples()):
            caution = row.interpretation_status.startswith("exploratory")
            color = "#c67a20" if caution else "#206082"
            ax.plot([row.ci95_low, row.ci95_high], [y, y], color=color, lw=1.6)
            ax.scatter([row.estimate], [y], color=color, marker="o" if caution else "s", s=28)
            counts = "N=" + str(row.n_patients)
            if pd.notna(row.n_events):
                counts += ", events=" + str(int(row.n_events))
            elif row.n_intervals:
                counts += ", intervals=" + str(row.n_intervals)
            labels.append(row.predictor_label + " [" + row.adjustment_status + "; " + counts + "]\n" +
                row.model_used + (" (exploratory/caution)" if caution else ""))
        ax.set_yticks(range(len(use)), labels=labels)
        ax.invert_yaxis()
        if exponential:
            ax.set_xscale("log")
        ax.axvline(1 if exponential else 0, color="gray", ls="--", lw=1)
    ax.set(title=title + "\nCanonical primary representations; associations, not causality", xlabel=xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .01, "q_value_family: family BH; q_value_outcome_wide: separate outcome-wide BH. Display uses support and inference checks.", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, .035, 1, 1))
    fig.savefig(path, bbox_inches="tight", metadata={"Creator": STEM, "CreationDate": None})
    plt.close(fig)


def plot_baseline_forest(data, directory):
    _plot_forest(data, directory/"14_baseline_risk_factor_forest.pdf",
                 "Baseline characteristics and subsequent ESSDAI ≥5",
                 "Hazard ratio (95% CI)", True)


def plot_slope_forest(data, directory):
    _plot_forest(data, directory/"14_essdai_slope_difference_forest.pdf",
                 "Baseline characteristics and subsequent ESSDAI trajectory",
                 "β difference in annual ESSDAI slope (95% CI)")


def plot_timevarying_forest(data, directory):
    _plot_forest(data, directory/"14_timevarying_progression_forest.pdf",
                 "FROM-episode characteristics and subsequent ESSDAI ≥5",
                 "Incidence rate ratio (95% CI), Poisson GEE", True)


def plot_cross_domain_heatmap(data, directory):
    valid = data.loc[data.valid_for_inference.fillna(False)]
    if len(valid) < 4:  # Prespecified display gate, never an inference gate.
        LOG.info("Cross-domain heatmap omitted: fewer than four valid pairs")
        return
    values = valid.assign(source_domain=lambda d: d.predictor.str.removeprefix("domain_"),
                          target_domain=lambda d: d.outcome.str.removeprefix("new_domain_"),
                          log_irr=lambda d: np.log(d.estimate))
    matrix = values.pivot(index="source_domain", columns="target_domain", values="log_irr").reindex(index=DOMAINS, columns=DOMAINS)
    limit = max(float(np.nanmax(np.abs(matrix))), .1)
    fig, ax = plt.subplots(figsize=(10, 9))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#eeeeee")
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(DOMAINS)), [DOMAIN_LABELS[d] for d in DOMAINS], rotation=60, ha="right")
    ax.set_yticks(range(len(DOMAINS)), [DOMAIN_LABELS[d] for d in DOMAINS])
    ax.set(title="Secondary cross-domain associations; gray = unsupported", xlabel="Incident target domain", ylabel="FROM predictor domain")
    fig.colorbar(im, ax=ax, label="log(IRR), patient-clustered Poisson GEE")
    fig.tight_layout()
    fig.savefig(directory/"14_cross_domain_heatmap.pdf", metadata={"CreationDate": None})
    plt.close(fig)
