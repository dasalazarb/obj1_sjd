"""Analysis figures from computed results."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def make_figures(visits: pd.DataFrame, domains: pd.DataFrame, figure_dir: Path) -> None:
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(visits.clinical_visit_number, visits.pct_overlap, marker="o")
    ax.set(xlabel="Clinical visit number", ylabel="Overlap among evaluable (%)")
    fig.tight_layout()
    fig.savefig(figure_dir / "06_overlap_by_clinical_visit_number.pdf")
    plt.close(fig)
    pivot = domains.pivot(
        index="domain", columns="clinical_visit_number", values="pct_active"
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(pivot, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax.set(
        yticks=range(len(pivot)),
        yticklabels=pivot.index,
        xticks=range(len(pivot.columns)),
        xticklabels=pivot.columns,
        xlabel="Clinical visit number",
    )
    fig.colorbar(image, ax=ax, label="Active among evaluable (%)")
    fig.tight_layout()
    fig.savefig(figure_dir / "06_extraglandular_domains_by_clinical_visit_number.pdf")
    plt.close(fig)


def make_glandular_figures(
    baseline: pd.DataFrame, prevalence: pd.DataFrame, burden: pd.DataFrame,
    objective: pd.DataFrame, components: pd.DataFrame, figure_dir: Path,
) -> None:
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    left = np.zeros(len(prevalence))
    for column, label, color in [
        ("n_positive", "Positive", "#2878B5"), ("n_negative", "Negative", "#9DC3E6"),
        ("n_unknown", "Unknown", "#D9D9D9")]:
        ax.barh(prevalence.component, prevalence[column], left=left, label=label, color=color)
        left += prevalence[column].to_numpy()
    ax.invert_yaxis(); ax.set_xlabel("Patients"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(figure_dir / "06_glandular_components_status_baseline.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(burden.n_glandular_manifestations_active, burden.n_patients, color="#2878B5")
    ax.set(xlabel="Active glandular manifestations", ylabel="Patients", xticks=range(6))
    fig.tight_layout(); fig.savefig(figure_dir / "06_glandular_burden_distribution_baseline.pdf"); plt.close(fig)

    forest = objective.replace([np.inf, -np.inf], np.nan)
    fig, ax = plt.subplots(figsize=(7, 5))
    y = np.arange(len(forest))
    finite = forest.prevalence_ratio.notna() & forest.PR_95_CI_lower.notna()
    ax.errorbar(forest.loc[finite, "prevalence_ratio"], y[finite],
                xerr=[forest.loc[finite, "prevalence_ratio"] - forest.loc[finite, "PR_95_CI_lower"],
                      forest.loc[finite, "PR_95_CI_upper"] - forest.loc[finite, "prevalence_ratio"]],
                fmt="o", color="#2878B5")
    ax.axvline(1, color="grey", linestyle="--"); ax.set_yticks(y, objective.domain)
    ax.set_xlabel("Prevalence ratio (95% CI)"); ax.invert_yaxis()
    for i, row in objective.iterrows():
        if np.isinf(row.prevalence_ratio): ax.text(ax.get_xlim()[1], i, "∞", ha="right")
    fig.tight_layout(); fig.savefig(figure_dir / "06_objective_glandular_domain_PR_forest.pdf"); plt.close(fig)

    matrix = components.pivot(index="component", columns="domain", values="prevalence_ratio")
    values = np.log(matrix.replace([np.inf, -np.inf], np.nan))
    fig, ax = plt.subplots(figsize=(11, 4.5)); image = ax.imshow(values, cmap="coolwarm", aspect="auto")
    ax.set(yticks=range(len(values.index)), yticklabels=values.index,
           xticks=range(len(values.columns)), xticklabels=values.columns)
    ax.tick_params(axis="x", rotation=45); fig.colorbar(image, ax=ax, label="log(PR)")
    fig.tight_layout(); fig.savefig(figure_dir / "06_glandular_component_extraglandular_heatmap.pdf"); plt.close(fig)

    complete = baseline.dropna(subset=["n_glandular_manifestations_active", "n_extraglandular_domains_active"])
    fig, ax = plt.subplots(figsize=(7, 4.5)); rng = np.random.default_rng(20261005)
    ax.scatter(complete.n_glandular_manifestations_active.astype(float) + rng.uniform(-.12, .12, len(complete)),
               complete.n_extraglandular_domains_active.astype(float) + rng.uniform(-.12, .12, len(complete)),
               alpha=.5, s=20)
    medians = complete.groupby("n_glandular_manifestations_active")["n_extraglandular_domains_active"].median()
    ax.plot(medians.index, medians.values, "o-", color="#C43C39", label="Median")
    ax.set(xlabel="Active glandular manifestations", ylabel="Active extraglandular domains")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(figure_dir / "06_glandular_vs_extraglandular_burden.pdf"); plt.close(fig)


def make_sensitivity_figures(
    baseline: pd.DataFrame, leave_one_out: pd.DataFrame, figure_dir: Path
) -> None:
    """Plot sensitivity results using the primary burden figure's styling."""
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    outcome = "n_extraglandular_domains_active_no_bio_heme"
    complete = baseline.dropna(
        subset=["n_glandular_manifestations_active", outcome]
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rng = np.random.default_rng(20261005)
    ax.scatter(
        complete.n_glandular_manifestations_active.astype(float)
        + rng.uniform(-0.12, 0.12, len(complete)),
        complete[outcome].astype(float) + rng.uniform(-0.12, 0.12, len(complete)),
        alpha=0.5,
        s=20,
    )
    medians = complete.groupby("n_glandular_manifestations_active")[outcome].median()
    ax.plot(medians.index, medians.values, "o-", color="#C43C39", label="Median")
    ax.set(
        xlabel="Active glandular manifestations",
        ylabel="Active extraglandular domains\n(excluding Biological/Hematologic)",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_dir / "06_glandular_vs_extraglandular_burden_no_bio_heme.pdf")
    plt.close(fig)

    forest = leave_one_out.replace([np.inf, -np.inf], np.nan)
    fig, ax = plt.subplots(figsize=(7, 6))
    y = np.arange(len(forest))
    finite = forest[["exp_beta", "CI_95_lower", "CI_95_upper"]].notna().all(axis=1)
    ax.errorbar(
        forest.loc[finite, "exp_beta"], y[finite],
        xerr=[
            forest.loc[finite, "exp_beta"] - forest.loc[finite, "CI_95_lower"],
            forest.loc[finite, "CI_95_upper"] - forest.loc[finite, "exp_beta"],
        ],
        fmt="o", color="#2878B5",
    )
    labels = ["Primary: exclude none" if x == "NONE" else f"Exclude {x}" for x in forest.excluded_domain]
    ax.axvline(1, color="grey", linestyle="--")
    ax.set(yticks=y, yticklabels=labels, xlabel="Poisson ratio per +1 glandular manifestation (95% CI)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(figure_dir / "06_glandular_burden_leave_one_eg_domain_out_forest.pdf")
    plt.close(fig)
