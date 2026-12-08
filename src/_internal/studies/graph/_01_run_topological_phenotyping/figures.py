"""Analysis figures from computed results."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import networkx as nx


COLORS = ["#2E5A87", "#C1666B", "#5B8C5A", "#B08B4F", "#6C6C8C",
          "#7A5C8E", "#3C8DAD", "#C77C3B"]


def _save(fig, path: Path) -> None:
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def make_figures(embedding: np.ndarray, membership: pd.DataFrame, nerve: nx.Graph,
                 nodes: dict, node_to_community: dict[str, int], stability: np.ndarray,
                 stable_threshold: float,
                 longitudinal: pd.DataFrame, models: pd.DataFrame, plotted: list[str],
                 t4: dict, figure_dir: Path) -> None:
    hard = membership.hard_community.to_numpy(dtype=float, na_value=np.nan)
    unambiguous = membership.mapper_covered.to_numpy() & ~membership.community_membership_tie.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].scatter(embedding[~unambiguous, 0], embedding[~unambiguous, 1], c="#BBBBBB", s=20, label="not covered / ambiguous")
    for community in sorted(set(node_to_community.values())):
        mask = unambiguous & (hard == community)
        axes[0].scatter(embedding[mask, 0], embedding[mask, 1], s=24, color=COLORS[community % len(COLORS)], label=f"community {community}")
    axes[0].set(xlabel="PC1", ylabel="PC2", title="A · Baseline patient embedding"); axes[0].legend(frameon=False, fontsize=8)
    centers = {node: embedding[list(members), :2].mean(axis=0) for node, members in nodes.items()}
    for node, other, attrs in nerve.edges(data=True):
        axes[1].plot(*zip(centers[node], centers[other]), color="#999999", lw=.5 + 4 * attrs["jaccard"], zorder=1)
    for node, center in centers.items():
        community = node_to_community[node]
        axes[1].scatter(*center, s=30 + 7 * len(nodes[node]), color=COLORS[community % len(COLORS)], edgecolor="white", zorder=2)
    axes[1].set(xlabel="PC1", ylabel="PC2", title=f"B · Mapper nerve ({len(nodes)} retained nodes)")
    components = nx.number_connected_components(nerve) if len(nerve) else 0
    fig.suptitle("Multimodal baseline patient representation and Mapper communities\n"
                 f"{components} connected component{'s' if components != 1 else ''} · "
                 f"{len(stability)} candidate communities", fontweight="bold")
    _save(fig, figure_dir / "01_graph_embedding_mapper.png")

    fig, ax = plt.subplots(figsize=(6, 4)); x = np.arange(len(stability))
    ax.bar(x, stability, color=[COLORS[i % len(COLORS)] for i in x]); ax.axhline(stable_threshold, color="#333", ls="--")
    for index, value in enumerate(stability):
        status = "stable" if value >= stable_threshold else "provisional"
        ax.text(index, min(value + .035, .97), status, ha="center", va="bottom", fontsize=9)
    ax.set(xticks=x, xticklabels=[f"community {i}" for i in x], ylim=(0, 1), ylabel="Bootstrap stability", title="Mapper community stability (Jaccard matching)")
    _save(fig, figure_dir / "02_graph_community_stability.png")

    pi_cols = [column for column in membership if column.startswith("pi_community_")]
    shown = membership.loc[membership.mapper_covered & ~membership.community_membership_tie].copy()
    order = shown.sort_values(["hard_community", "max_community_membership"], ascending=[True, False]).index
    fig, ax = plt.subplots(figsize=(8, max(2.8, .45 * len(pi_cols))))
    if pi_cols and len(order):
        im = ax.imshow(membership.loc[order, pi_cols].to_numpy().T, aspect="auto", cmap="viridis", vmin=0, vmax=1); fig.colorbar(im, ax=ax, label="π community")
    ax.set(yticks=np.arange(len(pi_cols)), yticklabels=pi_cols,
           xlabel="Unambiguous covered patients (ordered)",
           title=f"Soft Mapper community membership\nN unambiguous = {len(shown)} / "
                 f"N Mapper-covered = {int(membership.mapper_covered.sum())}")
    _save(fig, figure_dir / "03_graph_soft_membership.png")

    fig, axes = plt.subplots(1, max(1, len(plotted)), figsize=(4.7 * max(1, len(plotted)), 4), squeeze=False)
    if not plotted: axes[0, 0].text(.5, .5, "No longitudinal outcome was estimable", ha="center", va="center"); axes[0, 0].set_axis_off()
    for ax, outcome in zip(axes[0], plotted):
        data = longitudinal[["hard_community", "time", outcome]].copy(); data[outcome] = pd.to_numeric(data[outcome], errors="coerce"); data = data.dropna(); data["time_bin"] = data.time.round(1)
        for community, group in data.groupby("hard_community"):
            summary = group.groupby("time_bin")[outcome].agg(["mean", "sem"]); color = COLORS[int(community) % len(COLORS)]
            ax.plot(summary.index, summary["mean"], "-o", ms=3, color=color, label=f"community {int(community)}"); ax.fill_between(summary.index.to_numpy(float), (summary["mean"]-summary["sem"].fillna(0)).to_numpy(float), (summary["mean"]+summary["sem"].fillna(0)).to_numpy(float), alpha=.15, color=color)
        row = models.loc[models.outcome.eq(outcome)].iloc[0]; ax.set(xlabel="Years since clinical baseline", ylabel=outcome, title=f"{outcome}\ncommunity×time p={row.interaction_p_value:.3g}, q={row.interaction_q_value:.3g}"); ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Longitudinal outcomes after baseline community assignment", fontweight="bold"); _save(fig, figure_dir / "05_graph_community_trajectories.png")

    if t4.get("status") == "completed":
        diagram, null = t4["diagram"], t4["null"]; finite = diagram[np.isfinite(diagram).all(axis=1)] if len(diagram) else diagram
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
        if len(finite): axes[0].scatter(finite[:, 0], finite[:, 1], color=COLORS[0]); limit=max(float(finite.max()), 1e-6)
        else: limit=1.0
        axes[0].plot([0, limit], [0, limit], "--", color="#999"); axes[0].set(xlabel="Birth", ylabel="Death", title="H1 persistence diagram")
        axes[1].hist(null, bins=30, color="#BBBBBB"); axes[1].axvline(t4["total_h1_persistence"], color=COLORS[1], lw=2); axes[1].set(xlabel="Total H1 persistence under column permutation", ylabel="Frequency", title=f"Observed={t4['total_h1_persistence']:.3g}; p={t4['permutation_p_value']:.3g}")
        fig.suptitle("Topological sensitivity analysis", fontweight="bold"); _save(fig, figure_dir / "06_graph_persistent_homology.png")
