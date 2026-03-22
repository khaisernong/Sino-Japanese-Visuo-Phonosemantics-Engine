"""Plotting functions for the Sino-Japanese Visuo-Phonosemantics Engine.

Includes:
  - Japanese (V, P, I) simplex triangle
  - RSA heatmaps (similarity matrix pair + scatter)
  - Violin plots for grouped semantic similarities
  - Graph community layouts
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

# ── Simplex (V, P, I) plotting ───────────────────────────────────────
# Triangle vertices for barycentric → 2-D mapping
_V_VERTEX = np.array([0.5, math.sqrt(3) / 2])
_P_VERTEX = np.array([0.0, 0.0])
_I_VERTEX = np.array([1.0, 0.0])

_SCRIPT_COLORS = {
    "kanji": "#d62728",
    "hiragana": "#2ca02c",
    "katakana": "#1f77b4",
    "mixed": "#9467bd",
    "other": "#7f7f7f",
}


def barycentric_to_xy(V: float, P: float, I: float) -> tuple[float, float]:
    """Map simplex coordinates (V, P, I) to 2-D triangle coordinates."""
    pt = V * _V_VERTEX + P * _P_VERTEX + I * _I_VERTEX
    return float(pt[0]), float(pt[1])


def plot_simplex(
    df: "pd.DataFrame",
    cols: tuple[str, str, str] = ("V", "P", "I"),
    label_col: str = "script",
    *,
    title: str = "Japanese Script-Choice Simplex (V, P, I)",
    out_path: str | Path | None = None,
    figsize: tuple[float, float] = (8, 7),
) -> plt.Figure:
    """Plot items on a (V, P, I) simplex triangle, coloured by script class.

    Parameters
    ----------
    df : DataFrame with columns for V, P, I and a label column.
    cols : names of the three simplex-coordinate columns.
    label_col : column used for colouring and legend.
    """
    import pandas as pd

    fig, ax = plt.subplots(figsize=figsize)

    # Draw triangle border
    tri = plt.Polygon(
        [_V_VERTEX, _P_VERTEX, _I_VERTEX],
        fill=False,
        edgecolor="black",
        linewidth=1.5,
    )
    ax.add_patch(tri)

    # Vertex labels
    offset = 0.04
    ax.text(_V_VERTEX[0], _V_VERTEX[1] + offset, "V (visuo)", ha="center", fontsize=11, weight="bold")
    ax.text(_P_VERTEX[0] - offset, _P_VERTEX[1] - offset, "P (phono)", ha="center", fontsize=11, weight="bold")
    ax.text(_I_VERTEX[0] + offset, _I_VERTEX[1] - offset, "I (index)", ha="center", fontsize=11, weight="bold")

    # Plot points
    groups = df.groupby(label_col) if label_col in df.columns else [(None, df)]
    for label, grp in groups:
        xs, ys = [], []
        for _, row in grp.iterrows():
            x, y = barycentric_to_xy(row[cols[0]], row[cols[1]], row[cols[2]])
            xs.append(x)
            ys.append(y)
        color = _SCRIPT_COLORS.get(str(label), "#333333")
        ax.scatter(xs, ys, c=color, s=30, alpha=0.7, label=str(label), edgecolors="white", linewidth=0.3)

    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.15, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=13)
    ax.legend(loc="lower center", ncol=4, frameon=False, fontsize=9)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        logger.info("Simplex plot saved to %s", out_path)
    return fig


# ── RSA heatmaps ─────────────────────────────────────────────────────
def plot_rsa_heatmaps(
    sim_A: np.ndarray,
    sim_B: np.ndarray,
    *,
    label_A: str = "Phonetic similarity",
    label_B: str = "Semantic similarity",
    rho: float | None = None,
    out_path: str | Path | None = None,
    figsize: tuple[float, float] = (14, 5),
) -> plt.Figure:
    """Side-by-side similarity-matrix heatmaps + scatter of upper-tri values."""
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    im0 = axes[0].imshow(sim_A, cmap="viridis", aspect="auto")
    axes[0].set_title(label_A)
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(sim_B, cmap="viridis", aspect="auto")
    axes[1].set_title(label_B)
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    idx = np.triu_indices_from(sim_A, k=1)
    a_vec = sim_A[idx]
    b_vec = sim_B[idx]

    # Subsample for plotting if too many points
    max_pts = 10_000
    if len(a_vec) > max_pts:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(a_vec), max_pts, replace=False)
        a_vec, b_vec = a_vec[sel], b_vec[sel]

    axes[2].scatter(a_vec, b_vec, alpha=0.15, s=2, c="#1f77b4")
    axes[2].set_xlabel(label_A)
    axes[2].set_ylabel(label_B)
    title = "RSA scatter"
    if rho is not None:
        title += f" (ρ = {rho:.3f})"
    axes[2].set_title(title)

    fig.tight_layout()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        logger.info("RSA heatmap saved to %s", out_path)
    return fig


# ── Violin plots (e.g. rhyme-book-style grouped similarities) ────────
def plot_violin(
    data: dict[str, np.ndarray],
    *,
    ylabel: str = "Semantic similarity",
    title: str = "Grouped semantic similarity",
    out_path: str | Path | None = None,
    figsize: tuple[float, float] = (10, 5),
) -> plt.Figure:
    """Violin plot for grouped distributions.

    Parameters
    ----------
    data : mapping from group label to 1-D array of values.
    """
    fig, ax = plt.subplots(figsize=figsize)
    labels = list(data.keys())
    values = [data[k] for k in labels]
    parts = ax.violinplot(values, showmeans=True, showmedians=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


# ── Graph community layout ───────────────────────────────────────────
def plot_graph_communities(
    G: "nx.Graph",
    communities: dict[str, list] | None = None,
    *,
    title: str = "Graph communities",
    out_path: str | Path | None = None,
    figsize: tuple[float, float] = (10, 10),
) -> plt.Figure:
    """Draw a graph with community-coloured nodes using spring layout."""
    import networkx as nx

    fig, ax = plt.subplots(figsize=figsize)
    pos = nx.spring_layout(G, seed=42)

    if communities:
        colour_map = {}
        cmap = plt.cm.tab20
        for idx, (_, members) in enumerate(communities.items()):
            for m in members:
                colour_map[m] = cmap(idx / max(len(communities), 1))
        colours = [colour_map.get(n, "#cccccc") for n in G.nodes()]
    else:
        colours = "#1f77b4"

    nx.draw_networkx(
        G, pos, ax=ax, node_color=colours, node_size=30,
        with_labels=False, edge_color="#cccccc", width=0.3,
    )
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig
