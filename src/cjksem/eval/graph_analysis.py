"""Bipartite / tripartite graph construction for community analysis.

ZH: radicals ↔ characters ↔ semantic clusters
JA: radicals/components ↔ kanji ↔ compound words ↔ semantics
"""

from __future__ import annotations

import logging

import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_radical_character_graph(
    df: pd.DataFrame,
    *,
    char_col: str = "character",
    radical_col: str = "radical_index",
) -> nx.Graph:
    """Build a bipartite graph: radical nodes ↔ character nodes."""
    G = nx.Graph()
    for _, row in df.iterrows():
        char = row[char_col]
        rad = row[radical_col]
        if pd.isna(rad):
            continue
        rad_node = f"R:{int(rad)}"
        G.add_node(rad_node, bipartite=0, kind="radical")
        G.add_node(char, bipartite=1, kind="character")
        G.add_edge(rad_node, char)
    logger.info("Radical–character graph: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())
    return G


def build_tripartite_graph(
    df: pd.DataFrame,
    cluster_labels: np.ndarray,
    *,
    char_col: str = "character",
    radical_col: str = "radical_index",
) -> nx.Graph:
    """Build radical ↔ character ↔ semantic-cluster tripartite graph."""
    G = build_radical_character_graph(df, char_col=char_col, radical_col=radical_col)
    for i, (_, row) in enumerate(df.iterrows()):
        char = row[char_col]
        cl = int(cluster_labels[i])
        cl_node = f"CL:{cl}"
        if not G.has_node(cl_node):
            G.add_node(cl_node, kind="cluster")
        if G.has_node(char):
            G.add_edge(char, cl_node)
    logger.info("Tripartite graph: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())
    return G


def detect_communities(G: nx.Graph) -> dict[int, list]:
    """Detect communities using the Louvain method (if available) or greedy modularity."""
    try:
        communities = nx.community.louvain_communities(G, seed=42)
    except AttributeError:
        communities = list(nx.community.greedy_modularity_communities(G))
    return {i: list(c) for i, c in enumerate(communities)}


def community_semantic_alignment(
    communities: dict[int, list],
    cluster_labels: np.ndarray,
    df: pd.DataFrame,
    *,
    char_col: str = "character",
) -> float:
    """Compute NMI between graph communities and semantic clusters.

    Returns Normalised Mutual Information ∈ [0, 1].
    """
    from sklearn.metrics import normalized_mutual_info_score

    char_to_cluster = dict(zip(df[char_col], cluster_labels))
    comm_labels: list[int] = []
    sem_labels: list[int] = []
    for comm_id, members in communities.items():
        for m in members:
            if m in char_to_cluster:
                comm_labels.append(comm_id)
                sem_labels.append(int(char_to_cluster[m]))
    if not comm_labels:
        return 0.0
    return float(normalized_mutual_info_score(sem_labels, comm_labels))
