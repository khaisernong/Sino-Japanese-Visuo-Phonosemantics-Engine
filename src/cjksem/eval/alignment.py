"""Distributional alignment metrics: RSA, MI, kNN overlap, CCA.

All functions accept pre-computed similarity matrices or raw
embedding matrices and return result dicts suitable for logging /
serialisation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.cross_decomposition import CCA as _CCA
from sklearn.neighbors import NearestNeighbors

logger = logging.getLogger(__name__)


# ── Utilities ────────────────────────────────────────────────────────
def cosine_sim_matrix(X: np.ndarray) -> np.ndarray:
    """Return the (N, N) pairwise cosine similarity matrix."""
    dists = squareform(pdist(X, metric="cosine"))
    return 1.0 - dists


def upper_tri_vec(M: np.ndarray) -> np.ndarray:
    """Vectorise the strict upper triangle of a square matrix."""
    idx = np.triu_indices_from(M, k=1)
    return M[idx]


# ── RSA ──────────────────────────────────────────────────────────────
def rsa_spearman(
    sim_A: np.ndarray,
    sim_B: np.ndarray,
) -> dict:
    """Representational Similarity Analysis via Spearman ρ.

    Parameters
    ----------
    sim_A, sim_B : (N, N) similarity matrices.

    Returns
    -------
    dict with ``rho`` and ``p_value``.
    """
    a = upper_tri_vec(sim_A)
    b = upper_tri_vec(sim_B)
    rho, pval = spearmanr(a, b)
    return {"rho": float(rho), "p_value": float(pval)}


# ── Mutual Information ───────────────────────────────────────────────
def discretize_equal_width(a: np.ndarray, bins: int = 20) -> np.ndarray:
    """Bin a 1-D array into *bins* equal-width categories."""
    mn, mx = a.min(), a.max()
    if mx - mn < 1e-12:
        return np.zeros_like(a, dtype=int)
    edges = np.linspace(mn, mx, bins + 1)
    return np.digitize(a, edges[:-1]) - 1


def mutual_information_discrete(x: np.ndarray, y: np.ndarray) -> float:
    """I(X; Y) for discrete integer labels via the empirical joint."""
    from collections import Counter

    n = len(x)
    if n == 0:
        return 0.0
    joint = Counter(zip(x, y))
    px = Counter(x)
    py = Counter(y)
    mi = 0.0
    for (xi, yi), c_xy in joint.items():
        p_xy = c_xy / n
        p_x = px[xi] / n
        p_y = py[yi] / n
        if p_xy > 0 and p_x > 0 and p_y > 0:
            mi += p_xy * np.log(p_xy / (p_x * p_y))
    return float(mi)


def mi_from_sim_matrices(
    sim_A: np.ndarray,
    sim_B: np.ndarray,
    bins: int = 20,
) -> float:
    """Compute MI between the upper-triangle similarity vectors."""
    a = upper_tri_vec(sim_A)
    b = upper_tri_vec(sim_B)
    return mutual_information_discrete(discretize_equal_width(a, bins), discretize_equal_width(b, bins))


# ── kNN overlap ──────────────────────────────────────────────────────
def knn_overlap(X: np.ndarray, Y: np.ndarray, k: int = 10) -> float:
    """Mean |kNN_X(i) ∩ kNN_Y(i)| / k over all items.

    Parameters
    ----------
    X, Y : (N, d) embedding matrices.
    k : neighbourhood size.
    """
    nn_x = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X)
    nn_y = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(Y)
    _, idx_x = nn_x.kneighbors(X)
    _, idx_y = nn_y.kneighbors(Y)
    # exclude self (index 0)
    idx_x = idx_x[:, 1:]
    idx_y = idx_y[:, 1:]

    overlaps = np.array([
        len(set(idx_x[i]) & set(idx_y[i])) / k
        for i in range(len(X))
    ])
    return float(overlaps.mean())


def radical_conditioned_knn_overlap(
    items: "pd.DataFrame",
    X: np.ndarray,
    Y: np.ndarray,
    radical_col: str = "radical_index",
    k: int = 10,
) -> "pd.DataFrame":
    """Per-radical kNN overlap statistics.

    Returns a DataFrame with columns: radical, overlap_within,
    overlap_global, delta, n_items.
    """
    import pandas as pd

    global_overlap = knn_overlap(X, Y, k=k)

    nn_y = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(Y)
    _, idx_y = nn_y.kneighbors(Y)
    idx_y = idx_y[:, 1:]

    nn_x = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X)
    _, idx_x = nn_x.kneighbors(X)
    idx_x = idx_x[:, 1:]

    rad_col = items[radical_col].values
    unique_rads = np.unique(rad_col)
    rows: list[dict] = []

    for r in unique_rads:
        mask = rad_col == r
        idxs = np.where(mask)[0]
        if len(idxs) < 2:
            continue
        overlap_vals = [
            len(set(idx_x[i]) & set(idx_y[i])) / k for i in idxs
        ]
        rows.append({
            "radical": r,
            "overlap_within": float(np.mean(overlap_vals)),
            "overlap_global": global_overlap,
            "delta": float(np.mean(overlap_vals)) - global_overlap,
            "n_items": len(idxs),
        })

    return pd.DataFrame(rows)


# ── CCA ──────────────────────────────────────────────────────────────
def cca_correlations(
    X: np.ndarray,
    Y: np.ndarray,
    n_components: int = 5,
) -> dict:
    """Canonical Correlation Analysis between two embedding matrices.

    Returns the first *n_components* canonical correlations.
    """
    n_components = min(n_components, X.shape[1], Y.shape[1], X.shape[0])
    cca = _CCA(n_components=n_components, max_iter=1000)
    X_c, Y_c = cca.fit_transform(X, Y)
    corrs = [float(np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1]) for i in range(n_components)]
    return {"canonical_correlations": corrs, "n_components": n_components}


# ── Retrieval metrics ────────────────────────────────────────────────
def recall_at_k(
    query_vecs: np.ndarray,
    key_vecs: np.ndarray,
    true_indices: np.ndarray,
    k: int = 10,
) -> float:
    """Recall@K for nearest-neighbour retrieval.

    Parameters
    ----------
    query_vecs : (N, d) query embeddings.
    key_vecs   : (M, d) key embeddings.
    true_indices : (N,) integer index into key_vecs of the correct match.
    k : top-K.
    """
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(key_vecs)
    _, indices = nn.kneighbors(query_vecs)
    hits = sum(1 for i, ti in enumerate(true_indices) if ti in indices[i])
    return hits / len(true_indices)


def mrr(
    query_vecs: np.ndarray,
    key_vecs: np.ndarray,
    true_indices: np.ndarray,
) -> float:
    """Mean Reciprocal Rank."""
    from scipy.spatial.distance import cdist

    dists = cdist(query_vecs, key_vecs, metric="cosine")
    rr_sum = 0.0
    for i, ti in enumerate(true_indices):
        ranks = np.argsort(dists[i])
        rank_pos = np.where(ranks == ti)[0]
        if len(rank_pos) > 0:
            rr_sum += 1.0 / (rank_pos[0] + 1)
    return rr_sum / len(true_indices)
