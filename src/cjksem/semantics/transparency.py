"""Semantic transparency functional τ(c).

Multiple operationalisations:
  - τ_ratings    : rating-based (Likert scores)
  - τ_embedding  : cosine similarity to radical-family prototype
  - τ_neighbor   : semantic consistency within radical neighbourhood
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine as cos_dist

logger = logging.getLogger(__name__)


def transparency_ratings(
    df: pd.DataFrame,
    *,
    rating_col: str = "transparency_rating",
    min_score: float = 1.0,
    max_score: float = 5.0,
) -> pd.Series:
    """Normalise Likert-scale transparency ratings to [0, 1]."""
    raw = pd.to_numeric(df[rating_col], errors="coerce")
    return (raw - min_score) / (max_score - min_score)


def transparency_embedding(
    sem_vectors: np.ndarray,
    radical_ids: np.ndarray,
    *,
    agg: str = "mean",
) -> np.ndarray:
    """Compute τ_embedding for each item: cosine similarity to radical-family prototype.

    Parameters
    ----------
    sem_vectors : (N, d) semantic vectors
    radical_ids : (N,) integer radical IDs

    Returns
    -------
    (N,) array of transparency scores in [-1, 1].
    """
    unique_rads = np.unique(radical_ids)
    prototypes: dict[int, np.ndarray] = {}
    for r in unique_rads:
        mask = radical_ids == r
        if agg == "mean":
            prototypes[r] = sem_vectors[mask].mean(axis=0)
        else:
            prototypes[r] = np.median(sem_vectors[mask], axis=0)

    scores = np.zeros(len(sem_vectors), dtype=np.float32)
    for i in range(len(sem_vectors)):
        proto = prototypes.get(radical_ids[i])
        if proto is not None:
            d = cos_dist(sem_vectors[i], proto)
            scores[i] = 1.0 - d  # cosine similarity
    return scores


def transparency_neighbor_consistency(
    sem_vectors: np.ndarray,
    radical_ids: np.ndarray,
    *,
    k: int = 10,
) -> np.ndarray:
    """τ_neighbor: fraction of k-nearest semantic neighbours that share the same radical.

    Parameters
    ----------
    sem_vectors : (N, d)
    radical_ids : (N,)
    k : neighbourhood size

    Returns
    -------
    (N,) array of consistency scores in [0, 1].
    """
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(sem_vectors)
    _, indices = nn.kneighbors(sem_vectors)
    # indices[:, 0] is the item itself
    neighbor_ids = indices[:, 1:]

    scores = np.zeros(len(sem_vectors), dtype=np.float32)
    for i in range(len(sem_vectors)):
        same_rad = sum(
            1 for j in neighbor_ids[i] if radical_ids[j] == radical_ids[i]
        )
        scores[i] = same_rad / k
    return scores


def compute_all_transparency(
    df: pd.DataFrame,
    sem_vectors: np.ndarray,
    *,
    radical_col: str = "radical_index",
    rating_col: str | None = "transparency_rating",
    k: int = 10,
) -> pd.DataFrame:
    """Add all transparency columns to *df*.

    Returns a copy with columns: ``tau_rating``, ``tau_embedding``,
    ``tau_neighbor``.
    """
    df = df.copy()
    rad = df[radical_col].to_numpy()

    if rating_col and rating_col in df.columns:
        df["tau_rating"] = transparency_ratings(df, rating_col=rating_col).values
    else:
        df["tau_rating"] = np.nan

    df["tau_embedding"] = transparency_embedding(sem_vectors, rad)
    df["tau_neighbor"] = transparency_neighbor_consistency(sem_vectors, rad, k=k)
    return df
