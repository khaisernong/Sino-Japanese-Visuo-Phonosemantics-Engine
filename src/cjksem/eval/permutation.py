"""Permutation testing and multiple-comparison correction.

Provides permutation-based null distributions for all alignment
metrics, plus Bonferroni and Benjamini–Hochberg FDR corrections.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.stats import spearmanr

from cjksem.eval.alignment import (
    cosine_sim_matrix,
    discretize_equal_width,
    knn_overlap,
    mi_from_sim_matrices,
    mutual_information_discrete,
    upper_tri_vec,
)

logger = logging.getLogger(__name__)


def _shuffle_rows(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return a copy with rows randomly permuted."""
    idx = rng.permutation(len(X))
    return X[idx]


# ── RSA permutation test ─────────────────────────────────────────────
def rsa_perm_test(
    sim_A: np.ndarray,
    sim_B: np.ndarray,
    *,
    n_perm: int = 1000,
    seed: int = 0,
) -> dict:
    """RSA Spearman ρ with permutation null distribution.

    Shuffles the rows/columns of *sim_B* to build a null.
    """
    a = upper_tri_vec(sim_A)
    b = upper_tri_vec(sim_B)
    rho_obs, _ = spearmanr(a, b)

    rng = np.random.default_rng(seed)
    null_rhos = np.empty(n_perm)
    n = sim_B.shape[0]
    for p in range(n_perm):
        idx = rng.permutation(n)
        sim_shuf = sim_B[np.ix_(idx, idx)]
        b_shuf = upper_tri_vec(sim_shuf)
        null_rhos[p], _ = spearmanr(a, b_shuf)

    p_value = float((null_rhos >= rho_obs).sum() + 1) / (n_perm + 1)
    return {
        "rho_obs": float(rho_obs),
        "rho_null_mean": float(null_rhos.mean()),
        "rho_null_std": float(null_rhos.std()),
        "p_value": p_value,
        "z_score": float((rho_obs - null_rhos.mean()) / (null_rhos.std() + 1e-12)),
        "null_dist": null_rhos,
    }


# ── MI permutation test ──────────────────────────────────────────────
def mi_perm_test(
    sim_A: np.ndarray,
    sim_B: np.ndarray,
    *,
    bins: int = 20,
    n_perm: int = 1000,
    seed: int = 0,
) -> dict:
    """Binned mutual information with permutation null.

    Parameters
    ----------
    sim_A, sim_B : (N, N) similarity matrices.
    """
    a_vec = upper_tri_vec(sim_A)
    b_vec = upper_tri_vec(sim_B)
    a_disc = discretize_equal_width(a_vec, bins)
    b_disc = discretize_equal_width(b_vec, bins)
    mi_obs = mutual_information_discrete(a_disc, b_disc)

    rng = np.random.default_rng(seed)
    null_mis = np.empty(n_perm)
    for p in range(n_perm):
        b_shuf = rng.permutation(b_disc)
        null_mis[p] = mutual_information_discrete(a_disc, b_shuf)

    p_value = float((null_mis >= mi_obs).sum() + 1) / (n_perm + 1)
    return {
        "mi_obs": float(mi_obs),
        "mi_null_mean": float(null_mis.mean()),
        "p_value": p_value,
        "z_score": float((mi_obs - null_mis.mean()) / (null_mis.std() + 1e-12)),
        "null_dist": null_mis,
    }


# ── kNN overlap permutation ──────────────────────────────────────────
def knn_overlap_perm_test(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    k: int = 10,
    n_perm: int = 1000,
    seed: int = 0,
) -> dict:
    """kNN overlap with permutation null (shuffle Y rows)."""
    obs = knn_overlap(X, Y, k=k)
    rng = np.random.default_rng(seed)
    null_vals = np.empty(n_perm)
    for p in range(n_perm):
        Y_shuf = _shuffle_rows(Y, rng)
        null_vals[p] = knn_overlap(X, Y_shuf, k=k)

    p_value = float((null_vals >= obs).sum() + 1) / (n_perm + 1)
    return {
        "overlap_obs": float(obs),
        "overlap_null_mean": float(null_vals.mean()),
        "p_value": p_value,
        "z_score": float((obs - null_vals.mean()) / (null_vals.std() + 1e-12)),
        "null_dist": null_vals,
    }


# ── Multiple comparison corrections ──────────────────────────────────
def bonferroni(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Bonferroni-corrected significance flags (True = significant)."""
    threshold = alpha / len(p_values)
    return p_values <= threshold


def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Benjamini–Hochberg FDR-corrected significance flags."""
    m = len(p_values)
    sorted_idx = np.argsort(p_values)
    sorted_p = p_values[sorted_idx]
    thresholds = alpha * np.arange(1, m + 1) / m
    sig = np.zeros(m, dtype=bool)
    # Find the largest k where p_(k) <= k * α / m
    last_sig = -1
    for k in range(m):
        if sorted_p[k] <= thresholds[k]:
            last_sig = k
    if last_sig >= 0:
        sig[sorted_idx[: last_sig + 1]] = True
    return sig


def correct_p_values(
    p_values: np.ndarray,
    method: str = "bh-fdr",
    alpha: float = 0.05,
) -> np.ndarray:
    """Dispatch to the configured correction method."""
    if method == "bonferroni":
        return bonferroni(p_values, alpha)
    elif method in ("bh-fdr", "bh_fdr", "benjamini-hochberg"):
        return benjamini_hochberg(p_values, alpha)
    else:
        raise ValueError(f"Unknown correction method: {method!r}")
