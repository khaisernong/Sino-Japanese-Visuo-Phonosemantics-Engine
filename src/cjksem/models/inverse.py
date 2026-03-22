"""Inverse (decoding) models.

(1) ZH inverse visuosemantic — given y, infer r/p/g or rank candidates
(2) ZH inverse phonosemantic — given semantic target s*, infer π
(3) JA inverse spelling — given (m, π, ι*), infer (g, σ)

Two approaches implemented:
  C) Bayesian: posterior(c|y) ∝ likelihood(y|c) × prior(c)
  D) Regularised argmin: ĉ = argmin [ L_sem + λ₁ R_legal + λ₂ R_lex + λ₃ R_script ]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine as cos_dist

logger = logging.getLogger(__name__)


# ── Regularisers ─────────────────────────────────────────────────────
# IDS operators that produce valid structures
_VALID_IDS_OPS = set("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻")


def legality_penalty_zh(
    decomposition: str,
    radical: str,
    position: str,
) -> float:
    """Penalise illegal or implausible Chinese character structures.

    Returns a penalty ≥ 0 (0 = fully legal).
    """
    penalty = 0.0
    # No decomposition → suspect
    if not decomposition:
        penalty += 1.0
    else:
        # Check for valid IDS operator at root
        if decomposition[0] not in _VALID_IDS_OPS:
            penalty += 0.5

    # Missing radical
    if not radical:
        penalty += 0.5

    # Position sanity (must be one of known positions)
    valid_positions = {"left", "right", "top", "bottom", "enclosing", "enclosed", ""}
    if position not in valid_positions:
        penalty += 0.3

    return penalty


def script_prior_ja(
    script: str,
    stratum: str = "native",
) -> float:
    """Japanese script-choice convention prior.

    Returns a log-probability bonus (higher = more conventional).
    """
    priors = {
        ("katakana", "loanword"): 0.0,
        ("katakana", "ideophone"): -0.3,
        ("hiragana", "native"): 0.0,
        ("hiragana", "ideophone"): -0.1,
        ("kanji", "sino-japanese"): 0.0,
        ("kanji", "native"): -0.2,
        ("mixed", "native"): -0.1,
    }
    return priors.get((script, stratum), -0.5)


# ── Bayesian decoder ─────────────────────────────────────────────────
@dataclass
class DecoderResult:
    """Ranked decoder output."""

    candidates: pd.DataFrame  # columns: score, cos_sim, log_freq, penalty, ...
    top_k: int


def bayesian_decode(
    candidates: pd.DataFrame,
    s_target: np.ndarray,
    sem_matrix: np.ndarray,
    *,
    freq: np.ndarray | None = None,
    beta: float = 5.0,
    topk: int = 25,
) -> DecoderResult:
    """Bayesian inverse decoding.

    posterior(c|y) ∝ exp(β × cos(s(c), s*)) × f(c)

    Parameters
    ----------
    candidates : DataFrame of candidate items.
    s_target   : (d,) target semantic vector.
    sem_matrix : (N, d) semantic vectors for candidates.
    freq       : (N,) frequency prior (raw counts or probabilities).
    beta       : temperature for likelihood sharpness.
    topk       : number of top candidates to return.
    """
    cos_sims = np.array([
        1.0 - cos_dist(sem_matrix[i], s_target)
        for i in range(len(sem_matrix))
    ])
    log_likelihood = beta * cos_sims

    if freq is not None:
        log_prior = np.log(freq + 1e-12)
    else:
        log_prior = np.zeros(len(candidates))

    log_posterior = log_likelihood + log_prior
    # Normalise
    log_posterior -= log_posterior.max()

    df = candidates.copy()
    df["cos_sim"] = cos_sims
    df["log_likelihood"] = log_likelihood
    df["log_prior"] = log_prior
    df["log_posterior"] = log_posterior
    df["posterior"] = np.exp(log_posterior) / np.exp(log_posterior).sum()
    df = df.sort_values("posterior", ascending=False).head(topk).reset_index(drop=True)
    return DecoderResult(candidates=df, top_k=topk)


# ── Regularised argmin decoder ────────────────────────────────────────
def decode_candidate(
    candidates: pd.DataFrame,
    s_target: np.ndarray,
    sem_matrix: np.ndarray,
    *,
    freq: np.ndarray | None = None,
    legality_penalty: np.ndarray | None = None,
    script_penalty: np.ndarray | None = None,
    alpha: float = 0.25,
    lam: float = 1.0,
    lam_script: float = 0.5,
    topk: int = 25,
) -> DecoderResult:
    """Regularised inverse decoder.

    score(c) = cos(s(c), s*) + α log f(c) − λ legal_penalty(c) − λ_s script_penalty(c)

    Higher score = better candidate.
    """
    cos_sims = np.array([
        1.0 - cos_dist(sem_matrix[i], s_target)
        for i in range(len(sem_matrix))
    ])

    score = cos_sims.copy()

    if freq is not None:
        score += alpha * np.log(freq + 1e-12)

    if legality_penalty is not None:
        score -= lam * legality_penalty

    if script_penalty is not None:
        score -= lam_script * script_penalty

    df = candidates.copy()
    df["score"] = score
    df["cos_sim"] = cos_sims
    if freq is not None:
        df["log_freq"] = np.log(freq + 1e-12)
    if legality_penalty is not None:
        df["legality_penalty"] = legality_penalty
    if script_penalty is not None:
        df["script_penalty"] = script_penalty

    df = df.sort_values("score", ascending=False).head(topk).reset_index(drop=True)
    return DecoderResult(candidates=df, top_k=topk)


# ── JA inverse spelling ──────────────────────────────────────────────
def ja_inverse_spelling(
    candidates: pd.DataFrame,
    s_target: np.ndarray,
    sem_matrix: np.ndarray,
    indexicality_target: np.ndarray,
    *,
    freq: np.ndarray | None = None,
    indexicality_vecs: np.ndarray | None = None,
    alpha: float = 0.25,
    lam_idx: float = 0.5,
    topk: int = 25,
) -> DecoderResult:
    """Japanese inverse spelling decoder.

    Given (meaning m, pronunciation π, desired indexicality ι*),
    rank candidate spellings (g, σ).

    score = cos(s(c), s*) + α log f(c) − λ_idx ‖ι(c) − ι*‖
    """
    cos_sims = np.array([
        1.0 - cos_dist(sem_matrix[i], s_target)
        for i in range(len(sem_matrix))
    ])
    score = cos_sims.copy()

    if freq is not None:
        score += alpha * np.log(freq + 1e-12)

    if indexicality_vecs is not None:
        idx_dist = np.linalg.norm(indexicality_vecs - indexicality_target, axis=1)
        score -= lam_idx * idx_dist

    df = candidates.copy()
    df["score"] = score
    df["cos_sim"] = cos_sims
    df = df.sort_values("score", ascending=False).head(topk).reset_index(drop=True)
    return DecoderResult(candidates=df, top_k=topk)
