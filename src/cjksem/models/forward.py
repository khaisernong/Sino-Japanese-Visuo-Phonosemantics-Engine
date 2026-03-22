"""Forward (encoding) models.

(1) ZH visuosemantic forward — predict y from (g, r, p, ℓ, f)
(2) ZH phonosemantic forward — predict semantic bias from π or phonetic group q
(3) JA script-conditioned forward — predict y from (g, σ, π) [± κ]

All models follow a common pattern:
  minimise  Σ_i L(f_θ(x_i), y_i) + λ ‖θ‖²
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class ForwardResult:
    """Container for forward-model predictions and diagnostics."""
    y_pred: np.ndarray
    r2: float | None = None
    mae: float | None = None
    coefficients: np.ndarray | None = None
    feature_names: list[str] | None = None


class ZHVisuosemanticForward:
    """Chinese visuosemantic forward model.

    Predicts a target *y* (e.g. semantic activation proxy, RT,
    transparency rating, or semantic embedding) from graphemic /
    radical features.

    Supports regression (MSE/Huber) and classification (cross-entropy)
    targets.
    """

    def __init__(self, *, alpha: float = 1.0, task: str = "regression"):
        self.task = task
        if task == "regression":
            self._pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=alpha)),
            ])
        else:
            self._pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(C=1.0 / max(alpha, 1e-6), max_iter=1000)),
            ])

    def fit(self, X: np.ndarray, y: np.ndarray, *, feature_names: list[str] | None = None) -> ForwardResult:
        self._pipe.fit(X, y)
        y_pred = self._pipe.predict(X)
        r2 = float(self._pipe.score(X, y)) if self.task == "regression" else None
        mae = float(np.abs(y - y_pred).mean()) if self.task == "regression" else None
        coefs = getattr(self._pipe.named_steps["model"], "coef_", None)
        return ForwardResult(y_pred=y_pred, r2=r2, mae=mae, coefficients=coefs, feature_names=feature_names)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._pipe.predict(X)


class ZHPhonosemanticForward:
    """Chinese phonosemantic forward model.

    Predicts semantic bias from phonological features π or
    phonetic-group membership q.
    """

    def __init__(self, *, alpha: float = 1.0):
        self._pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> ForwardResult:
        self._pipe.fit(X, y)
        y_pred = self._pipe.predict(X)
        r2 = float(self._pipe.score(X, y))
        mae = float(np.abs(y - y_pred).mean())
        return ForwardResult(y_pred=y_pred, r2=r2, mae=mae)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._pipe.predict(X)


class JAScriptConditionedForward:
    """Japanese script-conditioned forward model.

    Predicts y from (g, σ, π), with optional ideophone-class κ.
    Includes interaction terms σ×π via feature concatenation.
    """

    def __init__(self, *, alpha: float = 1.0, task: str = "regression"):
        self.task = task
        if task == "regression":
            self._pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=alpha)),
            ])
        else:
            self._pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(C=1.0 / max(alpha, 1e-6), max_iter=1000)),
            ])

    @staticmethod
    def build_features(
        grapheme_feats: np.ndarray,
        script_onehot: np.ndarray,
        phon_feats: np.ndarray,
        *,
        ideophone_flag: np.ndarray | None = None,
    ) -> np.ndarray:
        """Concatenate features and add σ×π interaction columns."""
        # Interaction: element-wise product of script one-hot and phonological features
        interaction = np.einsum("ni,nj->nij", script_onehot, phon_feats).reshape(
            len(script_onehot), -1
        )
        parts = [grapheme_feats, script_onehot, phon_feats, interaction]
        if ideophone_flag is not None:
            parts.append(ideophone_flag.reshape(-1, 1))
        return np.hstack(parts)

    def fit(self, X: np.ndarray, y: np.ndarray) -> ForwardResult:
        self._pipe.fit(X, y)
        y_pred = self._pipe.predict(X)
        r2 = float(self._pipe.score(X, y)) if self.task == "regression" else None
        mae = float(np.abs(y - y_pred).mean()) if self.task == "regression" else None
        return ForwardResult(y_pred=y_pred, r2=r2, mae=mae)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._pipe.predict(X)


# ── Identifiability helpers ──────────────────────────────────────────
def conditional_mutual_information(
    target: np.ndarray,
    features: np.ndarray,
    controls: np.ndarray,
    *,
    bins: int = 20,
    n_perm: int = 500,
    seed: int = 0,
) -> dict:
    """Estimate I(features; target | controls) via residualisation + permutation.

    1. Regress target on controls → residual_target.
    2. Regress features on controls → residual_features.
    3. Compute MI(residual_features, residual_target) with permutation test.
    """
    from cjksem.eval.alignment import discretize_equal_width, mutual_information_discrete

    # Residualise
    from sklearn.linear_model import Ridge as _Ridge
    m1 = _Ridge(alpha=1.0).fit(controls, target)
    res_target = target - m1.predict(controls)

    m2 = _Ridge(alpha=1.0).fit(controls, features)
    res_features = features - m2.predict(controls)

    # Flatten to 1-D if needed (take first column or norm)
    if res_features.ndim > 1:
        res_features = np.linalg.norm(res_features, axis=1)
    if res_target.ndim > 1:
        res_target = np.linalg.norm(res_target, axis=1)

    d_feat = discretize_equal_width(res_features, bins)
    d_targ = discretize_equal_width(res_target, bins)
    mi_obs = mutual_information_discrete(d_feat, d_targ)

    rng = np.random.default_rng(seed)
    null_mis = np.empty(n_perm)
    for p in range(n_perm):
        null_mis[p] = mutual_information_discrete(rng.permutation(d_feat), d_targ)

    p_val = float((null_mis >= mi_obs).sum() + 1) / (n_perm + 1)
    return {
        "mi_obs": float(mi_obs),
        "mi_null_mean": float(null_mis.mean()),
        "p_value": p_val,
    }


# ── Stability / Lipschitz check ──────────────────────────────────────
def lipschitz_check(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    sample_pairs: int = 5000,
    seed: int = 0,
) -> dict:
    """Check Lipschitz-like stability: small d_X → small d_Y.

    Samples random pairs, computes distance in X and Y, and reports
    regression slope + R² of d_Y on d_X.
    """
    from scipy.spatial.distance import cosine as cos_dist

    n = len(X)
    rng = np.random.default_rng(seed)
    i_idx = rng.integers(0, n, size=sample_pairs)
    j_idx = rng.integers(0, n, size=sample_pairs)
    # Avoid self-pairs
    mask = i_idx != j_idx
    i_idx, j_idx = i_idx[mask], j_idx[mask]

    dx = np.array([cos_dist(X[i], X[j]) for i, j in zip(i_idx, j_idx)])
    dy = np.array([cos_dist(Y[i], Y[j]) for i, j in zip(i_idx, j_idx)])

    from scipy.stats import linregress
    slope, intercept, r_value, p_value, stderr = linregress(dx, dy)
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_value**2),
        "p_value": float(p_value),
        "stderr": float(stderr),
        "n_pairs": len(dx),
    }
