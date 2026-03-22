"""Wrapper around PanPhon for articulatory feature vectors from IPA.

Falls back gracefully when panphon is not installed.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

_ft = None  # lazy-loaded FeatureTable


def _get_ft():
    global _ft
    if _ft is None:
        try:
            import panphon

            _ft = panphon.FeatureTable()
        except ImportError:
            raise ImportError(
                "panphon is required for IPA feature vectors.  "
                "Install with: pip install panphon"
            )
    return _ft


def ipa_to_feature_vector(ipa: str) -> np.ndarray:
    """Convert an IPA string to a PanPhon articulatory feature vector.

    Returns the mean feature vector across all segments in the string.
    Shape: ``(len(feature_names),)``
    """
    ft = _get_ft()
    segments = ft.ipa_segs(ipa)
    if not segments:
        return np.zeros(len(ft.names), dtype=np.float32)
    mat = np.array(
        [ft.fts(seg).numeric() for seg in segments if ft.fts(seg) is not None],
        dtype=np.float32,
    )
    if len(mat) == 0:
        return np.zeros(len(ft.names), dtype=np.float32)
    return mat.mean(axis=0)


def batch_ipa_features(ipa_strings: list[str]) -> np.ndarray:
    """Compute PanPhon feature vectors for a list of IPA strings.

    Returns shape ``(n, n_features)``.
    """
    vecs = [ipa_to_feature_vector(s) for s in ipa_strings]
    return np.vstack(vecs) if vecs else np.empty((0, 0), dtype=np.float32)


def feature_names() -> list[str]:
    """Return the ordered list of PanPhon feature names."""
    return list(_get_ft().names)
