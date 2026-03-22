"""Utility helpers — reproducibility, encoding normalisation, etc."""

from __future__ import annotations

import hashlib
import logging
import os
import unicodedata
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for numpy (and torch if available) for reproducibility."""
    np.random.seed(seed)
    rng = np.random.default_rng(seed)  # noqa: F841
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    logger.info("Random seed set to %d", seed)


def normalize_unicode(text: str, form: str = "NFC") -> str:
    """NFC-normalise a string (recommended for CJK text)."""
    return unicodedata.normalize(form, text)


def file_hash(path: str | Path, algo: str = "sha256") -> str:
    """Compute a hex digest of a file for version tracking."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()
