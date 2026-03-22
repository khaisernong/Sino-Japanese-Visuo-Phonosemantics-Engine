"""Chinese phonological feature extraction.

Decomposes pinyin into (initial, final, tone) and builds feature
vectors suitable for alignment analysis.
"""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Pinyin decomposition tables ──────────────────────────────────────
# Mandarin initials (Hanyu Pinyin)
INITIALS = [
    "b", "p", "m", "f",
    "d", "t", "n", "l",
    "g", "k", "h",
    "j", "q", "x",
    "zh", "ch", "sh", "r",
    "z", "c", "s",
    "y", "w",
]

# Sort longest-first for greedy matching
_INITIALS_SORTED = sorted(INITIALS, key=len, reverse=True)

_TONE_RE = re.compile(r"(\d)$")

# Tone-mark → tone-number mapping (for accented pinyin)
_TONE_MARKS: dict[str, tuple[str, int]] = {}
_PAIRS = [
    ("āáǎà", "a"), ("ēéěè", "e"), ("īíǐì", "i"),
    ("ōóǒò", "o"), ("ūúǔù", "u"), ("ǖǘǚǜ", "ü"),
]
for marks, base in _PAIRS:
    for idx, mark in enumerate(marks, start=1):
        _TONE_MARKS[mark] = (base, idx)


def _normalise_pinyin(raw: str) -> tuple[str, int]:
    """Return (tone-stripped pinyin, tone number 1-5).  5 = neutral."""
    raw = raw.strip().lower()
    # Try numeric tone suffix first
    m = _TONE_RE.search(raw)
    if m:
        tone = int(m.group(1))
        base = raw[: m.start()]
        return base, min(tone, 5)
    # Try tone marks
    tone = 5
    chars: list[str] = []
    for ch in raw:
        if ch in _TONE_MARKS:
            base_ch, tone = _TONE_MARKS[ch]
            chars.append(base_ch)
        else:
            chars.append(ch)
    return "".join(chars), tone


def decompose_pinyin(pinyin: str) -> dict[str, str | int]:
    """Split a single pinyin syllable into initial, final, and tone.

    >>> decompose_pinyin("zhōng")
    {'initial': 'zh', 'final': 'ong', 'tone': 1}
    """
    base, tone = _normalise_pinyin(pinyin)
    initial = ""
    for ini in _INITIALS_SORTED:
        if base.startswith(ini):
            initial = ini
            break
    final = base[len(initial):]
    return {"initial": initial, "final": final, "tone": tone}


def pinyin_feature_vector(
    pinyin: str,
    *,
    initial_vocab: list[str] | None = None,
    final_vocab: list[str] | None = None,
) -> np.ndarray:
    """Encode a pinyin syllable as a feature vector.

    Layout: [one-hot initial | one-hot final | tone/5]
    """
    if initial_vocab is None:
        initial_vocab = INITIALS + [""]
    if final_vocab is None:
        # Build on the fly from common finals
        final_vocab = _DEFAULT_FINALS

    parts = decompose_pinyin(pinyin)
    ini_idx = initial_vocab.index(parts["initial"]) if parts["initial"] in initial_vocab else len(initial_vocab) - 1
    fin_idx = final_vocab.index(parts["final"]) if parts["final"] in final_vocab else len(final_vocab) - 1

    vec = np.zeros(len(initial_vocab) + len(final_vocab) + 1, dtype=np.float32)
    vec[ini_idx] = 1.0
    vec[len(initial_vocab) + fin_idx] = 1.0
    vec[-1] = parts["tone"] / 5.0
    return vec


# Common Mandarin finals
_DEFAULT_FINALS = [
    "a", "o", "e", "ai", "ei", "ao", "ou",
    "an", "en", "ang", "eng", "ong",
    "i", "ia", "ie", "iao", "iu", "ian", "in", "iang", "ing", "iong",
    "u", "ua", "uo", "uai", "ui", "uan", "un", "uang",
    "ü", "üe", "üan", "ün",
    "er",
    "",  # catch-all
]


def batch_pinyin_features(
    pinyin_series: pd.Series,
    *,
    initial_vocab: list[str] | None = None,
    final_vocab: list[str] | None = None,
) -> np.ndarray:
    """Vectorise a pandas Series of pinyin strings.

    Returns a 2-D array ``(n_items, feature_dim)``.
    """
    vecs = []
    for py in pinyin_series:
        if pd.isna(py) or not py:
            # empty vector
            dim = len(initial_vocab or INITIALS) + 1 + len(final_vocab or _DEFAULT_FINALS) + 1
            vecs.append(np.zeros(dim, dtype=np.float32))
        else:
            vecs.append(
                pinyin_feature_vector(
                    str(py).split()[0],  # take first syllable
                    initial_vocab=initial_vocab,
                    final_vocab=final_vocab,
                )
            )
    return np.vstack(vecs)
