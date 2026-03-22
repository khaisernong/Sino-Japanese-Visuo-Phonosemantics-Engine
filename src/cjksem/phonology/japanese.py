"""Japanese phonological feature extraction.

Converts kana strings to mora sequences and builds feature vectors.
Supports hiragana, katakana, and mixed-script inputs.
"""

from __future__ import annotations

import logging
import re
import unicodedata

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Kana → mora mapping ─────────────────────────────────────────────
# Small kana for digraph detection
_SMALL_KANA = set("ぁぃぅぇぉゃゅょゎっァィゥェォャュョヮッ")

# Katakana long vowel mark
_CHOONPU = "ー"

# Basic mora inventory (hiragana base)
_MORA_CATEGORIES = {
    # Vowels
    "あ": "V", "い": "V", "う": "V", "え": "V", "お": "V",
    # CV
    "か": "CV", "き": "CV", "く": "CV", "け": "CV", "こ": "CV",
    "さ": "CV", "し": "CV", "す": "CV", "せ": "CV", "そ": "CV",
    "た": "CV", "ち": "CV", "つ": "CV", "て": "CV", "と": "CV",
    "な": "CV", "に": "CV", "ぬ": "CV", "ね": "CV", "の": "CV",
    "は": "CV", "ひ": "CV", "ふ": "CV", "へ": "CV", "ほ": "CV",
    "ま": "CV", "み": "CV", "む": "CV", "め": "CV", "も": "CV",
    "や": "CV", "ゆ": "CV", "よ": "CV",
    "ら": "CV", "り": "CV", "る": "CV", "れ": "CV", "ろ": "CV",
    "わ": "CV", "ゐ": "CV", "ゑ": "CV", "を": "CV",
    # Specials
    "ん": "N",  # moraic nasal
    "っ": "Q",  # geminate (moraic obstruent)
}


def _kata_to_hira(ch: str) -> str:
    """Convert a single katakana character to hiragana."""
    cp = ord(ch)
    if 0x30A1 <= cp <= 0x30F6:
        return chr(cp - 0x60)
    return ch


def kana_to_morae(text: str) -> list[str]:
    """Segment a kana string into a list of mora strings.

    Handles digraphs (e.g. きゃ), long vowel marks (ー), and gemination (っ).
    """
    # Normalise to NFC
    text = unicodedata.normalize("NFC", text)
    morae: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        # Check for digraph: current + next small kana
        if i + 1 < len(text) and text[i + 1] in _SMALL_KANA and text[i + 1] not in ("っ", "ッ"):
            morae.append(ch + text[i + 1])
            i += 2
        elif ch == _CHOONPU:
            morae.append(ch)
            i += 1
        else:
            morae.append(ch)
            i += 1
    return morae


def mora_category(mora: str) -> str:
    """Classify a mora string into a phonotactic category."""
    base = _kata_to_hira(mora[0]) if mora else ""
    if mora == _CHOONPU:
        return "R"  # long vowel (moraic)
    return _MORA_CATEGORIES.get(base, "X")  # X = unknown


def mora_features(text: str) -> dict[str, int | float | bool]:
    """Extract phonological features from a kana string.

    Returns counts and flags useful for phonosemantic analysis.
    """
    morae = kana_to_morae(text)
    cats = [mora_category(m) for m in morae]
    return {
        "n_morae": len(morae),
        "n_cv": cats.count("CV"),
        "n_vowel": cats.count("V"),
        "n_nasal": cats.count("N"),
        "n_geminate": cats.count("Q"),
        "n_long_vowel": cats.count("R"),
        "has_reduplication": _has_reduplication(morae),
    }


def _has_reduplication(morae: list[str]) -> bool:
    """Detect simple ABAB/ABCABC reduplication in mora sequences."""
    n = len(morae)
    if n >= 4 and n % 2 == 0:
        half = n // 2
        if morae[:half] == morae[half:]:
            return True
    return False


def mora_feature_vector(text: str) -> np.ndarray:
    """Return a numeric feature vector for a kana string."""
    feats = mora_features(text)
    return np.array(
        [
            feats["n_morae"],
            feats["n_cv"],
            feats["n_vowel"],
            feats["n_nasal"],
            feats["n_geminate"],
            feats["n_long_vowel"],
            float(feats["has_reduplication"]),
        ],
        dtype=np.float32,
    )


def batch_mora_features(series: pd.Series) -> np.ndarray:
    """Vectorise a pandas Series of kana strings.

    Returns a 2-D array ``(n_items, 7)``.
    """
    vecs = [
        mora_feature_vector(str(v)) if pd.notna(v) and v else np.zeros(7, dtype=np.float32)
        for v in series
    ]
    return np.vstack(vecs)


# ── Script detection ─────────────────────────────────────────────────
_HIRA_RE = re.compile(r"[\u3040-\u309F]")
_KATA_RE = re.compile(r"[\u30A0-\u30FF]")
_KANJI_RE = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF]")


def detect_script(text: str) -> str:
    """Classify *text* into ``kanji``, ``hiragana``, ``katakana``, or ``mixed``."""
    has_kanji = bool(_KANJI_RE.search(text))
    has_hira = bool(_HIRA_RE.search(text))
    has_kata = bool(_KATA_RE.search(text))
    n_scripts = sum([has_kanji, has_hira, has_kata])
    if n_scripts == 0:
        return "other"
    if n_scripts > 1:
        return "mixed"
    if has_kanji:
        return "kanji"
    if has_hira:
        return "hiragana"
    return "katakana"
