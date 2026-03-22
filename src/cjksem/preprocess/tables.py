"""Build unified character / word tables from raw data sources.

Produces a single tidy DataFrame per language with all fields required
by the forward/inverse models.
"""

from __future__ import annotations

import logging
import unicodedata

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def build_zh_table(
    unihan_df: pd.DataFrame,
    makemeahanzi_df: pd.DataFrame | None = None,
    freq_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge Unihan + MakeMeAHanzi + frequency into a single Chinese character table.

    Output columns:
        character, codepoint, radical_index, residual_strokes,
        total_strokes, kMandarin, kPhonetic, kDefinition,
        decomposition, radical (component), freq, log_freq
    """
    df = unihan_df.copy()
    df["character"] = df["character"].apply(_nfc)

    if makemeahanzi_df is not None:
        mm = makemeahanzi_df[["character", "decomposition", "radical"]].copy()
        mm = mm.rename(columns={"radical": "radical_component"})
        mm["character"] = mm["character"].apply(_nfc)
        df = df.merge(mm, on="character", how="left")

    if freq_df is not None:
        # Attempt to find character column
        char_col = None
        for cand in ("character", "Word", "word", "汉字", "char"):
            if cand in freq_df.columns:
                char_col = cand
                break
        if char_col:
            fq = freq_df[[char_col, "freq", "log_freq"]].copy()
            fq = fq.rename(columns={char_col: "character"})
            fq["character"] = fq["character"].apply(_nfc)
            df = df.merge(fq, on="character", how="left")

    # Fill NaN frequencies
    if "freq" not in df.columns:
        df["freq"] = 0.0
    if "log_freq" not in df.columns:
        df["log_freq"] = 0.0
    df["freq"] = df["freq"].fillna(0.0)
    df["log_freq"] = df["log_freq"].fillna(0.0)

    logger.info("Built ZH table with %d characters, %d columns", len(df), len(df.columns))
    return df


def build_ja_table(
    freq_df: pd.DataFrame,
    *,
    lemma_col: str = "lemma",
    reading_col: str = "reading",
) -> pd.DataFrame:
    """Build a Japanese word table from a BCCWJ frequency list.

    Adds script type detection and stub columns for downstream features.
    """
    from cjksem.phonology.japanese import detect_script

    df = freq_df.copy()
    if lemma_col in df.columns:
        df["word"] = df[lemma_col].apply(lambda x: _nfc(str(x)) if pd.notna(x) else "")
    else:
        df["word"] = ""

    df["script"] = df["word"].apply(detect_script)

    # Stub columns
    for col in ("V", "P", "I"):
        if col not in df.columns:
            df[col] = np.nan

    logger.info("Built JA table with %d items, %d columns", len(df), len(df.columns))
    return df
