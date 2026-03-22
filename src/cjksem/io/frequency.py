"""Frequency-list loaders for Chinese (SUBTLEX-CH) and Japanese (BCCWJ)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_subtlex_ch(
    path: str | Path,
    *,
    sep: str = "\t",
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Load SUBTLEX-CH word/character frequency table.

    Expects at least columns for the word/character and its frequency.
    Returns a DataFrame with a normalised ``log_freq`` column.
    """
    import numpy as np

    path = Path(path)
    df = pd.read_csv(path, sep=sep, encoding=encoding, low_memory=False)
    # Attempt to detect the frequency column
    freq_col = None
    for cand in ("WCount", "Freq", "freq", "FREQcount", "CHARcount"):
        if cand in df.columns:
            freq_col = cand
            break
    if freq_col is None:
        raise KeyError(f"Cannot detect frequency column in {list(df.columns)}")

    df["freq"] = pd.to_numeric(df[freq_col], errors="coerce").fillna(0)
    total = df["freq"].sum()
    df["freq_per_million"] = df["freq"] / total * 1_000_000 if total > 0 else 0
    df["log_freq"] = np.log10(df["freq"] + 1)
    logger.info("Loaded SUBTLEX-CH: %d rows from %s", len(df), path)
    return df


def load_bccwj_freq(
    path: str | Path,
    *,
    sep: str = "\t",
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Load a BCCWJ public frequency list.

    Parameters
    ----------
    path:
        Path to the TSV/CSV frequency file.

    Returns
    -------
    pandas.DataFrame with ``lemma``, ``freq``, ``log_freq`` columns.
    """
    import numpy as np

    path = Path(path)
    df = pd.read_csv(path, sep=sep, encoding=encoding, low_memory=False)
    # Try to find frequency column
    freq_col = None
    for cand in ("frequency", "freq", "Freq", "頻度", "PMW"):
        if cand in df.columns:
            freq_col = cand
            break
    if freq_col is None:
        raise KeyError(f"Cannot detect frequency column in {list(df.columns)}")

    df["freq"] = pd.to_numeric(df[freq_col], errors="coerce").fillna(0)
    df["log_freq"] = np.log10(df["freq"] + 1)
    logger.info("Loaded BCCWJ freq: %d rows from %s", len(df), path)
    return df
