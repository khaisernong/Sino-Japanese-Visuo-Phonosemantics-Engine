"""Data splitting strategies for evaluation.

Supports random, radical-stratified, radical-held-out,
phonetic-class-held-out, script-stratified, and ideophone-held-out
splits.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit, train_test_split

logger = logging.getLogger(__name__)


def random_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plain random train/test split."""
    return train_test_split(df, test_size=test_size, random_state=seed)


def stratified_split(
    df: pd.DataFrame,
    strat_col: str,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split preserving the distribution of *strat_col*."""
    return train_test_split(df, test_size=test_size, stratify=df[strat_col], random_state=seed)


def group_held_out_split(
    df: pd.DataFrame,
    group_col: str,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out entire groups (e.g. all characters sharing a radical).

    Useful for testing generalisation to unseen radical families or
    phonetic classes.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, groups=df[group_col]))
    return df.iloc[train_idx], df.iloc[test_idx]


def make_split(
    df: pd.DataFrame,
    strategy: str,
    *,
    group_col: str | None = None,
    strat_col: str | None = None,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dispatch to the configured split strategy.

    Parameters
    ----------
    strategy : one of "random", "radical-stratified", "radical-held-out",
               "phonetic-class-held-out", "script-stratified",
               "ideophone-held-out".
    """
    if strategy == "random":
        return random_split(df, test_size=test_size, seed=seed)
    elif strategy in ("radical-stratified", "script-stratified"):
        col = strat_col or group_col or "radical_index"
        return stratified_split(df, col, test_size=test_size, seed=seed)
    elif strategy in ("radical-held-out", "phonetic-class-held-out", "ideophone-held-out"):
        col = group_col or "radical_index"
        return group_held_out_split(df, col, test_size=test_size, seed=seed)
    else:
        logger.warning("Unknown split strategy %r, falling back to random", strategy)
        return random_split(df, test_size=test_size, seed=seed)
