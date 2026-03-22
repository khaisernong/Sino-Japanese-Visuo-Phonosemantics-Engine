"""Component-tree decomposition and radical feature extraction.

Uses IDS (Ideographic Description Sequences) from MakeMeAHanzi
``decomposition`` fields to build a tree of components.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# IDS structural operators and their arity (number of children)
IDS_OPERATORS: dict[str, int] = {
    "⿰": 2,  # left-right
    "⿱": 2,  # top-bottom
    "⿲": 3,  # left-centre-right
    "⿳": 3,  # top-centre-bottom
    "⿴": 2,  # surround
    "⿵": 2,  # surround-from-above
    "⿶": 2,  # surround-from-below
    "⿷": 2,  # surround-from-left
    "⿸": 2,  # surround-from-upper-left
    "⿹": 2,  # surround-from-upper-right
    "⿺": 2,  # surround-from-lower-left
    "⿻": 2,  # overlaid
}

# Radical position labels inferred from the IDS operator + child index
_POSITION_LABELS: dict[tuple[str, int], str] = {
    ("⿰", 0): "left",
    ("⿰", 1): "right",
    ("⿱", 0): "top",
    ("⿱", 1): "bottom",
    ("⿲", 0): "left",
    ("⿲", 1): "centre",
    ("⿲", 2): "right",
    ("⿳", 0): "top",
    ("⿳", 1): "centre",
    ("⿳", 2): "bottom",
    ("⿴", 0): "enclosing",
    ("⿴", 1): "enclosed",
    ("⿵", 0): "enclosing",
    ("⿵", 1): "enclosed",
    ("⿶", 0): "enclosing",
    ("⿶", 1): "enclosed",
    ("⿷", 0): "enclosing",
    ("⿷", 1): "enclosed",
    ("⿸", 0): "enclosing",
    ("⿸", 1): "enclosed",
    ("⿹", 0): "enclosing",
    ("⿹", 1): "enclosed",
    ("⿺", 0): "enclosing",
    ("⿺", 1): "enclosed",
    ("⿻", 0): "overlaid_a",
    ("⿻", 1): "overlaid_b",
}


@dataclass
class ComponentNode:
    """A node in a character component tree."""

    value: str
    operator: str | None = None  # IDS operator that produces this node's children
    position: str = ""  # positional label
    children: list[ComponentNode] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def leaves(self) -> list[ComponentNode]:
        if self.is_leaf:
            return [self]
        out: list[ComponentNode] = []
        for c in self.children:
            out.extend(c.leaves())
        return out


def parse_ids(ids_string: str) -> ComponentNode:
    """Parse an IDS decomposition string into a ``ComponentNode`` tree.

    Parameters
    ----------
    ids_string:
        An IDS string, e.g. ``"⿰氵每"``.

    Returns
    -------
    ComponentNode — root of the component tree.
    """
    tokens = list(ids_string)
    idx = 0

    def _parse() -> ComponentNode:
        nonlocal idx
        if idx >= len(tokens):
            return ComponentNode(value="?")

        tok = tokens[idx]
        idx += 1

        if tok in IDS_OPERATORS:
            arity = IDS_OPERATORS[tok]
            children: list[ComponentNode] = []
            for ci in range(arity):
                child = _parse()
                child.position = _POSITION_LABELS.get((tok, ci), f"child_{ci}")
                children.append(child)
            return ComponentNode(value=tok, operator=tok, children=children)
        else:
            return ComponentNode(value=tok)

    return _parse()


def component_tree_depth(root: ComponentNode) -> int:
    """Return the depth of the component tree."""
    if root.is_leaf:
        return 0
    return 1 + max(component_tree_depth(c) for c in root.children)


def extract_radical_position(
    decomposition: str,
    radical: str,
) -> str:
    """Return the positional label of *radical* in the IDS decomposition.

    Returns ``""`` if the radical is not found.
    """
    tree = parse_ids(decomposition)
    for leaf in tree.leaves():
        if leaf.value == radical:
            return leaf.position
    return ""


def radical_features(
    df: pd.DataFrame,
    *,
    decomp_col: str = "decomposition",
    radical_col: str = "radical",
    char_col: str = "character",
) -> pd.DataFrame:
    """Add radical-position and component-tree-depth columns to a DataFrame.

    Expects columns: *decomp_col* (IDS string), *radical_col*
    (the semantic radical character).
    """
    positions: list[str] = []
    depths: list[int] = []
    n_leaves: list[int] = []

    for _, row in df.iterrows():
        decomp = str(row.get(decomp_col, ""))
        rad = str(row.get(radical_col, ""))
        if decomp:
            tree = parse_ids(decomp)
            positions.append(extract_radical_position(decomp, rad))
            depths.append(component_tree_depth(tree))
            n_leaves.append(len(tree.leaves()))
        else:
            positions.append("")
            depths.append(0)
            n_leaves.append(1)

    df = df.copy()
    df["radical_position"] = positions
    df["tree_depth"] = depths
    df["n_components"] = n_leaves
    return df
