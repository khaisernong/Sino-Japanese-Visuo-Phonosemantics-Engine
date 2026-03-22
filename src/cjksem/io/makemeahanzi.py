"""Loader for MakeMeAHanzi stroke/component JSON data.

Expected input: the ``graphics.txt`` or ``dictionary.txt`` JSONL file
from https://github.com/skishore/makemeahanzi .
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_makemeahanzi_graphics(path: str | Path) -> pd.DataFrame:
    """Load ``graphics.txt`` (JSONL) → DataFrame with stroke data.

    Each row has: character, strokes (list of SVG path strings),
    medians (list of median polylines).
    """
    path = Path(path)
    records: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append(
                {
                    "character": obj["character"],
                    "strokes": obj.get("strokes", []),
                    "medians": obj.get("medians", []),
                    "n_strokes": len(obj.get("strokes", [])),
                }
            )
    df = pd.DataFrame(records)
    logger.info("Loaded %d characters from MakeMeAHanzi graphics", len(df))
    return df


def load_makemeahanzi_dictionary(path: str | Path) -> pd.DataFrame:
    """Load ``dictionary.txt`` (JSONL) → DataFrame with decomposition data.

    Columns include: character, definition, pinyin, decomposition,
    radical, matches.
    """
    path = Path(path)
    records: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append(
                {
                    "character": obj.get("character", ""),
                    "definition": obj.get("definition", ""),
                    "pinyin": obj.get("pinyin", []),
                    "decomposition": obj.get("decomposition", ""),
                    "radical": obj.get("radical", ""),
                    "matches": obj.get("matches", []),
                    "n_components": len(obj.get("decomposition", "").replace("⿰", "").replace("⿱", "").replace("⿲", "").replace("⿳", "").replace("⿴", "").replace("⿵", "").replace("⿶", "").replace("⿷", "").replace("⿸", "").replace("⿹", "").replace("⿺", "").replace("⿻", "")),
                }
            )
    df = pd.DataFrame(records)
    logger.info("Loaded %d characters from MakeMeAHanzi dictionary", len(df))
    return df
