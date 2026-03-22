"""Loader for KanjiVG SVG stroke-order files.

Expected input: a directory of SVG files (e.g. ``0xxxx.svg``)
from https://kanjivg.tagaini.net/ .
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_NS = {"kvg": "http://kanjivg.tagaini.net"}


def _extract_strokes(svg_path: Path) -> dict:
    """Parse a single KanjiVG SVG and extract stroke paths + element info."""
    tree = ET.parse(svg_path)  # noqa: S314 — trusted local files only
    root = tree.getroot()

    strokes: list[str] = []
    elements: list[dict] = []

    # Strokes live in <path> descendants with kvg:type or just 'd' attrs
    for path_el in root.iter("{http://www.w3.org/2000/svg}path"):
        d = path_el.get("d", "")
        if d:
            strokes.append(d)

    # Component groups
    for g in root.iter("{http://kanjivg.tagaini.net}g"):
        elem = g.get(f"{{{_NS['kvg']}}}element", g.get("kvg:element", ""))
        if elem:
            elements.append(
                {
                    "element": elem,
                    "position": g.get(f"{{{_NS['kvg']}}}position", ""),
                    "radical": g.get(f"{{{_NS['kvg']}}}radical", ""),
                }
            )

    # Derive codepoint from filename
    stem = svg_path.stem  # e.g. "06f22" or "06f22-Kaisho"
    cp_match = re.match(r"([0-9a-fA-F]{4,5})", stem)
    char = chr(int(cp_match.group(1), 16)) if cp_match else ""

    return {
        "character": char,
        "codepoint": f"U+{stem[:5].upper()}" if cp_match else stem,
        "strokes": strokes,
        "n_strokes": len(strokes),
        "elements": elements,
        "filepath": str(svg_path),
    }


def load_kanjivg(directory: str | Path) -> pd.DataFrame:
    """Load all SVGs from a KanjiVG directory into a DataFrame.

    Each row has: character, codepoint, strokes (list of SVG 'd'
    strings), n_strokes, elements, filepath.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"KanjiVG directory not found: {directory}")

    records: list[dict] = []
    for svg in sorted(directory.glob("*.svg")):
        try:
            records.append(_extract_strokes(svg))
        except ET.ParseError:
            logger.warning("Skipping malformed SVG: %s", svg)

    df = pd.DataFrame(records)
    logger.info("Loaded %d kanji from KanjiVG", len(df))
    return df
