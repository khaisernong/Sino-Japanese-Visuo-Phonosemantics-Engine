"""Loader for the Unicode Unihan database (UAX #38).

Extracts kRSUnicode, kTotalStrokes, kMandarin, kCantonese, kPhonetic,
kDefinition and returns a tidy ``pandas.DataFrame``.

Expected input
--------------
A directory containing the extracted text files from ``Unihan.zip``
(e.g. ``Unihan_Readings.txt``, ``Unihan_RadicalStrokeCounts.txt``, …),
or a single ``Unihan.zip`` archive.
"""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_FIELDS_OF_INTEREST = frozenset(
    {
        "kRSUnicode",
        "kTotalStrokes",
        "kMandarin",
        "kCantonese",
        "kJapaneseKun",
        "kJapaneseOn",
        "kPhonetic",
        "kDefinition",
        "kHangul",
    }
)


def _parse_lines(lines: list[str], fields: frozenset[str]) -> list[dict[str, str]]:
    """Parse Unihan-format tab-separated lines into dicts."""
    rows: dict[str, dict[str, str]] = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t", maxsplit=2)
        if len(parts) < 3:
            continue
        codepoint, field, value = parts
        if field not in fields:
            continue
        if codepoint not in rows:
            rows[codepoint] = {"codepoint": codepoint}
        rows[codepoint][field] = value
    return list(rows.values())


def _codepoint_to_char(cp: str) -> str:
    """Convert ``U+XXXX`` to the actual character."""
    return chr(int(cp.replace("U+", ""), 16))


def load_unihan(
    source: str | Path,
    *,
    fields: frozenset[str] | None = None,
) -> pd.DataFrame:
    """Load Unihan data into a tidy DataFrame.

    Parameters
    ----------
    source:
        Path to ``Unihan.zip`` *or* to the directory containing the
        extracted ``.txt`` files.
    fields:
        Unihan property names to keep.  Defaults to a curated set.

    Returns
    -------
    pandas.DataFrame
        Columns: ``codepoint``, ``character``, and one column per
        requested Unihan field (NaN where absent).
    """
    fields = fields or _FIELDS_OF_INTEREST
    source = Path(source)
    all_lines: list[str] = []

    if source.suffix == ".zip":
        logger.info("Reading Unihan from zip: %s", source)
        with zipfile.ZipFile(source) as zf:
            for name in zf.namelist():
                if name.endswith(".txt"):
                    with zf.open(name) as member:
                        all_lines.extend(
                            io.TextIOWrapper(member, encoding="utf-8").readlines()
                        )
    elif source.is_dir():
        logger.info("Reading Unihan text files from: %s", source)
        for txt in sorted(source.glob("Unihan*.txt")):
            all_lines.extend(txt.read_text(encoding="utf-8").splitlines())
    else:
        raise FileNotFoundError(f"Expected a .zip or directory, got: {source}")

    rows = _parse_lines(all_lines, fields)
    if not rows:
        raise ValueError("No matching Unihan records found — check source path / fields")

    df = pd.DataFrame(rows)
    df["character"] = df["codepoint"].apply(_codepoint_to_char)

    # ── Parse radical-stroke into separate columns ────────────────
    if "kRSUnicode" in df.columns:
        first_rs = df["kRSUnicode"].str.split(" ").str[0]  # take first entry
        df["radical_index"] = first_rs.str.extract(r"(\d+)")[0].astype("Int64")
        df["residual_strokes"] = first_rs.str.extract(r"\.(\d+)")[0].astype("Int64")
        simplified_flag = first_rs.str.contains("'", na=False)
        df["radical_simplified"] = simplified_flag

    # ── tidy integer columns ─────────────────────────────────────
    if "kTotalStrokes" in df.columns:
        df["total_strokes"] = (
            df["kTotalStrokes"].str.split(" ").str[0].astype("Int64")
        )

    logger.info("Loaded %d Unihan entries", len(df))
    return df
