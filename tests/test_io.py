"""Tests for the IO loaders."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest


class TestUnihanLoader:
    """Test Unihan text parsing."""

    def _write_unihan_txt(self, tmp: Path) -> Path:
        content = (
            "# comment line\n"
            "U+4E00\tkRSUnicode\t1.0\n"
            "U+4E00\tkTotalStrokes\t1\n"
            "U+4E00\tkMandarin\tyī\n"
            "U+4E00\tkDefinition\tone; a, an\n"
            "U+4E8C\tkRSUnicode\t7.0\n"
            "U+4E8C\tkTotalStrokes\t2\n"
            "U+4E8C\tkMandarin\tèr\n"
        )
        d = tmp / "unihan"
        d.mkdir()
        f = d / "Unihan_Readings.txt"
        f.write_text(content, encoding="utf-8")
        return d

    def test_load_unihan_from_dir(self, tmp_path: Path):
        from cjksem.io.unihan import load_unihan

        d = self._write_unihan_txt(tmp_path)
        df = load_unihan(d)
        assert len(df) == 2
        assert "character" in df.columns
        assert df.iloc[0]["character"] == "一"

    def test_codepoint_to_char(self):
        from cjksem.io.unihan import _codepoint_to_char

        assert _codepoint_to_char("U+4E00") == "一"


class TestMakeMeAHanzi:
    def test_load_graphics(self, tmp_path: Path):
        from cjksem.io.makemeahanzi import load_makemeahanzi_graphics

        data = {"character": "一", "strokes": ["M 0 0 L 100 0"], "medians": [[[0, 0], [100, 0]]]}
        f = tmp_path / "graphics.txt"
        f.write_text(json.dumps(data) + "\n", encoding="utf-8")

        df = load_makemeahanzi_graphics(f)
        assert len(df) == 1
        assert df.iloc[0]["n_strokes"] == 1


class TestFrequency:
    def test_subtlex(self, tmp_path: Path):
        from cjksem.io.frequency import load_subtlex_ch

        f = tmp_path / "freq.tsv"
        f.write_text("Word\tWCount\n一\t1000\n二\t500\n", encoding="utf-8")
        df = load_subtlex_ch(f)
        assert len(df) == 2
        assert "log_freq" in df.columns
