"""Tests for phonology modules — Chinese pinyin and Japanese mora."""

from __future__ import annotations

import numpy as np
import pytest


class TestChinesePhonology:
    def test_decompose_pinyin_numeric(self):
        from cjksem.phonology.chinese import decompose_pinyin

        res = decompose_pinyin("zhong1")
        assert res["initial"] == "zh"
        assert res["final"] == "ong"
        assert res["tone"] == 1

    def test_decompose_pinyin_accented(self):
        from cjksem.phonology.chinese import decompose_pinyin

        res = decompose_pinyin("zhōng")
        assert res["initial"] == "zh"
        assert res["final"] == "ong"
        assert res["tone"] == 1

    def test_pinyin_no_initial(self):
        from cjksem.phonology.chinese import decompose_pinyin

        res = decompose_pinyin("ān")
        assert res["initial"] == ""
        assert res["final"] == "an"
        assert res["tone"] == 1

    def test_pinyin_feature_vector_shape(self):
        from cjksem.phonology.chinese import pinyin_feature_vector

        vec = pinyin_feature_vector("ma3")
        assert vec.ndim == 1
        assert vec.sum() > 0  # at least initial + final + tone

    def test_batch_pinyin_features(self):
        import pandas as pd

        from cjksem.phonology.chinese import batch_pinyin_features

        series = pd.Series(["ma1", "zhong1", "yi4"])
        mat = batch_pinyin_features(series)
        assert mat.shape[0] == 3
        assert mat.shape[1] > 0


class TestJapanesePhonology:
    def test_kana_to_morae_simple(self):
        from cjksem.phonology.japanese import kana_to_morae

        morae = kana_to_morae("きょうと")
        assert morae == ["きょ", "う", "と"]

    def test_kana_to_morae_geminate(self):
        from cjksem.phonology.japanese import kana_to_morae

        morae = kana_to_morae("きって")
        assert "っ" in morae

    def test_mora_features(self):
        from cjksem.phonology.japanese import mora_features

        feats = mora_features("きらきら")
        assert feats["n_morae"] == 4
        assert feats["has_reduplication"] is True

    def test_detect_script(self):
        from cjksem.phonology.japanese import detect_script

        assert detect_script("漢字") == "kanji"
        assert detect_script("ひらがな") == "hiragana"
        assert detect_script("カタカナ") == "katakana"
        assert detect_script("漢字かな") == "mixed"

    def test_mora_feature_vector_shape(self):
        from cjksem.phonology.japanese import mora_feature_vector

        vec = mora_feature_vector("きらきら")
        assert vec.shape == (7,)
