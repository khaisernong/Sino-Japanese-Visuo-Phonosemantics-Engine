"""Tests for inverse decoder modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def toy_candidates():
    """Toy candidate set for inverse decoding tests."""
    rng = np.random.default_rng(42)
    n = 50
    df = pd.DataFrame({
        "character": [chr(0x4E00 + i) for i in range(n)],
        "freq": rng.integers(1, 1000, size=n).astype(float),
    })
    sem = rng.standard_normal((n, 16)).astype(np.float32)
    s_target = sem[0]  # target = first character
    return df, sem, s_target


class TestBayesianDecode:
    def test_returns_topk(self, toy_candidates):
        from cjksem.models.inverse import bayesian_decode

        df, sem, s_target = toy_candidates
        result = bayesian_decode(df, s_target, sem, topk=10)
        assert len(result.candidates) == 10
        assert "posterior" in result.candidates.columns

    def test_posteriors_sum_approximately_one(self, toy_candidates):
        from cjksem.models.inverse import bayesian_decode

        df, sem, s_target = toy_candidates
        result = bayesian_decode(df, s_target, sem, topk=50)
        total = result.candidates["posterior"].sum()
        np.testing.assert_allclose(total, 1.0, atol=1e-5)


class TestRegularisedDecode:
    def test_decode_candidate_topk(self, toy_candidates):
        from cjksem.models.inverse import decode_candidate

        df, sem, s_target = toy_candidates
        result = decode_candidate(
            df, s_target, sem,
            freq=df["freq"].to_numpy(),
            topk=5,
        )
        assert len(result.candidates) == 5
        assert "score" in result.candidates.columns
        # Scores should be descending
        scores = result.candidates["score"].tolist()
        assert scores == sorted(scores, reverse=True)


class TestLegalityPenalty:
    def test_valid_structure(self):
        from cjksem.models.inverse import legality_penalty_zh

        pen = legality_penalty_zh("⿰氵每", "氵", "left")
        assert pen == 0.0

    def test_missing_decomp(self):
        from cjksem.models.inverse import legality_penalty_zh

        pen = legality_penalty_zh("", "", "")
        assert pen > 0.0


class TestSimplexInvariant:
    def test_simplex_sums_to_one(self):
        """V + P + I must equal 1 for any valid simplex coordinate."""
        V, P, I = 0.4, 0.35, 0.25
        np.testing.assert_allclose(V + P + I, 1.0)

    def test_barycentric_to_xy(self):
        from cjksem.viz.plots import barycentric_to_xy

        x, y = barycentric_to_xy(1.0, 0.0, 0.0)
        # Pure V → top vertex
        np.testing.assert_allclose(y, np.sqrt(3) / 2, atol=1e-6)
