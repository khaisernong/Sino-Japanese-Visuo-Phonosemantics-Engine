"""Tests for alignment metrics and permutation tests.

Verifies invariants: MI ≥ 0, kNN overlap ∈ [0, 1], and
deterministic outputs on fixed seeds.
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture()
def toy_data():
    """Small deterministic embedding matrices."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((30, 8)).astype(np.float32)
    Y = rng.standard_normal((30, 8)).astype(np.float32)
    return X, Y


class TestAlignment:
    def test_cosine_sim_matrix_shape(self, toy_data):
        from cjksem.eval.alignment import cosine_sim_matrix

        X, _ = toy_data
        S = cosine_sim_matrix(X)
        assert S.shape == (30, 30)
        # Diagonal should be ~1
        np.testing.assert_allclose(np.diag(S), 1.0, atol=1e-5)

    def test_rsa_spearman(self, toy_data):
        from cjksem.eval.alignment import cosine_sim_matrix, rsa_spearman

        X, Y = toy_data
        sim_X = cosine_sim_matrix(X)
        sim_Y = cosine_sim_matrix(Y)
        res = rsa_spearman(sim_X, sim_Y)
        assert "rho" in res
        assert -1.0 <= res["rho"] <= 1.0

    def test_mutual_information_nonneg(self, toy_data):
        from cjksem.eval.alignment import cosine_sim_matrix, mi_from_sim_matrices

        X, Y = toy_data
        mi = mi_from_sim_matrices(cosine_sim_matrix(X), cosine_sim_matrix(Y))
        assert mi >= 0.0

    def test_knn_overlap_range(self, toy_data):
        from cjksem.eval.alignment import knn_overlap

        X, Y = toy_data
        ov = knn_overlap(X, Y, k=5)
        assert 0.0 <= ov <= 1.0

    def test_cca_correlations(self, toy_data):
        from cjksem.eval.alignment import cca_correlations

        X, Y = toy_data
        res = cca_correlations(X, Y, n_components=3)
        assert len(res["canonical_correlations"]) == 3


class TestPermutation:
    def test_rsa_perm_test_deterministic(self, toy_data):
        from cjksem.eval.alignment import cosine_sim_matrix
        from cjksem.eval.permutation import rsa_perm_test

        X, Y = toy_data
        sim_X = cosine_sim_matrix(X)
        sim_Y = cosine_sim_matrix(Y)
        r1 = rsa_perm_test(sim_X, sim_Y, n_perm=50, seed=0)
        r2 = rsa_perm_test(sim_X, sim_Y, n_perm=50, seed=0)
        assert r1["rho_obs"] == r2["rho_obs"]
        assert r1["p_value"] == r2["p_value"]

    def test_mi_perm_nonneg(self, toy_data):
        from cjksem.eval.alignment import cosine_sim_matrix
        from cjksem.eval.permutation import mi_perm_test

        X, Y = toy_data
        res = mi_perm_test(cosine_sim_matrix(X), cosine_sim_matrix(Y), n_perm=50, seed=0)
        assert res["mi_obs"] >= 0.0


class TestCorrection:
    def test_bonferroni(self):
        from cjksem.eval.permutation import bonferroni

        pvals = np.array([0.01, 0.03, 0.06, 0.5])
        sig = bonferroni(pvals, alpha=0.05)
        # Only 0.01 < 0.05/4 = 0.0125
        assert sig[0] is np.True_
        assert sig[1] is np.False_

    def test_bh_fdr(self):
        from cjksem.eval.permutation import benjamini_hochberg

        pvals = np.array([0.001, 0.01, 0.04, 0.5])
        sig = benjamini_hochberg(pvals, alpha=0.05)
        assert sig[0]  # definitely significant
        assert not sig[3]  # definitely not
