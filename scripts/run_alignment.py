"""Alignment evaluation CLI — RSA, MI, kNN overlap, CCA with permutation tests."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CJKSem alignment evaluation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--phon-vectors", help="Path to .npy phonological vectors")
    parser.add_argument("--sem-vectors", help="Path to .npy semantic vectors")
    parser.add_argument("--n-perm", type=int, default=None, help="Override permutation count")
    parser.add_argument("--output", default="output/alignment_results.json")
    args = parser.parse_args(argv)

    from cjksem.config import EngineConfig

    cfg = EngineConfig.from_yaml(args.config)
    cfg.setup_logging()
    from cjksem.utils import set_seed

    set_seed(cfg.seed)

    n_perm = args.n_perm if args.n_perm is not None else cfg.permutation.num_shuffles

    # Load or generate vectors
    if args.phon_vectors and args.sem_vectors:
        P = np.load(args.phon_vectors)
        S = np.load(args.sem_vectors)
    else:
        logger.warning("No vectors provided; using random demo vectors")
        rng = np.random.default_rng(cfg.seed)
        n = 200
        P = rng.standard_normal((n, 24)).astype(np.float32)
        S = rng.standard_normal((n, 64)).astype(np.float32)

    from cjksem.eval.alignment import cca_correlations, cosine_sim_matrix, knn_overlap, mi_from_sim_matrices, rsa_spearman
    from cjksem.eval.permutation import knn_overlap_perm_test, mi_perm_test, rsa_perm_test

    sim_P = cosine_sim_matrix(P)
    sim_S = cosine_sim_matrix(S)

    results: dict = {}

    # RSA
    rsa = rsa_perm_test(sim_P, sim_S, n_perm=n_perm, seed=cfg.seed)
    results["rsa"] = {k: v for k, v in rsa.items() if k != "null_dist"}

    # MI
    mi = mi_perm_test(sim_P, sim_S, n_perm=n_perm, seed=cfg.seed)
    results["mi"] = {k: v for k, v in mi.items() if k != "null_dist"}

    # kNN overlap
    knn = knn_overlap_perm_test(P, S, k=10, n_perm=n_perm, seed=cfg.seed)
    results["knn_overlap"] = {k: v for k, v in knn.items() if k != "null_dist"}

    # CCA
    cca = cca_correlations(P, S, n_components=5)
    results["cca"] = cca

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Alignment results saved to %s", out_path)
    for metric, vals in results.items():
        logger.info("  %s: %s", metric, vals)


if __name__ == "__main__":
    main()
