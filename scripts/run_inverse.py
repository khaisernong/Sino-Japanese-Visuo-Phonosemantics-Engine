"""Inverse-decoding CLI."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CJKSem inverse decoder")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--table", default="data/processed/table.parquet")
    parser.add_argument("--sem-vectors", help="Path to .npy semantic vectors matching table rows")
    parser.add_argument("--target-char", help="Target character to use as s*")
    parser.add_argument("--target-idx", type=int, default=0, help="Row index for s* if no --target-char")
    parser.add_argument("--method", choices=["bayesian", "regularised"], default="regularised")
    parser.add_argument("--topk", type=int, default=25)
    parser.add_argument("--output", default="output/inverse_result.json")
    args = parser.parse_args(argv)

    from cjksem.config import EngineConfig

    cfg = EngineConfig.from_yaml(args.config)
    cfg.setup_logging()
    from cjksem.utils import set_seed

    set_seed(cfg.seed)

    df = pd.read_parquet(args.table)

    if args.sem_vectors:
        sem = np.load(args.sem_vectors)
    else:
        logger.warning("No --sem-vectors provided; using random vectors for demo")
        rng = np.random.default_rng(cfg.seed)
        sem = rng.standard_normal((len(df), 64)).astype(np.float32)

    # Determine target vector
    if args.target_char:
        mask = df["character"] == args.target_char
        if mask.sum() == 0:
            logger.error("Character %r not found in table", args.target_char)
            return
        idx = mask.idxmax()
        s_target = sem[idx]
    else:
        s_target = sem[args.target_idx]

    freq = df["freq"].to_numpy() if "freq" in df.columns else None

    from cjksem.models.inverse import bayesian_decode, decode_candidate

    if args.method == "bayesian":
        result = bayesian_decode(df, s_target, sem, freq=freq, topk=args.topk)
    else:
        result = decode_candidate(df, s_target, sem, freq=freq, topk=args.topk)

    top = result.candidates.head(10)
    logger.info("Top candidates:\n%s", top.to_string())

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.candidates.to_json(out_path, orient="records", force_ascii=False, indent=2)
    logger.info("Saved inverse results to %s", out_path)


if __name__ == "__main__":
    main()
