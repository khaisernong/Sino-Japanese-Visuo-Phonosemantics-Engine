"""Forward-model training CLI."""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CJKSem forward-model training")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--table", default="data/processed/table.parquet", help="Preprocessed table")
    parser.add_argument("--target", default="tau_embedding", help="Target column for regression")
    parser.add_argument("--alpha", type=float, default=1.0, help="Regularisation strength")
    parser.add_argument("--output", default="output/forward_result.json", help="Output JSON path")
    args = parser.parse_args(argv)

    from cjksem.config import EngineConfig

    cfg = EngineConfig.from_yaml(args.config)
    cfg.setup_logging()
    from cjksem.utils import set_seed

    set_seed(cfg.seed)

    df = pd.read_parquet(args.table)

    # Select numeric feature columns (simplified demo — real pipeline would use
    # grapheme/phonology extractors)
    feat_cols = [c for c in df.columns if df[c].dtype in (np.float64, np.float32, np.int64, "Int64")]
    feat_cols = [c for c in feat_cols if c != args.target]

    if args.target not in df.columns:
        logger.error("Target column %r not in table", args.target)
        return

    X = df[feat_cols].fillna(0).to_numpy(dtype=np.float64)
    y = df[args.target].fillna(0).to_numpy(dtype=np.float64)

    if cfg.language.value == "zh":
        from cjksem.models.forward import ZHVisuosemanticForward

        model = ZHVisuosemanticForward(alpha=args.alpha)
    else:
        from cjksem.models.forward import JAScriptConditionedForward

        model = JAScriptConditionedForward(alpha=args.alpha)

    result = model.fit(X, y, feature_names=feat_cols) if hasattr(model.fit, '__code__') and 'feature_names' in model.fit.__code__.co_varnames else model.fit(X, y)

    out = {"r2": result.r2, "mae": result.mae, "n_features": len(feat_cols)}
    from pathlib import Path

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("Forward model result: %s", out)


if __name__ == "__main__":
    main()
