"""Preprocessing CLI — build unified character/word tables from raw data."""

from __future__ import annotations

import argparse
import logging
import sys

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CJKSem preprocessing pipeline")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--unihan", help="Path to Unihan.zip or directory")
    parser.add_argument("--makemeahanzi", help="Path to MakeMeAHanzi dictionary.txt")
    parser.add_argument("--freq", help="Path to frequency file (SUBTLEX-CH or BCCWJ)")
    parser.add_argument("--output", default="data/processed/table.parquet", help="Output parquet path")
    args = parser.parse_args(argv)

    from cjksem.config import EngineConfig

    cfg = EngineConfig.from_yaml(args.config)
    cfg.setup_logging()
    cfg.ensure_dirs()

    from cjksem.utils import set_seed

    set_seed(cfg.seed)

    if cfg.language.value == "zh":
        from cjksem.io.unihan import load_unihan
        from cjksem.preprocess.tables import build_zh_table

        if not args.unihan:
            logger.error("--unihan is required for language=zh")
            sys.exit(1)
        unihan_df = load_unihan(args.unihan)

        makemeahanzi_df = None
        if args.makemeahanzi:
            from cjksem.io.makemeahanzi import load_makemeahanzi_dictionary

            makemeahanzi_df = load_makemeahanzi_dictionary(args.makemeahanzi)

        freq_df = None
        if args.freq:
            from cjksem.io.frequency import load_subtlex_ch

            freq_df = load_subtlex_ch(args.freq)

        table = build_zh_table(unihan_df, makemeahanzi_df, freq_df)
    else:
        from cjksem.io.frequency import load_bccwj_freq
        from cjksem.preprocess.tables import build_ja_table

        if not args.freq:
            logger.error("--freq is required for language=ja")
            sys.exit(1)
        freq_df = load_bccwj_freq(args.freq)
        table = build_ja_table(freq_df)

    table.to_parquet(args.output, index=False)
    logger.info("Saved preprocessed table to %s (%d rows)", args.output, len(table))


if __name__ == "__main__":
    main()
