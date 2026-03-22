"""Report generation CLI — diagrams, tables, summary figures."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CJKSem report generation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args(argv)

    from cjksem.config import EngineConfig

    cfg = EngineConfig.from_yaml(args.config)
    cfg.setup_logging()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Generate Mermaid diagrams
    from cjksem.viz.mermaid import generate_all_diagrams

    generate_all_diagrams(out / "figures")
    logger.info("Generated Mermaid diagrams in %s/figures/", out)

    # Generate comparison table
    table_md = _comparison_table()
    (out / "tables" / "zh_vs_ja.md").parent.mkdir(parents=True, exist_ok=True)
    (out / "tables" / "zh_vs_ja.md").write_text(table_md, encoding="utf-8")
    logger.info("Comparison table saved to %s/tables/zh_vs_ja.md", out)


def _comparison_table() -> str:
    return """\
| Aspect | Chinese (ZH) | Japanese (JA) |
|---|---|---|
| **Visuosemantics locus** | Radical → character → meaning (component tree) | Kanji components + script-type modulation |
| **Phonosemantics locus** | Initial/final/tone + phonetic class q | Mora sequence + prosodic template ρ |
| **Key constraints** | Radical position templates; IDS legality | Script admissibility A(w); stratum κ |
| **Inverse ill-posedness** | Many characters share radicals (fan-out) | Script choice adds another degree of freedom |
| **Primary controls** | Frequency, lexicality ℓ, neighbourhood | Script σ, stratum κ, word length |
"""


if __name__ == "__main__":
    main()
