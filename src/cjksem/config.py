"""Centralised configuration using Pydantic v2 models.

All experiment hyper-parameters, paths, and toggles live here so that
every module can import a single ``EngineConfig`` object.
"""

from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ── Enums ────────────────────────────────────────────────────────────
class Language(str, Enum):
    ZH = "zh"
    JA = "ja"


class GraphemeRepr(str, Enum):
    STROKE_GRAPH = "stroke_graph"
    COMPONENT_TREE = "component_tree"
    RADICAL_POS = "radical_pos"


class EmbeddingBackend(str, Enum):
    FASTTEXT = "fasttext"
    BERT = "bert"


class PhoneticBackend(str, Enum):
    PANPHON = "panphon"
    KANA_MORA = "kana_mora_features"


class SplitStrategy(str, Enum):
    RANDOM = "random"
    RADICAL_STRATIFIED = "radical-stratified"
    TIME_BASED = "time-based"
    SCRIPT_STRATIFIED = "script-stratified"
    IDEOPHONE_HELD_OUT = "ideophone-held-out"
    PHONETIC_CLASS_HELD_OUT = "phonetic-class-held-out"
    RADICAL_HELD_OUT = "radical-held-out"


class CorrectionMethod(str, Enum):
    BONFERRONI = "bonferroni"
    BH_FDR = "bh-fdr"


# ── Sub-configs ──────────────────────────────────────────────────────
class PermutationConfig(BaseModel):
    num_shuffles: int = 1000
    alpha: float = 0.05
    correction_method: CorrectionMethod = CorrectionMethod.BH_FDR


class PathsConfig(BaseModel):
    data_raw: Path = Path("data/raw")
    data_processed: Path = Path("data/processed")
    data_external: Path = Path("data/external")
    reports_figures: Path = Path("reports/figures")
    reports_tables: Path = Path("reports/tables")
    output: Path = Path("output")


# ── Main config ──────────────────────────────────────────────────────
class EngineConfig(BaseModel):
    """Root configuration for the CJKSem engine."""

    language: Language = Language.ZH
    grapheme_repr: list[GraphemeRepr] = Field(
        default_factory=lambda: [GraphemeRepr.COMPONENT_TREE, GraphemeRepr.STROKE_GRAPH]
    )
    embedding_backend: EmbeddingBackend = EmbeddingBackend.FASTTEXT
    phonetic_backend: PhoneticBackend = PhoneticBackend.PANPHON
    split_strategy: SplitStrategy = SplitStrategy.RANDOM
    metrics: list[str] = Field(
        default_factory=lambda: ["rsa", "mi", "knn_overlap", "cca", "recall_at_k"]
    )
    permutation: PermutationConfig = Field(default_factory=PermutationConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    seed: int = 42
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # ── helpers ──────────────────────────────────────────────────────
    @classmethod
    def from_yaml(cls, path: str | Path) -> EngineConfig:
        """Load config from a YAML file, merging onto defaults."""
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)

    def setup_logging(self) -> None:
        logging.basicConfig(
            level=getattr(logging, self.log_level),
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )

    def ensure_dirs(self) -> None:
        """Create output directories if they don't yet exist."""
        for p in (
            self.paths.data_raw,
            self.paths.data_processed,
            self.paths.data_external,
            self.paths.reports_figures,
            self.paths.reports_tables,
            self.paths.output,
        ):
            p.mkdir(parents=True, exist_ok=True)
