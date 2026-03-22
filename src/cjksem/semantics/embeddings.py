"""Semantic embedding extraction — FastText and optional BERT backends.

Provides a unified ``embed()`` API that dispatches to the configured
backend.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class FastTextEmbedder:
    """Wrapper around gensim's FastText for subword-level embeddings."""

    def __init__(self, model_path: str | Path | None = None):
        try:
            from gensim.models import KeyedVectors
            from gensim.models.fasttext import load_facebook_vectors
        except ImportError:
            raise ImportError("gensim is required.  pip install gensim")
        self._load_fn = load_facebook_vectors
        self._kv_cls = KeyedVectors
        self._model = None
        if model_path is not None:
            self.load(model_path)

    def load(self, path: str | Path) -> None:
        path = Path(path)
        if path.suffix == ".bin":
            self._model = self._load_fn(str(path))
        else:
            self._model = self._kv_cls.load(str(path))
        logger.info("FastText model loaded from %s  (dim=%d)", path, self._model.vector_size)

    @property
    def dim(self) -> int:
        if self._model is None:
            raise RuntimeError("Model not loaded — call .load() first")
        return self._model.vector_size

    def embed(self, token: str) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Model not loaded — call .load() first")
        return self._model[token].astype(np.float32)

    def embed_batch(self, tokens: list[str]) -> np.ndarray:
        return np.vstack([self.embed(t) for t in tokens])


class BertEmbedder:
    """Optional BERT-family embedder using HuggingFace Transformers."""

    def __init__(self, model_name: str = "bert-base-chinese", device: str = "cpu"):
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError:
            raise ImportError("transformers is required.  pip install transformers")
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name).to(device).eval()
        self._device = device
        logger.info("BERT model loaded: %s", model_name)

    @property
    def dim(self) -> int:
        return self._model.config.hidden_size

    def embed(self, text: str) -> np.ndarray:
        import torch

        inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self._model(**inputs)
        # CLS token representation
        return out.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy().astype(np.float32)

    def embed_batch(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        vecs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            vecs.extend([self.embed(t) for t in batch])
        return np.vstack(vecs)


def get_embedder(backend: str = "fasttext", **kwargs):
    """Factory for the embedding backend.

    Parameters
    ----------
    backend : {"fasttext", "bert"}
    **kwargs : forwarded to the backend constructor.
    """
    if backend == "fasttext":
        return FastTextEmbedder(**kwargs)
    elif backend == "bert":
        return BertEmbedder(**kwargs)
    else:
        raise ValueError(f"Unknown embedding backend: {backend!r}")
