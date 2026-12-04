"""Deterministic local embedding adapter (zero untrained random-weight stubs)."""

from __future__ import annotations

import math
from typing import Any

from apex_memory.substrate.embeddings import SubwordEmbeddingEngine


class ANEEmbeddingEngine:
    """Backward-compatible deterministic subword embedding engine.

    Previously attempted to construct an untrained random-weight PyTorch FFN
    when CoreML was unavailable. Replaced with deterministic character n-gram
    feature hashing so embeddings are reproducible, fast, and never silently
    corrupted by untrained weights.
    """

    def __init__(self, dimensions: int = 384, max_seq_len: int = 128) -> None:
        if dimensions <= 0 or max_seq_len <= 0:
            raise ValueError("dimensions and max_seq_len must be positive")
        self.dimensions = dimensions
        self.max_seq_len = max_seq_len
        self._ane_ready = False
        self._engine = SubwordEmbeddingEngine(dimensions=dimensions)

    def embed(self, text: str) -> list[float]:
        return self._engine.embed(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]

    @staticmethod
    def cosine_similarity(v1: list[float], v2: list[float]) -> float:
        if len(v1) != len(v2) or not v1:
            return 0.0
        dot = sum(a * b for a, b in zip(v1, v2, strict=True))
        n1 = math.sqrt(sum(a * a for a in v1))
        n2 = math.sqrt(sum(b * b for b in v2))
        if n1 > 0.0 and n2 > 0.0:
            return max(-1.0, min(1.0, dot / (n1 * n2)))
        return 0.0

    def status(self) -> dict[str, Any]:
        return {
            "ane_ready": self._ane_ready,
            "dimensions": self.dimensions,
            "max_seq_len": self.max_seq_len,
            "backend": "deterministic-subword",
        }
