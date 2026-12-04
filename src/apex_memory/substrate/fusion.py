from __future__ import annotations

import math
from collections.abc import Sequence


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("vectors must be non-empty and share equal dimensions")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


class ReciprocalRankFusion:
    """Weighted multi-signal Reciprocal Rank Fusion (Cormack, Clarke & Buettcher 2009)."""

    DEFAULT_K = 60

    @classmethod
    def fuse(
        cls,
        dense_results: list[tuple[str, float]],
        sparse_results: list[tuple[str, float]],
        k: int = DEFAULT_K,
        top_n: int = 10,
    ) -> list[tuple[str, float]]:
        return cls.fuse_weighted([dense_results, sparse_results], weights=[1.0, 1.0], k=k, top_n=top_n)

    @classmethod
    def fuse_weighted(
        cls,
        ranked_lists: Sequence[Sequence[tuple[str, float]]],
        weights: Sequence[float] | None = None,
        k: int = DEFAULT_K,
        top_n: int = 10,
    ) -> list[tuple[str, float]]:
        if k <= 0 or top_n < 0:
            raise ValueError("k > 0 and top_n >= 0 required")
        if not ranked_lists or top_n == 0:
            return []
        w_list = [1.0] * len(ranked_lists) if weights is None else [float(w) for w in weights]
        if len(w_list) != len(ranked_lists) or any(w < 0.0 or not math.isfinite(w) for w in w_list):
            raise ValueError("weights must be finite, non-negative, and match ranked_lists length")

        scores: dict[str, float] = {}
        for results, weight in zip(ranked_lists, w_list, strict=True):
            if weight == 0.0:
                continue
            for rank, (doc_id, _raw) in enumerate(results):
                scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank + 1)

        sorted_fused = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return sorted_fused[:top_n]


def maximal_marginal_relevance(
    query_embedding: Sequence[float],
    candidates: Sequence[tuple[str, Sequence[float]]],
    lambda_param: float = 0.7,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Maximal Marginal Relevance diversity re-ranking (Carbonell & Goldstein 1998)."""
    if not 0.0 <= lambda_param <= 1.0 or top_k < 0:
        raise ValueError("lambda_param must lie in [0, 1] and top_k >= 0")
    if not candidates or top_k == 0:
        return []

    rel_scores: dict[str, float] = {}
    vec_map: dict[str, list[float]] = {}
    remaining: list[str] = []
    for doc_id, vec in candidates:
        if doc_id not in vec_map:
            rel_scores[doc_id] = _cosine_similarity(query_embedding, vec)
            vec_map[doc_id] = list(vec)
            remaining.append(doc_id)
    selected: list[tuple[str, float]] = []

    limit = min(top_k, len(remaining))
    for _ in range(limit):
        best_id = ""
        best_score = -math.inf
        for doc_id in remaining:
            relevance = rel_scores[doc_id]
            if not selected:
                mmr = relevance
            else:
                max_sim = max(
                    _cosine_similarity(vec_map[doc_id], vec_map[sel_id])
                    for sel_id, _ in selected
                )
                mmr = lambda_param * relevance - (1.0 - lambda_param) * max_sim
            if mmr > best_score:
                best_score = mmr
                best_id = doc_id
        selected.append((best_id, best_score))
        remaining.remove(best_id)
    return selected
