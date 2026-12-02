"""Reciprocal Rank Fusion of independent dense and lexical rankings."""
import math

from rag.retrieval.results import RetrievalHit


def reciprocal_rank_fusion(dense_results, sparse_results, *, limit, k=60):
    """Sum 1 / (k + rank), using 1-based ranks and one vote per list.

    Raw retrieval scores are retained for inspection but never added together.
    Equal fused scores are ordered by point ID for deterministic output.
    """
    if not math.isfinite(k) or k <= 0:
        raise ValueError("RRF k must be finite and positive.")
    if limit < 1:
        raise ValueError("The RRF limit must be positive.")
    hits = {}
    for name, ranking in (("dense", dense_results), ("bm25", sparse_results)):
        seen = set()
        for rank, point in enumerate(ranking, start=1):
            if point.id in seen:
                continue
            seen.add(point.id)
            hit = hits.setdefault(point.id, RetrievalHit(point.id, dict(point.payload or {})))
            if name == "dense":
                hit.score = point.score
                hit.retrieval_scores["dense"] = point.score
            else:
                hit.retrieval_scores["bm25"] = point.retrieval_scores["bm25"]
            hit.retrieval_ranks[name] = rank
            hit.retrieval_scores["rrf"] = hit.retrieval_scores.get("rrf", 0.0) + 1 / (k + rank)
    return sorted(hits.values(), key=lambda hit: (-hit.retrieval_scores["rrf"], str(hit.id)))[:limit]
