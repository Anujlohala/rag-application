"""Retrieval results keep cosine similarity separate from BM25 and RRF scores."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalHit:
    id: int | str
    payload: dict[str, Any]
    # Only cosine similarity belongs here, for compatibility with dense results.
    score: float | None = None
    retrieval_scores: dict[str, float] = field(default_factory=dict)
    retrieval_ranks: dict[str, int] = field(default_factory=dict)
