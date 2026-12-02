"""Local BM25 inverted index over the authoritative Qdrant paragraph payloads."""
import math
import re
from collections import Counter, defaultdict

from rag.retrieval.results import RetrievalHit


def tokenize(text):
    """Case-insensitive Unicode words; keep numbers and split punctuation."""
    return re.findall(r"[^\W_]+", text.casefold())


class BM25Index:
    """Okapi BM25 with positive IDF, term saturation, and length normalization.

    Statistics use the full corpus. Optional source filtering restricts eligible
    hits before top-k selection, without changing the collection's IDF values.
    """

    def __init__(self, points, *, k1=1.5, b=0.75):
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("BM25 k1 must be finite and positive.")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("BM25 b must be between 0 and 1.")
        self.k1, self.b = k1, b
        self.documents = {}
        self.lengths = {}
        self.postings = defaultdict(dict)
        for point in points:
            payload = point.payload or {}
            tokens = tokenize(payload.get("content") or "")
            if not tokens or point.id in self.documents:
                continue
            self.documents[point.id] = point
            self.lengths[point.id] = len(tokens)
            for term, frequency in Counter(tokens).items():
                self.postings[term][point.id] = frequency
        self.size = len(self.documents)
        self.average_length = sum(self.lengths.values()) / self.size if self.size else 0

    def search(self, question, *, limit, source=None):
        if limit < 1:
            raise ValueError("The BM25 limit must be positive.")
        scores = defaultdict(float)
        # Repeated query terms do not receive an accidental extra vote.
        for term in sorted(set(tokenize(question))):
            posting = self.postings.get(term, {})
            if not posting:
                continue
            idf = math.log(1 + (self.size - len(posting) + 0.5) / (len(posting) + 0.5))
            for point_id, frequency in posting.items():
                point = self.documents[point_id]
                if source is not None and (point.payload or {}).get("source") != source:
                    continue
                normalization = self.k1 * (
                    1 - self.b + self.b * self.lengths[point_id] / self.average_length
                )
                scores[point_id] += idf * frequency * (self.k1 + 1) / (frequency + normalization)
        ranked = sorted(scores, key=lambda point_id: (-scores[point_id], str(point_id)))[:limit]
        return [RetrievalHit(
            id=point_id,
            payload=dict(self.documents[point_id].payload or {}),
            retrieval_scores={"bm25": scores[point_id]},
        ) for point_id in ranked]


def load_bm25_index(client, collection_name, *, k1=1.5, b=0.75, page_size=256):
    """Read every payload once per request; never download dense vectors.

    Rebuilding per request avoids retaining a stale process cache after uploads.
    This intentionally favors simplicity for a small learning corpus.
    """
    if page_size < 1:
        raise ValueError("The scroll page size must be positive.")
    points = []
    offset = None
    while True:
        page, offset = client.scroll(
            collection_name=collection_name,
            limit=page_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(page)
        if offset is None:
            break
    return BM25Index(points, k1=k1, b=b)
