"""Biography-aware dense or hybrid retrieval, with independent subject budgets."""
import math
import re
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
from rag.config import (
    BM25_B, BM25_K1, COLLECTION_NAME, HYBRID_CANDIDATE_LIMIT, KNOWLEDGE_BASE,
    PER_SOURCE_LIMIT, RETRIEVAL_LIMIT, RETRIEVAL_STRATEGY, RRF_K,
)
from rag.retrieval.bm25 import load_bm25_index
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.embeddings.embedder import generate_embedding


# Known spelling variants for the people in this knowledge base.
SUBJECT_ALIASES = {"aamir": ("amir",)}


def named_subjects(question):
    """Find biography subjects, accepting known aliases as well as filenames."""
    # Allow spaces in a stem, e.g. 'shahrukh' also matches 'Shah Rukh'.
    subjects = []
    for path in sorted((KNOWLEDGE_BASE).glob("*.txt")):
        name = re.sub(r"[\s_-]+", "", path.stem)
        if not name:
            continue
        spellings = (name, *SUBJECT_ALIASES.get(name.lower(), ()))
        alternatives = [r"\s*".join(map(re.escape, spelling)) for spelling in spellings]
        pattern = re.compile(
            r"\b(?:" + "|".join(alternatives) + r")\b(?:\s+Khan\b)?", re.I
        )
        match = pattern.search(question)
        if match:
            display_name = match.group().title()
            if name.lower() == "aamir":
                display_name = re.sub(r"^Amir\b", "Aamir", display_name, flags=re.I)
            subjects.append({"source": path.name, "name": display_name, "pattern": pattern})
    return subjects


def subject_query(question, subject, subjects):
    """Remove other subjects from a search while retaining the requested facts."""
    for other in subjects:
        if other["source"] != subject["source"]:
            question = other["pattern"].sub(" ", question)
    question = subject["pattern"].sub(subject["name"], question)
    question = re.sub(r"\b(?:and|or)\b", " ", question, flags=re.I)
    return " ".join(question.split())


def search_chunks(
    client, question, limit=RETRIEVAL_LIMIT, *, subjects=None,
    strategy=RETRIEVAL_STRATEGY, candidate_limit=HYBRID_CANDIDATE_LIMIT, rrf_k=RRF_K,
):
    """Retrieve with dense similarity or dense + BM25 fused by RRF.

    Named subjects retain introductions and following paragraphs in addition to
    their top-ranked results. BM25 is built once and reused for all subjects.
    """
    if limit < 1:
        raise ValueError("The retrieval limit must be positive.")
    if strategy not in {"dense", "hybrid"}:
        raise ValueError("Retrieval strategy must be 'dense' or 'hybrid'.")
    if strategy == "hybrid":
        if not isinstance(candidate_limit, int) or candidate_limit < 1:
            raise ValueError("The hybrid candidate limit must be a positive integer.")
        if not math.isfinite(rrf_k) or rrf_k <= 0:
            raise ValueError("RRF k must be finite and positive.")
    subjects = named_subjects(question) if subjects is None else subjects
    sparse_index = (
        load_bm25_index(client, COLLECTION_NAME, k1=BM25_K1, b=BM25_B)
        if strategy == "hybrid" else None
    )

    def ranked_search(text, vector, count, source=None):
        depth = max(candidate_limit, count) if strategy == "hybrid" else count
        query_filter = (
            Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])
            if source is not None else None
        )
        dense = client.query_points(
            collection_name=COLLECTION_NAME, query=vector, query_filter=query_filter,
            limit=depth, with_payload=True,
        ).points
        if strategy == "dense":
            return dense
        sparse = sparse_index.search(text, limit=depth, source=source)
        return reciprocal_rank_fusion(dense, sparse, limit=count, k=rrf_k)

    if subjects:
        results = []
        seen = set()
        # Additional people must not displace relevant paragraphs for a person.
        per_source = max(PER_SOURCE_LIMIT, limit)
        for subject in subjects:
            source = subject["source"]
            focused_question = subject.get("question") or subject_query(question, subject, subjects)
            vector = generate_embedding(focused_question)
            source_condition = FieldCondition(key="source", match=MatchValue(value=source))
            introduction = client.query_points(
                collection_name=COLLECTION_NAME,
                query=vector,
                query_filter=Filter(must=[
                    source_condition,
                    FieldCondition(key="paragraph_number", match=MatchValue(value=1)),
                ]),
                limit=1,
                with_payload=True,
            ).points
            relevant = ranked_search(focused_question, vector, per_source, source)
            # Related facts can continue in the following paragraph.
            following_numbers = sorted({
                point.payload["paragraph_number"] + 1 for point in relevant
                if isinstance((point.payload or {}).get("paragraph_number"), int)
            })
            following = []
            if following_numbers:
                following = client.query_points(
                    collection_name=COLLECTION_NAME,
                    query=vector,
                    query_filter=Filter(must=[
                        source_condition,
                        FieldCondition(key="paragraph_number", match=MatchAny(any=following_numbers)),
                    ]),
                    limit=len(following_numbers),
                    with_payload=True,
                ).points
            ranked_by_id = {point.id: point for point in relevant}
            for point in introduction + relevant + following:
                point = ranked_by_id.get(point.id, point)
                if point.id not in seen:
                    results.append(point)
                    seen.add(point.id)
        return results

    return ranked_search(question, generate_embedding(question), limit)
