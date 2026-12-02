"""Biography matching and independent, source-filtered vector retrieval."""
import re
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
from rag.config import COLLECTION_NAME, KNOWLEDGE_BASE, PER_SOURCE_LIMIT, RETRIEVAL_LIMIT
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


def search_chunks(client, question, limit=RETRIEVAL_LIMIT, *, subjects=None):
    """Retrieve independently for every named subject, or use global similarity."""
    if limit < 1:
        raise ValueError("The retrieval limit must be positive.")
    subjects = named_subjects(question) if subjects is None else subjects

    if subjects:
        results = []
        seen = set()
        # Additional people must not displace relevant paragraphs for a person.
        per_source = max(PER_SOURCE_LIMIT, limit)
        for subject in subjects:
            source = subject["source"]
            vector = generate_embedding(subject.get("question") or subject_query(question, subject, subjects))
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
            relevant = client.query_points(
                collection_name=COLLECTION_NAME,
                query=vector,
                query_filter=Filter(must=[source_condition]),
                limit=per_source,
                with_payload=True,
            ).points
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
            for point in introduction + relevant + following:
                if point.id not in seen:
                    results.append(point)
                    seen.add(point.id)
        return results

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=generate_embedding(question),
        limit=limit,
        with_payload=True,
    )
    return results.points
