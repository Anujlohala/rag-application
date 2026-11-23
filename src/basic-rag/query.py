import os
import math
import re

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from answer import generate_answer
from embedding import generate_embedding
from store_embedding import COLLECTION_NAME, PROJECT_ROOT


def search_chunks(client, question, limit=3):
    """Retrieve context for every named biography, or use global similarity."""
    if limit < 1:
        raise ValueError("The retrieval limit must be positive.")
    vector = generate_embedding(question)
    # Biography filenames identify the subjects covered by this knowledge base.
    # Allow spaces in a stem, e.g. 'shahrukh' also matches 'Shah Rukh'.
    sources = []
    for path in sorted((PROJECT_ROOT / "src" / "knowledge_base").glob("*.txt")):
        name = re.sub(r"[\s_-]+", "", path.stem)
        if name and re.search(r"\b" + r"\s*".join(map(re.escape, name)) + r"\b", question, re.I):
            sources.append(path.name)

    if sources:
        results = []
        seen = set()
        per_source = math.ceil(limit / len(sources))
        for source in sources:
            source_condition = FieldCondition(key="source", match=MatchValue(value=source))
            # The first paragraph introduces the subject; similarity alone can
            # favor anecdotes and leave out who the person actually is.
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
            for point in introduction + relevant:
                if point.id not in seen:
                    results.append(point)
                    seen.add(point.id)
        return results

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=limit,
        with_payload=True,
    )
    return results.points


def main():
    question = input("Enter your question: ").strip()
    if not question:
        print("Please enter a non-empty question.")
        return

    load_dotenv(PROJECT_ROOT / ".env")
    host = os.getenv("QDRANT_HOST")
    api_key = os.getenv("QDRANT_API_KEY")
    if not host or not api_key:
        raise ValueError("Set QDRANT_HOST and QDRANT_API_KEY in your project's .env file.")

    client = QdrantClient(url=host, api_key=api_key)
    try:
        results = search_chunks(client, question)
    finally:
        client.close()

    if not results:
        print("No matching paragraphs found.")
        return

    print("\nGenerating an answer with Groq...", flush=True)
    try:
        answer = generate_answer(question, results)
    except RuntimeError as error:
        print(f"\n{error}")
        return

    print(f"\nAnswer:\n{answer}")
    print("\nRetrieved sources (scores measure similarity, not confidence):")
    for rank, result in enumerate(results, start=1):
        payload = result.payload or {}
        source = payload.get("filepath", payload.get("source", "Unknown"))
        paragraph = payload.get("paragraph_number", "Unknown")
        print(f"[{rank}] {source}, paragraph {paragraph} (similarity: {result.score:.4f})")


if __name__ == "__main__":
    main()
