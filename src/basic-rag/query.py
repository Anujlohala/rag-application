import os
import re
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from answer import decompose_question, generate_answer_with_metadata
from embedding import generate_embedding
from store_embedding import COLLECTION_NAME, PROJECT_ROOT


def named_subjects(question):
    """Find subjects using the biography filenames, preserving the user's names."""
    # Allow spaces in a stem, e.g. 'shahrukh' also matches 'Shah Rukh'.
    subjects = []
    for path in sorted((PROJECT_ROOT / "src" / "knowledge_base").glob("*.txt")):
        name = re.sub(r"[\s_-]+", "", path.stem)
        if not name:
            continue
        pattern = re.compile(
            r"\b" + r"\s*".join(map(re.escape, name)) + r"\b(?:\s+Khan\b)?", re.I
        )
        match = pattern.search(question)
        if match:
            subjects.append({"source": path.name, "name": match.group().title(), "pattern": pattern})
    return subjects


def subject_query(question, subject, subjects):
    """Remove other subjects from a search while retaining the requested facts."""
    for other in subjects:
        if other["source"] != subject["source"]:
            question = other["pattern"].sub(" ", question)
    question = re.sub(r"\b(?:and|or)\b", " ", question, flags=re.I)
    return " ".join(question.split())


def search_chunks(client, question, limit=3, *, subjects=None):
    """Retrieve independently for every named subject, or use global similarity."""
    if limit < 1:
        raise ValueError("The retrieval limit must be positive.")
    subjects = named_subjects(question) if subjects is None else subjects

    if subjects:
        results = []
        seen = set()
        # Additional people must not displace relevant paragraphs for a person.
        per_source = max(5, limit)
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


def answer_question(question, results, *, subjects=None):
    """Answer each named person's part separately so neither can be skipped."""
    subjects = named_subjects(question) if subjects is None else subjects
    if len(subjects) < 2:
        return generate_answer_with_metadata(question, results)

    answers = []
    sources = []
    for subject in subjects:
        context = [point for point in results if (point.payload or {}).get("source") == subject["source"]]
        response = generate_answer_with_metadata(
            subject.get("question") or question, context,
            subject=subject["name"], citation_start=len(sources) + 1,
        )
        answers.append(f"{subject['name']}:\n{response['answer']}")
        sources.extend(response["metadata"]["sources"])
    return {"answer": "\n\n".join(answers), "metadata": {"sources": sources}}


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

    subjects = named_subjects(question)
    if len(subjects) > 1:
        print("\nPreparing a separate question for each person...", flush=True)
        try:
            questions = decompose_question(question, subjects)
        except RuntimeError as error:
            print(f"\n{error}")
            return
        for subject in subjects:
            subject["question"] = questions[subject["source"]]

    client = QdrantClient(url=host, api_key=api_key)
    try:
        results = search_chunks(client, question, subjects=subjects)
    finally:
        client.close()

    if not results:
        print("No matching paragraphs found.")
        return

    print("\nGenerating an answer with Groq...", flush=True)
    try:
        response = answer_question(question, results, subjects=subjects)
    except RuntimeError as error:
        print(f"\n{error}")
        return

    print(f"\nAnswer:\n{response['answer']}")
    print("\nSource paragraphs:")
    for source in response["metadata"]["sources"]:
        print(f"{source['label']} {Path(source['source']).name}, paragraph {source['paragraph_number']}")


if __name__ == "__main__":
    main()
