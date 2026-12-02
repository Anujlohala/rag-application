"""Coordinate indexing and answer assembly across the RAG stages."""
import json
from rag.config import SNAPSHOT_PATH
from rag.ingestion.loader import load_documents
from rag.chunking.chunker import chunk_documents
from rag.embeddings.embedder import MODEL_NAME, generate_embedding
from rag.llm.llm_client import generate_answer_with_metadata
from rag.retrieval.retriever import named_subjects


def index_documents():
    documents = load_documents()
    chunks = chunk_documents(documents)
    if not chunks:
        raise ValueError("No non-empty paragraphs found in the knowledge base. Saved embeddings were kept.")
    print(f"Loaded {len(documents)} documents.")
    print(f"Created {len(chunks)} paragraph chunks.")
    print("Generating embeddings for all chunks...", flush=True)
    for chunk in chunks:
        chunk["embedding"] = generate_embedding(chunk["content"])
    SNAPSHOT_PATH.write_text(
        json.dumps({"model": MODEL_NAME, "chunks": chunks}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Generated {len(chunks)} embeddings.")
    print(f"Dimensions per embedding: {len(chunks[0]['embedding'])}")
    print(f"Full text and embeddings saved to: {SNAPSHOT_PATH}")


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
