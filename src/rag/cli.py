"""Command-line entry points; importing modules never runs a pipeline."""
import argparse
from pathlib import Path
from dotenv import load_dotenv
from rag.config import PROJECT_ROOT, RETRIEVAL_STRATEGY
from rag.llm.llm_client import decompose_question
from rag.pipeline import answer_question, index_documents
from rag.retrieval.retriever import named_subjects, search_chunks
from rag.vectordb.vector_store import create_client, store_embeddings


def query_question(*, strategy=RETRIEVAL_STRATEGY):
    question = input("Enter your question: ").strip()
    if not question:
        print("Please enter a non-empty question.")
        return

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

    client = create_client()
    try:
        results = search_chunks(client, question, subjects=subjects, strategy=strategy)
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


def main():
    parser = argparse.ArgumentParser(description="Index, upload, and query actor biographies.")
    parser.add_argument("command", nargs="?", default="query", choices=("index", "upload", "query"))
    parser.add_argument(
        "--strategy", choices=("dense", "hybrid"), default=RETRIEVAL_STRATEGY,
        help="Query retrieval strategy (default: %(default)s).",
    )
    args = parser.parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    if args.command == "index":
        index_documents()
    elif args.command == "upload":
        client = create_client()
        try:
            store_embeddings(client)
        finally:
            client.close()
    else:
        query_question(strategy=args.strategy)
