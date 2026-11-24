# Learning RAG

A Python project for learning Retrieval-Augmented Generation (RAG). The main example answers questions about actor biographies using local embeddings, Qdrant Cloud retrieval, and Groq answer generation.

New to the project? Start with the [study guide for junior developers](src/basic-rag/STUDY_GUIDE.md).

## Current pipeline

```text
Indexing:
Actor text files → paragraph chunks → local FastEmbed vectors
                 → embeddings_output.json → Qdrant Cloud

Querying:
Question → identify named actors → plan separate questions when needed
         → local embeddings → retrieve paragraphs for each actor from Qdrant
         → Groq answers each part → combined answer with file and paragraph references
```

- **Embedding model:** `BAAI/bge-small-en-v1.5`, producing 384-dimensional vectors.
- **Vector database:** Qdrant Cloud, collection `actor_knowledge`, cosine similarity.
- **Answer model:** Groq-hosted `openai/gpt-oss-20b` by default.
- **Input:** three actor biographies under `src/knowledge_base/`. The current files produce 134 paragraph chunks. Generated snapshots are excluded from Git; create a fresh snapshot before uploading. Review paragraph breaks in the Aamir biography, which currently produces only two chunks.
- Ollama is no longer required for the main example.

## Setup

Run these commands from the project root. The existing environment uses Python 3.12.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install fastembed qdrant-client python-dotenv certifi
```

Create a `.env` file in the project root:

```dotenv
QDRANT_HOST=https://your-cluster.cloud.qdrant.io
QDRANT_API_KEY=your-qdrant-api-key
GROQ_API_KEY=your-groq-api-key
# Optional; this is the default:
GROQ_MODEL=openai/gpt-oss-20b
```

Use your actual Qdrant cluster URL. `.env` and `.cache/` are ignored by Git. Keep API keys private.

The first embedding call downloads the model into `.cache/fastembed/`; later calls reuse it. Qdrant retrieval and Groq answer generation require internet access.

## Run the main example

Generate the local embedding snapshot, then upload it:

```bash
.venv/bin/python src/basic-rag/index.py
.venv/bin/python src/basic-rag/store_embedding.py
```

For multiple named biographies, Groq first turns the request into a separate question for each actor. Each question gets its own embedding, source-filtered retrieval, and answer section. Retrieval includes the introduction, up to five relevant paragraphs by default, and their following paragraphs for continuity. Other questions use the global top three matches. Names are matched against biography filenames, including spaced forms such as `Shah Rukh`.

Ask a question:

```bash
.venv/bin/python src/basic-rag/query.py
```

Example question: `When was Shah Rukh Khan born?`

After changing biography files, rerun indexing and uploading. Queries use the uploaded Qdrant data, not the local text files directly. Uploading synchronizes the dedicated `actor_knowledge` collection and deletes points absent from the snapshot; keep this collection exclusive to this example.

See [the Basic RAG guide](src/basic-rag/README.md) for file responsibilities, error handling, review findings, and validation notes.

## Data handling

Embeddings are computed locally. Qdrant stores vectors **and paragraph text with source metadata**. Groq receives each question plus the retrieved text and its source labels over HTTPS. `embeddings_output.json` also contains the full paragraph text alongside its vectors.

Zero Data Retention is configured in your Groq organization's [Data Controls](https://console.groq.com/settings/data-controls), not in Python. Enable it for your own organization; this code does not inspect or enforce that setting. See [Groq's data documentation](https://console.groq.com/docs/your-data) for its scope.

## Earlier menu search demo

`src/quadrant-demo/` contains an independent Qdrant cloud-inference example:

- `indexing.py` creates an `items` collection and uploads 30 menu items using `sentence-transformers/all-MiniLM-L6-v2`.
- `search.py` searches that collection for the hardcoded query `tofu items` and prints five matches.

This demo uses Qdrant cloud inference rather than the main pipeline's local embeddings. Its indexing script unconditionally creates the collection, so rerunning it against an existing `items` collection can fail. It does not generate answers through Groq.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The retrieval tests use in-memory Qdrant and a fixed test embedding. Answer metadata tests use mocked API responses. Planning and multi-person assembly tests also use mocked responses. These tests do not call cloud APIs.
