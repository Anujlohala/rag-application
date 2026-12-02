# Learning RAG

A Python project for learning Retrieval-Augmented Generation (RAG). The main example answers questions about actor biographies using local embeddings, Qdrant Cloud retrieval, and Groq answer generation.

New to the project? Start with the [study guide for junior developers](docs/STUDY_GUIDE.md).

## Project status — December 2, 2026

The learning CLI implements document indexing, Qdrant synchronization, biography-aware retrieval, and Groq answer generation. The package restructure is complete: ingestion, chunking, embeddings, vector storage, retrieval, prompts, and LLM calls have separate modules under `src/rag/`.

- **Completed:** hybrid dense + BM25 retrieval with RRF, configurable candidate depth and scoring parameters, `--strategy hybrid|dense` selection, and separate cosine/BM25/RRF metadata. Also completed: shared YAML configuration, credential example, pinned direct dependencies, editable Python installation, and `index`, `upload`, and `query` commands. Guides and the independent Qdrant demo now live in `docs/` and `examples/`.
- **Retrieval behavior:** hybrid dense + BM25 search with RRF is the default; dense-only remains selectable. Known aliases such as `Amir` map to `Aamir`; multi-person questions retain separate retrieval contexts and unique source labels.
- **Validation:** all 47 automated tests pass, covering BM25 scoring, RRF fusion, keyword recovery beyond dense candidates, pagination, corpus refresh, strategy selection, dense regression behavior, planning, answer metadata, multi-person assembly, indexing, snapshot preservation, and in-memory upload synchronization. Editable installation and CLI entry points were also checked.
- **Remaining work:** evaluate dense versus hybrid on representative labeled questions; use a persistent/server-side sparse index when the corpus outgrows per-query local BM25 rebuilding. Other work includes token-aware chunking and prompt budgets, relevance filtering or reranking, embedding compatibility checks, and broader error handling. Review Aamir's paragraph breaks and regenerate the local snapshot before the next upload.

The restructure preserves biography paths and Qdrant point IDs. Validation used local or mocked services; it did not modify cloud data or repeat live provider checks. This remains a learning project rather than a production deployment.

## Project structure

The code separates each RAG stage inside the `rag` Python package:

```text
learning_rag/
├── README.md
├── requirements.txt          # Verified direct dependency versions
├── pyproject.toml            # Python package and optional rag command
├── config.yaml               # Non-secret models, dimensions, retrieval limits
├── .env.example              # Credential placeholders; actual .env is ignored
├── main.py                   # Checkout CLI: index / upload / query
├── src/
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   ├── config.py         # Shared paths and YAML settings
│   │   ├── cli.py            # CLI, environment loading, query flow
│   │   ├── pipeline.py       # Indexing and answer assembly
│   │   ├── ingestion/loader.py
│   │   ├── chunking/chunker.py
│   │   ├── embeddings/embedder.py
│   │   ├── vectordb/vector_store.py
│   │   ├── retrieval/
│   │   │   ├── retriever.py    # Dense/hybrid strategy and subject coverage
│   │   │   ├── bm25.py         # Lexical inverted index
│   │   │   ├── fusion.py       # Reciprocal Rank Fusion
│   │   │   └── results.py      # Separate similarity and ranking scores
│   │   ├── prompts/prompt_templates.py
│   │   └── llm/llm_client.py
│   └── knowledge_base/       # Biography text; paths retained for stable IDs
├── examples/qdrant_demo/     # Independent menu-search example
├── tests/
└── docs/                     # Technical guide and study guide
```

Each stage folder also contains `__init__.py`. Add an `api/` layer when HTTP endpoints are needed and shared utilities when concrete reuse emerges. This CLI does not currently write log files.

`config.yaml` supplies defaults; credentials come from `.env` or existing environment variables. `GROQ_MODEL` overrides the YAML answer-model setting. Keep the embedding model and dimensions aligned with the dedicated collection; changing them requires regenerating embeddings and rebuilding compatible stored data.

The application runs from this repository. Optional editable installation enables `rag index`, `rag upload`, `rag query`, and `python -m rag`:

```bash
.venv/bin/python -m pip install -e .
```

The old `src/basic-rag/*.py` commands are replaced by the `main.py` commands below. Imports now use names such as `rag.retrieval.retriever`.

## Current pipeline

```text
Indexing:
Actor text files → paragraph chunks → local FastEmbed vectors
                 → embeddings_output.json → Qdrant Cloud

Querying:
Question → identify named actors → plan separate questions when needed
         → dense similarity + BM25 keyword search → RRF ranking
         → retrieve paragraphs for each actor from Qdrant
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
.venv/bin/python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` in the project root and set your keys:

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
.venv/bin/python main.py index
.venv/bin/python main.py upload
```

For multiple named biographies, Groq first turns the request into a separate question for each actor. Each question gets its own embedding, source-filtered retrieval, and answer section. Retrieval includes the introduction, up to five relevant paragraphs by default, and their following paragraphs for continuity. Other questions use the global top three matches. Names are matched against biography filenames, including spaced forms such as `Shah Rukh`.

Ask a question:

```bash
.venv/bin/python main.py query
```

Example question: `When was Shah Rukh Khan born?`

After changing biography files, rerun indexing and uploading. Queries use the uploaded Qdrant data, not the local text files directly. Uploading synchronizes the dedicated `actor_knowledge` collection and deletes points absent from the snapshot; keep this collection exclusive to this example.

See [the Basic RAG guide](docs/BASIC_RAG.md) for file responsibilities, error handling, review findings, and validation notes.

## Dense and hybrid search

Hybrid search is now the default. Compare both strategies on the same question:

```bash
.venv/bin/python main.py query --strategy hybrid
.venv/bin/python main.py query --strategy dense
# After editable installation, the same flags work with rag query.
```

- **Dense:** the previous FastEmbed + cosine-similarity retrieval strategy.
- **BM25:** keyword matching with term frequency, inverse document frequency, and paragraph-length normalization. It searches an inverted index of all uploaded paragraph text, so it can find a match outside the dense candidate list.
- **RRF:** each point receives `1 / (rrf_k + rank)` from each list in which it appears. Ranks start at 1; contributions are summed, and larger totals rank first. Cosine and BM25 scores are kept separate rather than added together.

Defaults in `config.yaml` are `strategy: hybrid`, `candidate_limit: 20` per retriever, `rrf_k: 60`, `bm25_k1: 1.5`, and `bm25_b: 0.75`. Candidate depth grows to at least the requested output count. Global queries return the top three fused results by default. Each named biography receives its own top five, plus its introduction and following paragraphs; those extra context paragraphs mean the total can exceed the configured limit.

Both rankings use the Qdrant collection. BM25 reads stored payloads in pages without downloading vectors and builds a local index once per question, shared across subjects. It does not use the potentially stale local embedding snapshot. Existing uploads work immediately: **no collection migration, sparse model download, new dependency, or re-upload is required for this feature**. Continue to index and upload when you change biography text.

This local BM25 implementation suits the small learning corpus. Each hybrid query transfers the collection's paragraph payloads and rebuilds the index, adding latency and memory use. Use a persistent/server-side sparse index as the corpus grows. Tokenization is case-insensitive Unicode word matching; it does not stem words, remove stopwords, or perform phrase matching. Avoid concurrent uploads while querying: the dense search and paginated payload reads do not share an atomic snapshot.

Answer source metadata preserves `similarity` as cosine similarity, or `None` for a sparse-only hit. Fused hits additionally expose `retrieval_scores` (`dense`, `bm25`, `rrf` when available) and 1-based `retrieval_ranks`. Extra introduction/continuation paragraphs may only have cosine similarity. These scores are ranking signals, not answer confidence.

The controlled regression suite shows keyword recovery that dense search misses. It does not establish better overall answer quality on real questions; compare both modes on a labeled question set before tuning the defaults. See [Qdrant's hybrid search guide](https://qdrant.tech/documentation/search-tuning/hybrid-search/) for the retrieval and fusion rationale, and the [Lucene BM25 reference](https://lucene.apache.org/core/9_12_3/core/org/apache/lucene/search/similarities/BM25Similarity.html) for the positive IDF convention used here.

## Data handling

Embeddings are computed locally. Qdrant stores vectors **and paragraph text with source metadata**. Groq receives each question plus the retrieved text and its source labels over HTTPS. `embeddings_output.json` also contains the full paragraph text alongside its vectors.

Zero Data Retention is configured in your Groq organization's [Data Controls](https://console.groq.com/settings/data-controls), not in Python. Enable it for your own organization; this code does not inspect or enforce that setting. See [Groq's data documentation](https://console.groq.com/docs/your-data) for its scope.

## Earlier menu search demo

`examples/qdrant_demo/` contains an independent Qdrant cloud-inference example:

- `indexing.py` creates an `items` collection and uploads 30 menu items using `sentence-transformers/all-MiniLM-L6-v2`.
- `search.py` searches that collection for the hardcoded query `tofu items` and prints five matches.

This demo uses Qdrant cloud inference rather than the main pipeline's local embeddings. Its indexing script unconditionally creates the collection, so rerunning it against an existing `items` collection can fail. It does not generate answers through Groq.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The retrieval tests use in-memory Qdrant and a fixed test embedding. Hybrid tests cover BM25 scoring, RRF math, exact-term recovery beyond dense candidates, pagination, corpus refresh, source isolation, and CLI strategy selection. Answer metadata tests use mocked API responses. Planning and multi-person assembly tests also use mocked responses. These tests do not call cloud APIs.
