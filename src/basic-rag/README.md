# Basic RAG

The current example retrieves actor biography paragraphs from Qdrant Cloud and generates a grounded answer through Groq. See the [project README](../../README.md) for installation, `.env` configuration, and commands.

For a short introduction to the concepts and both pipelines, read the [junior developer study guide](STUDY_GUIDE.md).

## Files and responsibilities

| File | Responsibility |
| --- | --- |
| `index.py` | Reads sorted `.txt` files from `src/knowledge_base/`, chunks them, generates embeddings, and writes `embeddings_output.json` at the project root. |
| `chunking.py` | Splits on blank lines, skips empty paragraphs, and assigns each source's non-empty paragraphs numbers starting at 1. |
| `embedding.py` | Loads and caches FastEmbed's `BAAI/bge-small-en-v1.5`; converts text into a 384-dimensional vector. |
| `store_embedding.py` | Creates `actor_knowledge` and required payload indexes if needed, uploads the saved snapshot, then removes outdated points. |
| `query.py` | Loads `.env`, embeds one question, retrieves biography-aware context, calls Groq, and displays the answer and sources. |
| `answer.py` | Builds the grounded prompt and sends an authenticated HTTPS request to Groq's chat-completions endpoint. |

## Indexing and storage

Each chunk contains its source filename, paragraph number, content, and embedding. The snapshot also records the embedding model name. The saved snapshot contains 208 chunks from three documents. At review time, current source files produce 134 chunks: Aamir 2, Salman 73, and Shah Rukh 59. The snapshot contains 76 Aamir chunks, so it does not match the current knowledge base. Regenerate and upload the snapshot to align retrieval with the current files; the review did not change stored data or inspect the live collection.

Indexing regenerates every embedding each time. Missing or empty input raises an error before the snapshot is overwritten. Model files are cached under `.cache/fastembed/`, and the loaded model is reused within a Python process.

Uploading checks that vectors contain 384 values. Point IDs are deterministic UUIDs derived from the source path and paragraph number, so repeated uploads update existing paragraph positions. Qdrant payloads contain `filepath`, `source`, `paragraph_number`, `content`, and `embedding_model`.

The collection uses cosine similarity. Filtered queries require a keyword payload index on `source` and an integer index on `paragraph_number`. Uploading creates missing indexes; these indexes were also added to the existing cloud collection without re-uploading or deleting points. Cleanup runs only after a successful upsert, but upsert and cleanup are separate operations. **Uploading treats the saved snapshot as authoritative for the entire collection.** Use a dedicated collection and avoid concurrent uploads.

## Retrieval and answer generation

1. Embed the question locally using the same configured embedding model.
2. Match named subjects to biography filenames. For each match, retrieve its introduction (paragraph 1) and up to `ceil(3 / number_of_subjects)` relevant paragraphs, deduplicating point IDs. For questions without a matched subject, retrieve the global top three points from `actor_knowledge`. The named-subject result count can exceed three.
3. Label the available excerpts with source paths and paragraph numbers.
4. Send the question and excerpts to `https://api.groq.com/openai/v1/chat/completions` using `GROQ_API_KEY`.
5. Display the generated answer plus the retrieved sources and similarity scores.

The default model is `openai/gpt-oss-20b`; `GROQ_MODEL` can select another model available to the account. For GPT-OSS 20B and 120B, the request uses low reasoning effort and excludes reasoning from the returned response. Requests use temperature 0, a 2,048-token completion budget, and a 60-second network timeout.

The system prompt asks the model to use only the excerpts, treat them as reference data, cite labels such as `[1]`, and acknowledge missing information. These instructions do not guarantee factual accuracy or correct citations. Similarity scores measure retrieval similarity, not answer confidence.

HTTPS certificate verification uses the `certifi` trust bundle. The key is loaded from the environment and placed in the authorization header; it is not printed. Groq Zero Data Retention remains an organization setting that this code does not verify.

## Troubleshooting

| Symptom | Check or action |
| --- | --- |
| Missing Qdrant configuration | Set `QDRANT_HOST` and `QDRANT_API_KEY` in the root `.env`. |
| Missing Groq key | Set `GROQ_API_KEY` in the root `.env`. |
| Groq HTTP 401 | Check that the API key is valid. |
| Groq HTTP 429 | Wait and retry; request or token limits may have been reached. Context size is currently controlled by editing the retrieval limit or chunking code. |
| Groq HTTP 400, 403, or 404 | Check the model, request parameters, model access, and account permissions; the current error message groups these cases together. |
| Cannot reach Groq | Check connectivity and the installed `certifi` bundle. Certificate failures and connection failures currently share one message. |
| Empty or truncated answer | Retry or narrow the question; completion tokens include the model's reasoning budget. |
| Qdrant collection missing | Run `index.py`, then `store_embedding.py`. |
| Answers use old documents | Regenerate and upload the snapshot after editing source files. |

## Code review — November 23, 2026

The reviewed code implements the intended local-embedding → Qdrant → Groq flow. One concrete data mismatch and the following limitations remain:

- **Saved embeddings are stale.** Current source files and the snapshot disagree for Aamir. Review the paragraph breaks in `aamir.txt` before regenerating: its current two chunks may be too large for useful paragraph retrieval.

- **No token-aware chunking or prompt budget.** Paragraphs can be arbitrarily long, and the combined excerpts can exceed embedding, provider, or account limits. Add token limits and split long paragraphs before scaling the knowledge base.
- **No relevance threshold or reranking.** Global retrieval sends its closest three results even for unrelated questions. Named-subject retrieval ensures coverage but does not apply a relevance cutoff. Missing-information behavior depends on the model following the prompt.
- **No embedding compatibility check on existing data.** Upload checks vector length but does not validate an existing collection's schema or enforce that query and stored model names match. Rebuild the dedicated collection when changing embedding models, even if vector sizes match.
- **Collection-wide synchronization.** A partial or stale non-empty snapshot removes points absent from that snapshot after upload. Deterministic IDs make repeats stable, but the two upload stages are not transactional.
- **Partial error handling.** Groq HTTP and connectivity errors have friendly messages. Malformed responses, Qdrant retrieval failures, and configuration errors can still produce tracebacks. Handled Groq errors print a message and return a successful process exit status.
- **Setup is not pinned.** There is no Python dependency manifest. Five retrieval regression tests now run against in-memory Qdrant with fixed test vectors; generation and upload do not have committed automated tests. The reviewed environment has FastEmbed 0.9.1, qdrant-client 1.20.0, python-dotenv 1.2.4, and certifi 2026.10.23; these are observed versions, not a tested compatibility range.
- **Git ignore coverage is limited.** `.env` and `.cache/` are ignored, but `.venv/`, `__pycache__/`, and generated embedding output are not. The embedding snapshot includes document text; review generated files before committing.

## Validation record

During the Groq integration, the following checks passed:

- A live public-sample prompt returned `Kathmandu is the capital of Nepal. [1]` in approximately 0.49 seconds for that request; this is not a performance benchmark.
- The full CLI flow retrieved actor paragraphs from Qdrant and generated the correct Shah Rukh Khan birth-date answer with source references.
- Mocked checks exercised the request format, successful response parsing, missing context/key, and HTTP 401, 403, and 429 handling. These checks were run interactively and are not a committed test suite.

The documentation review passed Python syntax, saved vector-dimension, and documented file-path checks. Source-to-snapshot comparison detected the Aamir mismatch described above. It did not modify cloud data or rerun live provider calls.

## Multi-person retrieval fix

Reproducing `do you know who salman and aamir are?` originally returned three Aamir paragraphs and no Salman context. Retrieval now includes introductions and relevant paragraphs for both named subjects. This supplies identity information without relaxing the document-only answer prompt.

Subject matching is based on filenames, not general entity recognition: aliases unrelated to filenames, misspellings, and follow-up pronouns are not resolved. The CLI handles one question per run and has no conversation memory.

Run `.venv/bin/python -m unittest discover -s tests -v` from the project root. The five tests cover two-subject introductions, single-subject details, spaced and case-insensitive names, global retrieval, deduplication, and partial-name boundaries.

After the fix, live end-to-end checks answered the original Salman-and-Aamir question with descriptions of both actors and source citations. The Shah Rukh Khan birth-date question also continued to return the correct cited answer. All five retrieval regression tests passed.
