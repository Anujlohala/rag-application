# Basic RAG

The current example retrieves actor biography paragraphs from Qdrant Cloud and generates a grounded answer through Groq. See the [project README](../README.md) for installation, `.env` configuration, and commands.

For a short introduction to the concepts and both pipelines, read the [junior developer study guide](STUDY_GUIDE.md).

## Files and responsibilities

| File | Responsibility |
| --- | --- |
| `src/rag/pipeline.py` | Coordinates indexing and assembles single/multi-person answers. Indexing reads sorted `.txt` files from `src/knowledge_base/`, chunks them, generates embeddings, and writes `embeddings_output.json` at the project root. |
| `src/rag/chunking/chunker.py` | Splits on blank lines, skips empty paragraphs, and assigns each source's non-empty paragraphs numbers starting at 1. |
| `src/rag/embeddings/embedder.py` | Loads and caches FastEmbed's `BAAI/bge-small-en-v1.5`; converts text into a 384-dimensional vector. |
| `src/rag/vectordb/vector_store.py` | Creates `actor_knowledge` and required payload indexes if needed, uploads the saved snapshot, then removes outdated points. |
| `src/rag/retrieval/retriever.py` | Matches subject names, embeds focused questions, and retrieves biography-aware context. |
| `src/rag/ingestion/loader.py` | Reads sorted UTF-8 biography text files. |
| `src/rag/cli.py` | Loads `.env`, dispatches commands, plans multi-person requests, and prints answers and references. |
| `src/rag/prompts/prompt_templates.py` | Stores answer and question-planning system prompts. |
| `src/rag/config.py` | Loads non-secret defaults from the root `config.yaml` and defines shared paths. |
| `src/rag/llm/llm_client.py` | Builds the grounded prompt and sends an authenticated HTTPS request to Groq's chat-completions endpoint. |

## Indexing and storage

Each chunk contains its source filename, paragraph number, content, and embedding. The snapshot also records the embedding model name. The saved snapshot contains 208 chunks from three documents. At review time, current source files produce 134 chunks: Aamir 2, Salman 73, and Shah Rukh 59. The snapshot contains 76 Aamir chunks, so it does not match the current knowledge base. Regenerate and upload the snapshot to align retrieval with the current files; the review did not change stored data or inspect the live collection.

Indexing regenerates every embedding each time. Missing or empty input raises an error before the snapshot is overwritten. Model files are cached under `.cache/fastembed/`, and the loaded model is reused within a Python process.

Uploading checks that vectors contain 384 values. Point IDs are deterministic UUIDs derived from the source path and paragraph number, so repeated uploads update existing paragraph positions. Qdrant payloads contain `filepath`, `source`, `paragraph_number`, `content`, and `embedding_model`.

The collection uses cosine similarity. Filtered queries require a keyword payload index on `source` and an integer index on `paragraph_number`. Uploading creates missing indexes; these indexes were also added to the existing cloud collection without re-uploading or deleting points. Cleanup runs only after a successful upsert, but upsert and cleanup are separate operations. **Uploading treats the saved snapshot as authoritative for the entire collection.** Use a dedicated collection and avoid concurrent uploads.

## Retrieval and answer generation

1. Load the question and identify named subjects from biography filenames.
2. For multiple matches, ask Groq to produce one standalone question per subject and validate that every subject is present. Embed and search each question separately. Each subject gets its introduction, up to five relevant paragraphs by default (or a larger explicit limit), and the following paragraphs for continuity. Deduplicate point IDs. For questions without a matched subject, retrieve the global top three points from `actor_knowledge`.
3. Label the available excerpts with source paths and paragraph numbers.
4. Send each standalone question with only its subject's excerpts to `https://api.groq.com/openai/v1/chat/completions` using `GROQ_API_KEY`. Assemble multi-subject answers into explicit sections with unique citation labels; single-subject answers still use one generation call.
5. Display the generated answer plus the retrieved source filenames and paragraph numbers.

The default model is `openai/gpt-oss-20b`; `GROQ_MODEL` can select another model available to the account. For GPT-OSS 20B and 120B, the request uses low reasoning effort and excludes reasoning from the returned response. Requests use temperature 0, a 2,048-token completion budget, and a 60-second network timeout.

The system prompt asks the model to use only the excerpts, treat them as reference data, cite labels such as `[1]`, and acknowledge missing information. These instructions do not guarantee factual accuracy or correct citations. Similarity scores measure retrieval similarity, not answer confidence.

HTTPS certificate verification uses the `certifi` trust bundle. The key is loaded from the environment and placed in the authorization header; it is not printed. Groq Zero Data Retention remains an organization setting that this code does not verify.

## Groq calls and system prompts

All hosted-model requests are implemented in [src/rag/llm/llm_client.py](../src/rag/llm/llm_client.py):

| Function | Purpose |
| --- | --- |
| `request_completion(body)` | Reads `GROQ_API_KEY`, builds the HTTPS request, calls Groq using `urlopen()`, and handles HTTP or connection failures. |
| `decompose_question(question, subjects)` | Supplies the planning system prompt and requests one JSON question per actor. It calls `request_completion(body)` and validates the returned plan. |
| `generate_answer_with_metadata(question, results)` | Supplies the answer system prompt, labels the retrieved excerpts, and calls `request_completion(body)` to generate an answer. |

The **answer system prompt** comes from `answer_system_prompt()` in `src/rag/prompts/prompt_templates.py`. It requires document-grounded answers and citations, treats excerpts as reference data, and asks the model to acknowledge missing facts. The user message carries the question and excerpts separately.

The **planning system prompt** is `PLANNING_SYSTEM_PROMPT` in `src/rag/prompts/prompt_templates.py`. It asks for standalone questions for every named actor, preserves which fact belongs to which actor, and requires a JSON object keyed by the source filenames. It does not supply biography facts.

`src/rag/cli.py` plans multi-person requests, `retrieval/retriever.py` retrieves context, and `pipeline.py` assembles each person's answer section. The CLI shows the answer and simple file/paragraph references; internal provider metadata is not displayed.

## Troubleshooting

| Symptom | Check or action |
| --- | --- |
| Missing Qdrant configuration | Set `QDRANT_HOST` and `QDRANT_API_KEY` in the root `.env`. |
| Missing Groq key | Set `GROQ_API_KEY` in the root `.env`. |
| Groq HTTP 401 | Check that the API key is valid. |
| Groq HTTP 429 | Wait and retry; request or token limits may have been reached. Context size is controlled by retrieval limits in `config.yaml` and the paragraph chunking strategy. |
| Groq HTTP 400, 403, or 404 | Check the model, request parameters, model access, and account permissions; the current error message groups these cases together. |
| Cannot reach Groq | Check connectivity and the installed `certifi` bundle. Certificate failures and connection failures currently share one message. |
| Empty or truncated answer | Retry or narrow the question; completion tokens include the model's reasoning budget. |
| Qdrant collection missing | Run `main.py index`, then `main.py upload`. |
| Answers use old documents | Regenerate and upload the snapshot after editing source files. |

## Code review — November 23, 2026

The reviewed code implements the intended local-embedding → Qdrant → Groq flow. One concrete data mismatch and the following limitations remain:

- **Saved embeddings are stale.** Current source files and the snapshot disagree for Aamir. Review the paragraph breaks in `aamir.txt` before regenerating: its current two chunks may be too large for useful paragraph retrieval.

- **No token-aware chunking or prompt budget.** Paragraphs can be arbitrarily long, and the combined excerpts can exceed embedding, provider, or account limits. Add token limits and split long paragraphs before scaling the knowledge base.
- **No relevance threshold or reranking.** Global retrieval sends its closest three results even for unrelated questions. Named-subject retrieval ensures coverage but does not apply a relevance cutoff. Missing-information behavior depends on the model following the prompt.
- **No embedding compatibility check on existing data.** Upload checks vector length but does not validate an existing collection's schema or enforce that query and stored model names match. Rebuild the dedicated collection when changing embedding models, even if vector sizes match.
- **Collection-wide synchronization.** A partial or stale non-empty snapshot removes points absent from that snapshot after upload. Deterministic IDs make repeats stable, but the two upload stages are not transactional.
- **Partial error handling.** Groq HTTP and connectivity errors have friendly messages. Malformed responses, Qdrant retrieval failures, and configuration errors can still produce tracebacks. Handled Groq errors print a message and return a successful process exit status.
- **Setup at the November review was not pinned.** The December restructure adds a pinned `requirements.txt` and a `pyproject.toml` for editable installation. The original review covered 20 tests. The December restructure passes 26 tests, including indexing and in-memory upload synchronization. The reviewed environment has FastEmbed 0.9.1, qdrant-client 1.20.0, python-dotenv 1.2.4, and certifi 2026.10.23; these are observed versions, not a tested compatibility range.
- **Generated files and credentials.** `.gitignore` excludes `.env` files, `.venv/`, `.cache/`, Python bytecode, and `embeddings_output.json`. The embedding snapshot includes document text and must be regenerated after cloning.

## Validation record

During the Groq integration, the following checks passed:

- A live public-sample prompt returned `Kathmandu is the capital of Nepal. [1]` in approximately 0.49 seconds for that request; this is not a performance benchmark.
- The full CLI flow retrieved actor paragraphs from Qdrant and generated the correct Shah Rukh Khan birth-date answer with source references.
- Mocked checks exercised the request format, successful response parsing, missing context/key, and HTTP 401, 403, and 429 handling. These checks were run interactively and are not a committed test suite.

The documentation review passed Python syntax, saved vector-dimension, and documented file-path checks. Source-to-snapshot comparison detected the Aamir mismatch described above. It did not modify cloud data or rerun live provider calls.

## Multiple people and multiple requested facts

The CLI plans one standalone question per named actor before retrieval. For example, “children of Aamir Khan and birth date of Shah Rukh Khan” becomes a children question for Aamir and a birth-date question for Shah Rukh. Plans with missing subjects, unexpected subjects, invalid JSON, or mixed subject names are rejected with a retry message. Semantic accuracy of the rewritten questions still depends on the model.

Each standalone question is embedded independently, filtered to its actor's source, and given a full retrieval allowance. Following paragraphs are included because related facts can continue beyond the highest-ranked paragraph. Generation runs independently for each actor using only that actor's question and context. The application joins all sections directly, keeping source labels unique, so a final model rewrite cannot drop a section. Missing context produces an explicit message under that actor's heading.

For two actors, this uses three Groq calls: one planning call plus two answer calls. It therefore takes more API requests than a single answer. No cloud documents are modified by querying.

Subject matching uses biography filenames and a small alias list in `src/rag/retrieval/retriever.py`. The known spelling `Amir` maps to `Aamir` before retrieval. Other arbitrary aliases, misspellings, unnamed subjects, and conversational pronouns are not generally resolved. This is subject-based decomposition rather than a general task planner. Cross-person comparison questions currently produce each person's relevant facts in separate sections rather than a guaranteed final comparison. Each CLI run has no conversation memory.

Run `.venv/bin/python -m unittest discover -s tests -v`. Tests cover independent search embeddings, per-person retrieval coverage, continuation paragraphs, plan validation, isolated answer contexts, missing context, and global source labels, alongside the existing behavior.

## Answer metadata

`generate_answer_with_metadata(question, results)` returns a dictionary with `answer` and `metadata`. The existing `generate_answer(question, results)` still returns only the answer string. The CLI uses the structured function but displays only source filenames and paragraph numbers after the answer, for example `[1] salman.txt, paragraph 1`. Provider details, timing, token counts, scores, and embedding model names are not displayed.

Metadata contains the provider, returned model (falling back to the requested model), finish reason, input/completion/total token counts, and context sources with labels, paths, paragraph numbers, similarity scores, and stored embedding model names. Missing token counts remain unknown rather than being reported as zero. No API keys are included.

`response_seconds` measures the generation request locally, including TLS setup, networking, provider processing, and response parsing; it excludes embedding and Qdrant retrieval. Completion token counts come from the API and may include reasoning tokens. Sources describe excerpts supplied to the model, not a verified list of citations used in the answer. Scores remain similarity measurements, not confidence.

Six metadata tests cover provider values, missing usage, source-label alignment, global labels across separate answers, empty context without an API call, and the existing text-only interface. Run the project tests with `.venv/bin/python -m unittest discover -s tests -v`.

## Multi-part validation

All 20 automated tests passed after the multi-person changes. Live checks returned the document-supported children of both actors, including Aamir's Azad Rao Khan from the continuation paragraph, and correctly separated a children question for Aamir from a birth-date question for Shah Rukh. A subsequent single-person live check reached Groq's free-tier rate limit after the repeated requests; the CLI displayed its retry message.
