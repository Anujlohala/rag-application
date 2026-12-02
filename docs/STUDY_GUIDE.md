# RAG Project Study Guide for Junior Developers

This project answers questions about actor biographies. It finds relevant text in our documents, then asks a hosted language model to write an answer using that text. Start with this guide, then follow the code in the order shown below.

## What RAG means

**Retrieval-Augmented Generation (RAG)** combines document search with answer generation:

- **Retrieval:** find document excerpts related to the question.
- **Augmentation:** include those excerpts in the model's prompt.
- **Generation:** ask the model to produce an answer with source references.

Adding documents updates the searchable knowledge base; it does not train the language model. This project uses **FastEmbed locally** for search vectors, **Qdrant Cloud** to store and retrieve documents, and **Groq** to generate answers.

## Pipeline 1 Preparing the knowledge base

Run this pipeline when documents change.

```text
Biography files → Paragraph chunks → Embedding vectors
                → JSON snapshot → Qdrant Cloud
```

1. **Read documents — `src/rag/ingestion/loader.py`.** Read the `.txt` files in `src/knowledge_base/`. Each document keeps its source filename.
2. **Create chunks — `src/rag/chunking/chunker.py`.** Split documents at blank lines, discard empty paragraphs, and number the remaining paragraphs. Smaller passages let retrieval select specific information rather than sending an entire biography.
3. **Generate embeddings — `src/rag/embeddings/embedder.py`.** Convert each chunk into a vector: a list of **384 numbers** representing features of its meaning. The model is `BAAI/bge-small-en-v1.5`. FastEmbed downloads it on first use, caches it, and runs it locally.
4. **Save a snapshot — `src/rag/pipeline.py`.** Write the model name, paragraph text, source information, and vectors to `embeddings_output.json`.
5. **Upload — `src/rag/vectordb/vector_store.py`.** Store the snapshot in Qdrant's `actor_knowledge` collection. Each point contains a vector plus a **payload**, which holds the original text and source metadata. Stable IDs come from the filename and paragraph number. Payload indexes support filtering by source and paragraph number.

Uploading updates existing points and removes points missing from the snapshot. Keep this collection dedicated to the project, and regenerate the snapshot before uploading changed documents.

## Pipeline 2 Answering a question

Run this pipeline for each question.

```text
Question → Dense similarity + BM25 keyword matching
         → RRF combines rankings → Excerpts from Qdrant
         → Prompt with excerpts → Groq → Answer and sources
```

1. **Read the question — `src/rag/cli.py`.** Load connection settings and API keys from the root `.env` file.
2. **Separate and embed the questions — `src/rag/llm/llm_client.py` and `src/rag/embeddings/embedder.py`.** For multiple named actors, Groq rewrites the request into one standalone question per actor. The plan must include every actor. Embed each question with the same embedding model as the documents so their vectors can be compared meaningfully.
3. **Retrieve context — `src/rag/retrieval/retriever.py`.** Dense retrieval uses cosine similarity to rank vectors by their direction. The default hybrid strategy also matches keywords with BM25 and combines the two ranked lists with RRF before choosing excerpts. For each named biography, retrieve its introduction, up to five relevant paragraphs by default, and the following paragraphs to capture continuing facts. Each actor gets the full retrieval allowance. Otherwise, retrieve the global top three fused matches. `--strategy dense` selects the original dense-only ranking. Duplicate points are removed.
4. **Build the prompt — `src/rag/llm/llm_client.py`.** Label excerpts `[1]`, `[2]`, and so on. Include the question and instructions to use only the supplied text, cite sources, and acknowledge missing information.
5. **Generate and display — `src/rag/llm/llm_client.py`, `src/rag/pipeline.py`, and `src/rag/cli.py`.** Send the prompt to Groq over HTTPS using `GROQ_API_KEY`. The default model is `openai/gpt-oss-20b`. For a multi-actor request, generate each actor's answer separately using that actor's question and excerpts, then join the sections. Print the answer followed by source filenames and paragraph numbers, for example `[1] salman.txt, paragraph 1`. Citation labels remain unique across sections.

**Example:** “Do you know who Salman and Aamir are?” Previously, global search returned only Aamir paragraphs. The current flow separately retrieves and answers the request for both actors, giving each its own section. Better answers depend on retrieving the right context.

## Run and explore

Follow the [project setup](../README.md#setup), then run from the project root:

```bash
# Prepare and upload documents after editing them
.venv/bin/python main.py index
.venv/bin/python main.py upload

# Ask one question
.venv/bin/python main.py query

# Run retrieval regression tests without cloud calls
.venv/bin/python -m unittest discover -s tests -v
```

Read the code in this order: `src/rag/chunking/chunker.py` → `src/rag/embeddings/embedder.py` → `src/rag/pipeline.py` → `src/rag/vectordb/vector_store.py` → `src/rag/retrieval/retriever.py` → `src/rag/llm/llm_client.py`.

## Important boundaries

- **Similarity is not confidence.** A high retrieval score does not prove an answer is correct. Check the cited text.
- **Context controls the answer.** Missing or irrelevant excerpts can produce incomplete answers. The model is instructed to avoid outside knowledge, but citations and facts still need checking.
- **Chunk size matters.** Current chunks are paragraphs with no token limit; very long paragraphs can exceed model or API limits. Name matching uses filenames and does not resolve every alias or follow-up pronoun.
- **Data leaves the computer.** Embeddings run locally; Qdrant stores text and vectors, and Groq receives the question and retrieved excerpts. Groq Zero Data Retention is an account setting. Keep `.env` keys private.
- **This CLI has no conversation memory.** Each run handles one question independently.

For practice, ask a birth-date question, a two-actor question, and a question the biographies cannot answer. Inspect the retrieved paragraphs before judging the generated response. See the [technical guide](BASIC_RAG.md) for troubleshooting and remaining limitations.

## Where to find the API call and prompts

Open [src/rag/llm/llm_client.py](../src/rag/llm/llm_client.py). `request_completion()` makes the actual Groq HTTPS request through `urlopen()`. Both `generate_answer_with_metadata()` and `decompose_question()` call it.

System prompt text lives in `src/rag/prompts/prompt_templates.py`: one prompt sets rules for grounded answers and citations; the other sets rules for splitting the request into questions. The question and excerpts go in the user message. [cli.py](../src/rag/cli.py) coordinates planning, retrieval, and answer generation through the pipeline modules.

## How BM25 and RRF help

Dense retrieval searches by meaning. BM25 adds exact word matching, which can recover a rare title, name, number, or identifier that dense search ranks too low. It weights a term using how often it occurs in a paragraph, how common it is in the whole corpus, and paragraph length.

These scores use different scales, so this project combines ranks with RRF instead of adding raw scores. With `rrf_k=60`, rank 1 contributes `1/61`; rank 2 contributes `1/62`. A paragraph at rank 2 in both lists receives `2/62`, which beats a paragraph appearing only at rank 1 in one list. Agreement helps a paragraph rise, but does not prove it answers the question.

Read `retrieval/bm25.py` for keyword retrieval, `retrieval/fusion.py` for the fusion formula, and `retrieval/retriever.py` for how both fit together. BM25 uses the text already uploaded to Qdrant, not current local files. Its index is rebuilt locally once per question; this is simple for a small corpus but adds work as the collection grows.

Try the same question with both commands and inspect the cited paragraphs:

```bash
.venv/bin/python main.py query --strategy hybrid
.venv/bin/python main.py query --strategy dense
```

The hybrid regression tests include a rare identifier that dense search misses. Real-world quality still needs evaluation on representative questions.
