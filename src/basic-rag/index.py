import json
from pathlib import Path

from chunking import chunk_documents
from embedding import MODEL_NAME, generate_embedding


# Resolve the folder from this file so it works from any terminal directory.
knowledge_base = Path(__file__).resolve().parent.parent / "knowledge_base"
if not knowledge_base.is_dir():
    raise FileNotFoundError(f"Knowledge base folder not found: {knowledge_base}")

documents = []
for file_path in sorted(knowledge_base.glob("*.txt")):
    documents.append({
        "source": file_path.name,
        "content": file_path.read_text(encoding="utf-8"),
    })

chunks = chunk_documents(documents)
if not chunks:
    raise ValueError("No non-empty paragraphs found in the knowledge base. Saved embeddings were kept.")

print(f"Loaded {len(documents)} documents.")
print(f"Created {len(chunks)} paragraph chunks.")

# Keep each embedding with the paragraph it represents.
print("Generating embeddings for all chunks...", flush=True)
for chunk in chunks:
    chunk["embedding"] = generate_embedding(chunk["content"])

output_path = Path(__file__).resolve().parents[2] / "embeddings_output.json"
output_path.write_text(
    json.dumps({"model": MODEL_NAME, "chunks": chunks}, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print(f"Generated {len(chunks)} embeddings.")
if chunks:
    print(f"Dimensions per embedding: {len(chunks[0]['embedding'])}")
print(f"Full text and embeddings saved to: {output_path}")
