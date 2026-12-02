import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from qdrant_client.models import (
    Distance, Filter, FilterSelector, HasIdCondition, PayloadSchemaType, PointStruct, VectorParams,
)


from rag.config import COLLECTION_NAME, SNAPSHOT_PATH, VECTOR_SIZE


def store_embeddings(client):
    """Sync this project's dedicated collection with the saved chunks."""
    data = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    chunks = data["chunks"]
    if not chunks:
        raise ValueError("No chunks found. Run main.py index first.")

    points = []
    for chunk in chunks:
        if len(chunk["embedding"]) != VECTOR_SIZE:
            raise ValueError(f"Each embedding must contain {VECTOR_SIZE} values.")

        filepath = (Path("src") / "knowledge_base" / chunk["source"]).as_posix()
        # Reuse the same ID when uploading this paragraph again.
        point_id = str(uuid5(NAMESPACE_URL, f"{filepath}:{chunk['paragraph_number']}"))
        points.append(PointStruct(
            id=point_id,
            vector=chunk["embedding"],
            payload={
                "filepath": filepath,
                "source": chunk["source"],
                "paragraph_number": chunk["paragraph_number"],
                "content": chunk["content"],
                "embedding_model": data["model"],
            },
        ))

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

    # Qdrant Cloud requires payload indexes for the filtered biography queries.
    schema = client.get_collection(COLLECTION_NAME).payload_schema
    for field, field_type in {
        "source": PayloadSchemaType.KEYWORD,
        "paragraph_number": PayloadSchemaType.INTEGER,
    }.items():
        if field not in schema:
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=field,
                field_schema=field_type,
                wait=True,
            )

    client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
    # Remove outdated points only after all current chunks are uploaded.
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=FilterSelector(filter=Filter(
            must_not=[HasIdCondition(has_id=[point.id for point in points])],
        )),
        wait=True,
    )
    print(f"Stored {len(points)} chunks and embeddings in '{COLLECTION_NAME}'.")


def create_client():
    """Connect using credentials supplied by the CLI or process environment."""
    import os
    from qdrant_client import QdrantClient

    host = os.getenv("QDRANT_HOST")
    api_key = os.getenv("QDRANT_API_KEY")
    if not host or not api_key:
        raise ValueError("Set QDRANT_HOST and QDRANT_API_KEY in your project's .env file.")
    return QdrantClient(url=host, api_key=api_key)
