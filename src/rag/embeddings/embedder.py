from functools import lru_cache

from fastembed import TextEmbedding


from rag.config import CACHE_DIR, MODEL_NAME


@lru_cache(maxsize=1)
def load_model():
    """Download the model on first use and reuse it for later paragraphs."""
    return TextEmbedding(model_name=MODEL_NAME, cache_dir=str(CACHE_DIR))


def generate_embedding(text):
    """Convert one paragraph into a list of numbers representing its meaning."""
    if not text.strip():
        raise ValueError("Cannot create an embedding for empty text.")

    model = load_model()
    vector = next(model.embed([text]))
    return vector.tolist()

