"""Shared non-secret settings; credentials stay in the environment."""
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
with (PROJECT_ROOT / "config.yaml").open(encoding="utf-8") as config_file:
    SETTINGS = yaml.safe_load(config_file)

KNOWLEDGE_BASE = PROJECT_ROOT / "src" / "knowledge_base"
SNAPSHOT_PATH = PROJECT_ROOT / "embeddings_output.json"
CACHE_DIR = PROJECT_ROOT / ".cache" / "fastembed"
MODEL_NAME = SETTINGS["embeddings"]["model"]
VECTOR_SIZE = SETTINGS["embeddings"]["dimensions"]
COLLECTION_NAME = SETTINGS["vectordb"]["collection"]
GROQ_MODEL = SETTINGS["llm"]["model"]
RETRIEVAL_LIMIT = SETTINGS["retrieval"]["limit"]
PER_SOURCE_LIMIT = SETTINGS["retrieval"]["per_source_limit"]
RETRIEVAL_STRATEGY = SETTINGS["retrieval"]["strategy"]
HYBRID_CANDIDATE_LIMIT = SETTINGS["retrieval"]["candidate_limit"]
RRF_K = SETTINGS["retrieval"]["rrf_k"]
BM25_K1 = SETTINGS["retrieval"]["bm25_k1"]
BM25_B = SETTINGS["retrieval"]["bm25_b"]
