"""Load the supported local text documents without contacting services."""
from pathlib import Path
from rag.config import KNOWLEDGE_BASE


def load_documents(directory=KNOWLEDGE_BASE):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Knowledge base folder not found: {directory}")
    return [
        {"source": path.name, "content": path.read_text(encoding="utf-8")}
        for path in sorted(directory.glob("*.txt"))
    ]
