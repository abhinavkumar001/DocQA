"""Pre-download the embedding and reranker models so the first upload is fast.

Usage:  python scripts/download_models.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.retrieval import get_reranker  # noqa: E402

print(f"Downloading embedding model: {config.EMBEDDING_MODEL}")
get_embedder()
print(f"Downloading reranker model:  {config.RERANKER_MODEL}")
get_reranker()
print("Done. Models are cached locally.")
