"""Local sentence embeddings (no API key needed)."""
from functools import lru_cache

from app import config

# BGE models are trained to expect this prefix on *queries* (not on documents).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        if "bge" in self.model_name.lower():
            query = BGE_QUERY_PREFIX + query
        return self.model.encode(query, normalize_embeddings=True).tolist()


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder(config.EMBEDDING_MODEL)
