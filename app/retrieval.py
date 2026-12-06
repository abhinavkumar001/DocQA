"""Hybrid retrieval: vector search + BM25 keyword search, fused with Reciprocal Rank
Fusion (RRF), then re-scored by a cross-encoder reranker."""
import math
import re
from dataclasses import dataclass
from functools import lru_cache

from app import config
from app import database as db

TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion.

    Each ranking is a list of ids, best first. An item's fused score is the sum of
    1 / (k + rank) over every ranking it appears in. Items found by several
    retrievers float to the top, and raw scores never need to be compared.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


class BM25Index:
    """In-memory BM25 index over all chunks. Rebuilt lazily after uploads/deletes."""

    def __init__(self):
        self._bm25 = None
        self._chunks: list[dict] = []
        self._dirty = True

    def invalidate(self) -> None:
        self._dirty = True

    def _build(self) -> None:
        from rank_bm25 import BM25Okapi

        self._chunks = db.get_all_chunks()
        corpus = [tokenize(c["text"]) for c in self._chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None
        self._dirty = False

    def search(self, query: str, n: int, doc_ids: list[str] | None = None) -> list[str]:
        if self._dirty:
            self._build()
        if self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        allowed = set(doc_ids) if doc_ids else None
        ranked = sorted(zip(self._chunks, scores), key=lambda pair: pair[1], reverse=True)
        results: list[str] = []
        for chunk, score in ranked:
            if score <= 0:
                break
            if allowed is not None and chunk["doc_id"] not in allowed:
                continue
            results.append(chunk["id"])
            if len(results) >= n:
                break
        return results


class Reranker:
    """Cross-encoder: reads (question, passage) together and outputs a relevance score."""

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        raw = self.model.predict([(query, text) for text in texts])
        # Convert raw logits to a 0-1 probability-like score.
        return [1.0 / (1.0 + math.exp(-max(min(float(x), 30.0), -30.0))) for x in raw]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker(config.RERANKER_MODEL)


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    text: str
    score: float

    def to_source(self) -> dict:
        return {
            "id": self.chunk_id,
            "filename": self.filename,
            "page": self.page,
            "score": round(self.score, 3),
            "text": self.text,
        }


class Retriever:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.bm25 = BM25Index()

    def retrieve(
        self, query: str, doc_ids: list[str] | None = None, final_k: int | None = None
    ) -> list[RetrievedChunk]:
        from app.embeddings import get_embedder

        final_k = final_k or config.FINAL_TOP_K

        # 1) two independent searches
        query_vector = get_embedder().embed_query(query)
        vector_ids = self.vector_store.query(query_vector, config.VECTOR_TOP_K, doc_ids)
        keyword_ids = self.bm25.search(query, config.BM25_TOP_K, doc_ids)

        # 2) fuse the two rankings
        fused = rrf_fuse([vector_ids, keyword_ids])
        candidate_ids = [cid for cid, _ in fused[: config.RERANK_CANDIDATES]]
        if not candidate_ids:
            return []

        # 3) rerank candidates with the cross-encoder
        rows = db.get_chunks_by_ids(candidate_ids)
        candidates = [rows[cid] for cid in candidate_ids if cid in rows]
        if not candidates:
            return []
        scores = get_reranker().score(query, [row["text"] for row in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)

        return [
            RetrievedChunk(
                chunk_id=row["id"],
                doc_id=row["doc_id"],
                filename=row["filename"],
                page=row["page"],
                text=row["text"],
                score=score,
            )
            for row, score in ranked[:final_k]
        ]
