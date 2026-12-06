"""Thin wrapper around ChromaDB (persistent, cosine distance)."""


class VectorStore:
    def __init__(self, path):
        import chromadb

        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            name="chunks", metadata={"hnsw:space": "cosine"}
        )

    def add(self, ids: list[str], embeddings: list[list[float]], metadatas: list[dict]) -> None:
        batch = 500  # keep well under Chroma's max batch size
        for start in range(0, len(ids), batch):
            end = start + batch
            self.collection.add(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )

    def query(self, embedding: list[float], n: int, doc_ids: list[str] | None = None) -> list[str]:
        """Return the ids of the n nearest chunks (optionally within given documents)."""
        total = self.collection.count()
        if total == 0:
            return []
        kwargs = {}
        if doc_ids:
            kwargs["where"] = {"doc_id": {"$in": list(doc_ids)}}
        result = self.collection.query(
            query_embeddings=[embedding], n_results=min(n, total), **kwargs
        )
        return result["ids"][0]

    def delete_document(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": doc_id})
