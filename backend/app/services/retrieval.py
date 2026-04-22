from __future__ import annotations

from .embeddings import EmbeddingService
from .vector_store import SearchHit, VectorStore


class RetrievalService:
    def __init__(self, embedding_service: EmbeddingService, vector_store: VectorStore) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def search(self, question: str, limit: int) -> list[SearchHit]:
        query_vector = self.embedding_service.embed_query(question)
        return self.vector_store.search(query_vector=query_vector, limit=limit)
