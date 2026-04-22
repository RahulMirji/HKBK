from __future__ import annotations

from functools import lru_cache

from .config import Settings, get_settings
from .services.embeddings import EmbeddingService
from .services.llm import LLMService
from .services.rag import RAGService
from .services.retrieval import RetrievalService
from .services.vector_store import VectorStore


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    settings = get_settings()
    return EmbeddingService(model_name=settings.embedding_model_name)


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    settings = get_settings()
    return VectorStore(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        collection_name=settings.qdrant_collection,
    )


@lru_cache(maxsize=1)
def get_retrieval_service() -> RetrievalService:
    return RetrievalService(
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store(),
    )


@lru_cache(maxsize=1)
def get_llm_service() -> LLMService:
    settings = get_settings()
    return LLMService(settings=settings)


@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    settings: Settings = get_settings()
    return RAGService(
        settings=settings,
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store(),
        retrieval_service=get_retrieval_service(),
        llm_service=get_llm_service(),
    )
