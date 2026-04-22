from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import Settings
from .chunking import chunk_sections
from .embeddings import EmbeddingService
from .llm import LLMService
from .markdown_loader import load_markdown_sections
from .retrieval import RetrievalService
from .vector_store import SearchHit, VectorStore


@dataclass(slots=True)
class IngestionResult:
    source_file: str
    sections: int
    chunks: int
    collection: str


class RAGService:
    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        retrieval_service: RetrievalService,
        llm_service: LLMService,
    ) -> None:
        self.settings = settings
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service

    def ingest_markdown(
        self,
        source_path: Path | None = None,
        recreate_collection: bool = False,
    ) -> IngestionResult:
        source = source_path or self.settings.knowledge_base_path
        sections = load_markdown_sections(source)
        chunks = chunk_sections(
            sections,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        vectors = self.embedding_service.embed_documents([chunk.text for chunk in chunks])

        if not vectors:
            raise RuntimeError("No chunks were generated from the knowledge base.")

        self.vector_store.ensure_collection(
            vector_size=len(vectors[0]),
            recreate=recreate_collection,
        )
        self.vector_store.upsert_chunks(chunks, vectors)

        return IngestionResult(
            source_file=source.name,
            sections=len(sections),
            chunks=len(chunks),
            collection=self.settings.qdrant_collection,
        )

    def answer_question(self, question: str, top_k: int | None = None) -> tuple[str, list[SearchHit]]:
        hits = self.retrieval_service.search(
            question=question,
            limit=top_k or self.settings.retrieval_top_k,
        )
        answer = self.llm_service.answer(question=question, contexts=hits)
        return answer, hits
