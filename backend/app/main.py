from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings, get_settings
from .dependencies import get_rag_service
from .schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SourceChunk,
)
from .services.rag import RAGService


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, debug=settings.debug)

    allow_all_origins = settings.allowed_origins == ["*"]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=not allow_all_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
        return HealthResponse(
            status="ok",
            app_name=settings.app_name,
            environment=settings.app_env,
            llm_provider=settings.llm_provider,
            qdrant_configured=bool(settings.qdrant_url),
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(
        request: IngestRequest,
        rag_service: RAGService = Depends(get_rag_service),
        settings: Settings = Depends(get_settings),
    ) -> IngestResponse:
        try:
            source_path = Path(request.source_path) if request.source_path else settings.knowledge_base_path
            result = rag_service.ingest_markdown(
                source_path=source_path,
                recreate_collection=request.recreate_collection,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return IngestResponse(
            status="ok",
            source_file=result.source_file,
            sections=result.sections,
            chunks=result.chunks,
            collection=result.collection,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(
        request: AskRequest,
        rag_service: RAGService = Depends(get_rag_service),
        settings: Settings = Depends(get_settings),
    ) -> AskResponse:
        try:
            answer, hits = rag_service.answer_question(
                question=request.question,
                top_k=request.top_k,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        sources = [
            SourceChunk(
                title_path=hit.title_path,
                source_file=hit.source_file,
                section=hit.section,
                subsection=hit.subsection,
                score=hit.score,
                text=hit.text,
            )
            for hit in hits
        ]

        return AskResponse(
            answer=answer,
            provider=settings.llm_provider,
            sources=sources,
        )

    return app


app = create_app()
