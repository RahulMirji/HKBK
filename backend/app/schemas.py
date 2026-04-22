from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    llm_provider: str
    qdrant_configured: bool


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)


class SourceChunk(BaseModel):
    title_path: str
    source_file: str
    section: str
    subsection: str | None = None
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    provider: str
    sources: list[SourceChunk]


class IngestRequest(BaseModel):
    source_path: str | None = None
    recreate_collection: bool = False


class IngestResponse(BaseModel):
    status: str
    source_file: str
    sections: int
    chunks: int
    collection: str
