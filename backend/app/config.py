from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KNOWLEDGE_BASE_PATH = REPO_ROOT / "HKBK_College_Knowledge_Base.md"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "HKBK RAG API"
    app_env: str = "development"
    debug: bool = False

    knowledge_base_path: Path = DEFAULT_KNOWLEDGE_BASE_PATH
    chunk_size: int = Field(default=1000, ge=300, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)

    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_vector_size: int = Field(default=384, ge=16)

    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "hkbk_knowledge_base"
    retrieval_top_k: int = Field(default=4, ge=1, le=10)

    llm_provider: Literal["stub", "gemini", "groq"] = "stub"
    request_timeout_seconds: float = Field(default=30.0, gt=1.0, le=120.0)

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"

    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"

    cors_allowed_origins: str = "*"

    @field_validator("knowledge_base_path", mode="before")
    @classmethod
    def _resolve_knowledge_base_path(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = (REPO_ROOT / path).resolve()
        return path

    @property
    def allowed_origins(self) -> list[str]:
        raw = self.cors_allowed_origins.strip()
        if not raw or raw == "*":
            return ["*"]
        return [item.strip() for item in raw.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
