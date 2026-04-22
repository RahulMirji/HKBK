from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from uuid import NAMESPACE_URL, uuid5

from .chunking import Chunk


@dataclass(slots=True)
class SearchHit:
    text: str
    source_file: str
    section: str
    subsection: str | None
    title_path: str
    score: float


class VectorStore:
    def __init__(self, url: str | None, api_key: str | None, collection_name: str) -> None:
        self.url = url
        self.api_key = api_key
        self.collection_name = collection_name

    @cached_property
    def _qdrant(self):  # type: ignore[no-untyped-def]
        if not self.url:
            raise RuntimeError(
                "Qdrant is not configured. Set QDRANT_URL and QDRANT_API_KEY before ingestion."
            )

        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise RuntimeError(
                "qdrant-client is not installed. Install backend requirements before using Qdrant."
            ) from exc

        return QdrantClient(url=self.url, api_key=self.api_key)

    @cached_property
    def _models(self):  # type: ignore[no-untyped-def]
        try:
            from qdrant_client import models
        except ImportError as exc:
            raise RuntimeError(
                "qdrant-client is not installed. Install backend requirements before using Qdrant."
            ) from exc

        return models

    def ensure_collection(self, vector_size: int, recreate: bool = False) -> None:
        client = self._qdrant
        models = self._models

        exists = False
        try:
            client.get_collection(self.collection_name)
            exists = True
        except Exception as exc:  # noqa: BLE001
            if "404" not in str(exc) and "Not found" not in str(exc):
                raise

        if exists and recreate:
            client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

    def upsert_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk must have a corresponding embedding vector.")

        points = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            stable_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"{chunk.source_file}:{chunk.title_path}:{chunk.chunk_index}",
                )
            )
            points.append(
                self._models.PointStruct(
                    id=stable_id,
                    vector=vector,
                    payload={
                        "text": chunk.text,
                        "source_file": chunk.source_file,
                        "section": chunk.section,
                        "subsection": chunk.subsection,
                        "title_path": chunk.title_path,
                        "chunk_index": chunk.chunk_index,
                    },
                )
            )

        self._qdrant.upsert(collection_name=self.collection_name, points=points, wait=True)

    def search(self, query_vector: list[float], limit: int) -> list[SearchHit]:
        results = self._qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )

        points = getattr(results, "points", results)
        hits: list[SearchHit] = []
        for point in points:
            payload = point.payload or {}
            hits.append(
                SearchHit(
                    text=payload.get("text", ""),
                    source_file=payload.get("source_file", ""),
                    section=payload.get("section", ""),
                    subsection=payload.get("subsection"),
                    title_path=payload.get("title_path", ""),
                    score=float(point.score or 0.0),
                )
            )

        return hits
