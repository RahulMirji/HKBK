from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .markdown_loader import MarkdownSection


@dataclass(slots=True)
class Chunk:
    text: str
    source_file: str
    document_title: str
    section: str
    subsection: str | None
    title_path: str
    chunk_index: int


def _find_split_point(text: str, start: int, proposed_end: int, minimum: int) -> int:
    if proposed_end >= len(text):
        return len(text)

    window = text[start:proposed_end]
    candidate_offsets = [
        window.rfind("\n\n"),
        window.rfind("\n"),
        window.rfind(". "),
        window.rfind(" "),
    ]

    for offset in candidate_offsets:
        if offset >= minimum:
            return start + offset + 1

    return proposed_end


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    normalized = text.strip()
    if not normalized:
        return []

    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    minimum = max(int(chunk_size * 0.6), 1)

    while start < len(normalized):
        proposed_end = min(start + chunk_size, len(normalized))
        end = _find_split_point(normalized, start, proposed_end, minimum)
        if end <= start:
            end = proposed_end

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(normalized):
            break

        start = max(end - overlap, start + 1)

    return chunks


def chunk_sections(
    sections: Iterable[MarkdownSection],
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []

    for section in sections:
        prefix = f"{section.document_title}\n{section.title_path}\n\n"
        full_text = prefix + section.content.strip()

        for chunk_index, text in enumerate(split_text(full_text, chunk_size, overlap)):
            chunks.append(
                Chunk(
                    text=text,
                    source_file=section.source_file,
                    document_title=section.document_title,
                    section=section.section,
                    subsection=section.subsection,
                    title_path=section.title_path,
                    chunk_index=chunk_index,
                )
            )

    return chunks
