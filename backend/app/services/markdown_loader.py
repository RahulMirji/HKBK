from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class MarkdownSection:
    document_title: str
    section: str
    subsection: str | None
    content: str
    source_file: str

    @property
    def title_path(self) -> str:
        if self.subsection:
            return f"{self.section} > {self.subsection}"
        return self.section


def load_markdown_sections(path: Path) -> list[MarkdownSection]:
    if not path.exists():
        raise FileNotFoundError(f"Knowledge base file not found: {path}")

    lines = path.read_text(encoding="utf-8").splitlines()
    document_title = path.stem
    current_section = "Document"
    current_subsection: str | None = None
    buffer: list[str] = []
    sections: list[MarkdownSection] = []

    def flush() -> None:
        content = "\n".join(buffer).strip()
        if not content:
            buffer.clear()
            return

        sections.append(
            MarkdownSection(
                document_title=document_title,
                section=current_section,
                subsection=current_subsection,
                content=content,
                source_file=path.name,
            )
        )
        buffer.clear()

    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()

        if stripped == "***":
            continue

        if stripped.startswith("# "):
            document_title = stripped[2:].strip()
            continue

        if stripped.startswith("## "):
            flush()
            current_section = stripped[3:].strip()
            current_subsection = None
            continue

        if stripped.startswith("### "):
            flush()
            current_subsection = stripped[4:].strip()
            continue

        buffer.append(line)

    flush()
    return sections
