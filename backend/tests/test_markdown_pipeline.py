from __future__ import annotations

from pathlib import Path
import unittest

from backend.app.services.chunking import chunk_sections
from backend.app.services.markdown_loader import load_markdown_sections


REPO_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE_PATH = REPO_ROOT / "HKBK_College_Knowledge_Base.md"


class MarkdownPipelineTests(unittest.TestCase):
    def test_load_markdown_sections_extracts_structure(self) -> None:
        sections = load_markdown_sections(KNOWLEDGE_BASE_PATH)

        self.assertGreater(len(sections), 5)
        self.assertTrue(
            any("Academics & Departments" in section.section for section in sections)
        )
        self.assertTrue(
            any(
                section.subsection == "Minimum Attendance Requirement"
                for section in sections
            )
        )

    def test_chunk_sections_produces_source_aware_chunks(self) -> None:
        sections = load_markdown_sections(KNOWLEDGE_BASE_PATH)
        chunks = chunk_sections(sections, chunk_size=700, overlap=120)

        self.assertGreater(len(chunks), len(sections))
        self.assertTrue(all(chunk.source_file == KNOWLEDGE_BASE_PATH.name for chunk in chunks))
        self.assertTrue(
            any(
                "Attendance & Disciplinary Policies" in chunk.title_path
                for chunk in chunks
            )
        )


if __name__ == "__main__":
    unittest.main()
