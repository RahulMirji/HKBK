from __future__ import annotations

import argparse
import sys
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings  # noqa: E402
from app.dependencies import get_rag_service  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest HKBK markdown into Qdrant.")
    parser.add_argument(
        "--source-path",
        default=None,
        help="Optional path to a markdown knowledge base file.",
    )
    parser.add_argument(
        "--recreate-collection",
        action="store_true",
        help="Delete and recreate the Qdrant collection before upserting chunks.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    rag_service = get_rag_service()

    source_path = Path(args.source_path) if args.source_path else settings.knowledge_base_path
    result = rag_service.ingest_markdown(
        source_path=source_path,
        recreate_collection=args.recreate_collection,
    )
    print(
        f"Ingested {result.chunks} chunks from {result.source_file} "
        f"into collection '{result.collection}'."
    )


if __name__ == "__main__":
    main()
