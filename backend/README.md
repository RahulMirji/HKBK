# HKBK Backend

FastAPI backend for the HKBK mobile RAG app. This backend ingests the markdown knowledge base, stores embeddings in Qdrant, retrieves the most relevant chunks for a question, and uses an LLM provider to produce a grounded answer.

## What Is Included

- `app/main.py` for the FastAPI app and routes
- `scripts/ingest_markdown.py` for one-time or repeat ingestion
- Section-aware markdown loading and chunking
- Qdrant vector storage
- Configurable LLM provider: `stub`, `gemini`, or `groq`

## Project Layout

```text
backend/
  app/
    config.py
    dependencies.py
    main.py
    schemas.py
    services/
  scripts/
    ingest_markdown.py
  tests/
    test_markdown_pipeline.py
  .env.example
  requirements.txt
```

## Setup

1. Create a virtual environment inside `backend/`.
2. Install the dependencies from `requirements.txt`.
3. Copy `.env.example` to `.env`.
4. Fill in your Qdrant and LLM credentials.

Example:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Ingest the Knowledge Base

By default, the backend ingests `../HKBK_College_Knowledge_Base.md`.

```bash
cd backend
python scripts/ingest_markdown.py --recreate-collection
```

## Run the API

```bash
cd backend
uvicorn app.main:app --reload
```

## Endpoints

- `GET /health`
- `POST /ingest`
- `POST /ask`

Example `POST /ask` payload:

```json
{
  "question": "What attendance is required for final exams?"
}
```

## Current Defaults

- Embeddings: `all-MiniLM-L6-v2`
- Vector DB: Qdrant
- LLM provider: `stub`

`stub` mode is useful while retrieval is being tuned. Switch to `gemini` or `groq` after you have API keys configured.
