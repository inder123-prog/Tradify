# AI Financial News Intelligence Platform

Production-oriented MVP for ingesting financial news, enriching it with AI, and serving a modern dashboard with semantic search and a RAG assistant.

## Stack

- Frontend: Next.js 15, React, Tailwind CSS
- Backend: FastAPI, SQLAlchemy, PostgreSQL
- Vector database: ChromaDB
- Queue/cache: Redis
- AI: FinBERT sentiment, OpenAI summaries/embeddings/chat with deterministic mock fallbacks
- News: GNews API, Alpha Vantage News API, seed/mock mode

## Repository layout

```text
backend/
  app/
    ai/              # FinBERT, OpenAI, extraction, vector-store adapters
    api/             # REST schemas and routers
    core/            # settings and logging
    db/              # SQLAlchemy models/session/init
    ingestion/       # news clients, normalizers, scheduler, seed data
    queue/           # Redis queue abstraction
    repositories/    # persistence layer
    services/        # application services and RAG assistant
  scripts/           # seed utilities
database/            # SQL schema
docs/                # API examples
frontend/            # Next.js dashboard
docker-compose.yml
```

## Quick start

1. Copy environment defaults:

   ```bash
   cp .env.example .env
   ```

2. Start the full stack:

   ```bash
   docker compose up --build
   ```

3. Open:

   - Frontend: http://localhost:3000
   - API docs: http://localhost:8000/docs

The app runs in `MOCK_MODE=true` by default, so it will seed example articles and produce deterministic summaries, embeddings, and assistant answers without external API keys.

## Running locally without Docker

Backend:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

For local non-Docker backend usage, set `DATABASE_URL`, `REDIS_URL`, and `CHROMA_PATH` in `.env` or export them before starting the API.

## Key API endpoints

- `GET /news` - latest enriched news, filter by `ticker` or `q`
- `GET /ticker/{symbol}` - ticker-specific article stream
- `GET /sentiment/{symbol}` - aggregate ticker sentiment
- `GET /trending` - trending tickers from recent articles
- `POST /ask-ai` - RAG assistant over stored/vectorized articles
- `POST /ingest/run` - trigger ingestion manually

See `docs/api-examples.md` for curl examples and response shapes.

## Environment

Important variables are documented in `.env.example`.

- Set `MOCK_MODE=false` and provide `GNEWS_API_KEY`, `ALPHA_VANTAGE_API_KEY`, and `OPENAI_API_KEY` to use live sources and OpenAI.
- Keep `ENABLE_SCHEDULER=true` only for one process. In Docker this is enabled on the worker service and disabled on the API service.
- `INGESTION_INTERVAL_SECONDS=300` fetches every five minutes.

## Database

The application creates tables on startup. The canonical SQL schema is also included at `database/schema.sql` for review or manual provisioning.

## Notes

- Deduplication uses a stable content hash derived from URL/title/source/published timestamp, with unique constraints on both URL and content hash.
- Chroma stores one document per article ID and is rebuilt opportunistically as articles are enriched.
- FinBERT is loaded lazily. If dependencies/models are unavailable or `MOCK_MODE=true`, a finance-oriented lexicon fallback is used.
