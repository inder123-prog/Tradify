from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.schemas import (
    AskAiRequest,
    AskAiResponse,
    IngestionResponse,
    NewsResponse,
    SentimentResponse,
    TrendingTicker,
)
from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.ingestion.service import IngestionService
from app.services.ai_assistant import AiAssistantService
from app.services.news_service import NewsService

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/news", response_model=NewsResponse)
def get_news(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    ticker: str | None = None,
    q: str | None = None,
    db: Session = Depends(get_db),
) -> NewsResponse:
    items = NewsService(db).news(limit=limit, offset=offset, ticker=ticker.upper() if ticker else None, q=q)
    return NewsResponse(items=items, count=len(items))


@router.get("/ticker/{symbol}", response_model=NewsResponse)
def get_ticker(symbol: str, limit: int = Query(default=50, ge=1, le=100), db: Session = Depends(get_db)) -> NewsResponse:
    items = NewsService(db).ticker_news(symbol.upper(), limit=limit)
    return NewsResponse(items=items, count=len(items))


@router.get("/sentiment/{symbol}", response_model=SentimentResponse)
def get_sentiment(symbol: str, db: Session = Depends(get_db)) -> dict:
    return NewsService(db).sentiment(symbol.upper())


@router.get("/trending", response_model=list[TrendingTicker])
def get_trending(limit: int = Query(default=10, ge=1, le=25), db: Session = Depends(get_db)) -> list[dict]:
    return NewsService(db).trending(limit=limit)


@router.post("/ask-ai", response_model=AskAiResponse)
async def ask_ai(payload: AskAiRequest, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)) -> AskAiResponse:
    answer, citations = await AiAssistantService(settings, db).answer(
        payload.question,
        tickers=[ticker.upper() for ticker in payload.tickers] if payload.tickers else None,
        limit=payload.limit,
    )
    return AskAiResponse(answer=answer, citations=citations)


@router.post("/ingest/run", response_model=IngestionResponse)
async def run_ingestion(db: Session = Depends(get_db), settings: Settings = Depends(get_settings)) -> IngestionResponse:
    stats = await IngestionService(settings, db).run()
    return IngestionResponse(**stats.__dict__)
