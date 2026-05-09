from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, HttpUrl


class ArticleBase(BaseModel):
    title: str
    url: HttpUrl | str
    source: str
    author: str | None = None
    published_at: datetime
    description: str | None = None
    content: str | None = None
    image_url: HttpUrl | str | None = None


class ArticleCreate(ArticleBase):
    raw_payload: dict[str, Any] = Field(default_factory=dict)


class ArticleOut(ArticleBase):
    id: str
    summary: str | None = None
    sentiment_label: str
    sentiment_score: float
    tickers: list[str]
    companies: list[str]
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class NewsResponse(BaseModel):
    items: list[ArticleOut]
    count: int


class SentimentResponse(BaseModel):
    symbol: str
    sentiment_label: str
    sentiment_score: float
    article_count: int
    bullish_count: int
    bearish_count: int
    neutral_count: int


class TrendingTicker(BaseModel):
    symbol: str
    mentions: int
    sentiment_score: float
    sentiment_label: str


class AskAiRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    tickers: list[str] | None = None
    limit: int = Field(default=6, ge=1, le=12)


class AskAiCitation(BaseModel):
    article_id: str
    title: str
    source: str
    url: str
    published_at: datetime


class AskAiResponse(BaseModel):
    answer: str
    citations: list[AskAiCitation]


class IngestionResponse(BaseModel):
    fetched: int
    inserted: int
    updated: int
    skipped: int
    mode: str
