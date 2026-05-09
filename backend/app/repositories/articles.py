from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import desc, or_, select
from sqlalchemy.orm import Session

from app.api.schemas import ArticleCreate
from app.db.models import Article


@dataclass(frozen=True)
class UpsertResult:
    article: Article
    created: bool
    updated: bool


class ArticleRepository:
    def __init__(self, db: Session):
        self.db = db

    def upsert(
        self,
        payload: ArticleCreate,
        *,
        content_hash: str,
        summary: str,
        sentiment_label: str,
        sentiment_score: float,
        tickers: list[str],
        companies: list[str],
    ) -> UpsertResult:
        article = self.db.scalar(
            select(Article).where(or_(Article.content_hash == content_hash, Article.url == str(payload.url)))
        )
        values = {
            "title": payload.title,
            "url": str(payload.url),
            "source": payload.source,
            "author": payload.author,
            "published_at": payload.published_at,
            "description": payload.description,
            "content": payload.content,
            "image_url": str(payload.image_url) if payload.image_url else None,
            "summary": summary,
            "sentiment_label": sentiment_label,
            "sentiment_score": sentiment_score,
            "tickers": sorted(set(tickers)),
            "companies": sorted(set(companies)),
            "raw_payload": payload.raw_payload,
            "content_hash": content_hash,
        }
        if article is None:
            article = Article(**values)
            self.db.add(article)
            self.db.flush()
            return UpsertResult(article=article, created=True, updated=False)

        changed = False
        for key, value in values.items():
            if getattr(article, key) != value:
                setattr(article, key, value)
                changed = True
        if changed:
            self.db.flush()
        return UpsertResult(article=article, created=False, updated=changed)

    def set_embedding_id(self, article_id: str, embedding_id: str) -> None:
        article = self.db.get(Article, article_id)
        if article:
            article.embedding_id = embedding_id
            self.db.flush()

    def list_news(self, *, limit: int = 50, offset: int = 0, ticker: str | None = None, q: str | None = None) -> list[Article]:
        query = select(Article).order_by(desc(Article.published_at)).offset(offset).limit(limit)
        if q:
            pattern = f"%{q}%"
            query = query.where(or_(Article.title.ilike(pattern), Article.description.ilike(pattern), Article.content.ilike(pattern)))
        rows = list(self.db.scalars(query))
        if ticker:
            ticker = ticker.upper()
            rows = [article for article in rows if ticker in article.tickers]
        return rows

    def by_ticker(self, symbol: str, *, limit: int = 50) -> list[Article]:
        return [article for article in self.list_news(limit=limit * 3) if symbol.upper() in article.tickers][:limit]

    def recent(self, *, hours: int = 72, limit: int = 500) -> list[Article]:
        since = datetime.now(UTC) - timedelta(hours=hours)
        return list(
            self.db.scalars(select(Article).where(Article.published_at >= since).order_by(desc(Article.published_at)).limit(limit))
        )

    def sentiment_for(self, symbol: str, *, hours: int = 168) -> dict:
        articles = [article for article in self.recent(hours=hours) if symbol.upper() in article.tickers]
        if not articles:
            return {
                "symbol": symbol.upper(),
                "sentiment_label": "neutral",
                "sentiment_score": 0.0,
                "article_count": 0,
                "bullish_count": 0,
                "bearish_count": 0,
                "neutral_count": 0,
            }
        score = sum(article.sentiment_score for article in articles) / len(articles)
        bullish = sum(1 for article in articles if article.sentiment_label == "bullish")
        bearish = sum(1 for article in articles if article.sentiment_label == "bearish")
        neutral = len(articles) - bullish - bearish
        return {
            "symbol": symbol.upper(),
            "sentiment_label": self._label(score),
            "sentiment_score": round(score, 4),
            "article_count": len(articles),
            "bullish_count": bullish,
            "bearish_count": bearish,
            "neutral_count": neutral,
        }

    def trending(self, *, hours: int = 48, limit: int = 10) -> list[dict]:
        articles = self.recent(hours=hours)
        buckets: dict[str, list[float]] = {}
        for article in articles:
            for ticker in article.tickers:
                buckets.setdefault(ticker, []).append(article.sentiment_score)

        rows = []
        for symbol, scores in buckets.items():
            avg = sum(scores) / len(scores)
            rows.append(
                {
                    "symbol": symbol,
                    "mentions": len(scores),
                    "sentiment_score": round(avg, 4),
                    "sentiment_label": self._label(avg),
                }
            )
        return sorted(rows, key=lambda row: (row["mentions"], abs(row["sentiment_score"])), reverse=True)[:limit]

    @staticmethod
    def _label(score: float) -> str:
        if score >= 0.15:
            return "bullish"
        if score <= -0.15:
            return "bearish"
        return "neutral"
