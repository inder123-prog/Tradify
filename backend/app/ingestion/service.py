import hashlib
import logging
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.ai.embeddings import EmbeddingService
from app.ai.extractors import extract_companies, extract_tickers
from app.ai.sentiment import FinbertSentimentAnalyzer
from app.ai.summarizer import ArticleSummarizer
from app.ai.vector_store import VectorStore
from app.api.schemas import ArticleCreate
from app.core.config import Settings
from app.ingestion.clients import AlphaVantageNewsClient, GNewsClient, MockNewsClient, NewsClient
from app.repositories.articles import ArticleRepository

logger = logging.getLogger(__name__)


@dataclass
class IngestionStats:
    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    mode: str = "mock"


class IngestionService:
    def __init__(self, settings: Settings, db: Session):
        self.settings = settings
        self.db = db
        self.repository = ArticleRepository(db)
        self.sentiment = FinbertSentimentAnalyzer(settings)
        self.summarizer = ArticleSummarizer(settings)
        self.embeddings = EmbeddingService(settings)
        self.vector_store = VectorStore(settings)

    async def run(self) -> IngestionStats:
        clients = self._clients()
        stats = IngestionStats(mode="mock" if self.settings.mock_mode else "live")
        seen_hashes: set[str] = set()

        for client in clients:
            try:
                articles = await client.fetch()
            except Exception as exc:
                logger.warning("News client %s failed: %s", client.__class__.__name__, exc)
                continue

            stats.fetched += len(articles)
            for payload in articles:
                content_hash = self.content_hash(payload)
                if content_hash in seen_hashes:
                    stats.skipped += 1
                    continue
                seen_hashes.add(content_hash)
                created, updated = await self._store(payload, content_hash)
                stats.inserted += int(created)
                stats.updated += int(updated)

        self.db.commit()
        logger.info("Ingestion complete: %s", stats)
        return stats

    async def _store(self, payload: ArticleCreate, content_hash: str) -> tuple[bool, bool]:
        text = " ".join(part for part in [payload.title, payload.description or "", payload.content or ""] if part)
        tickers = extract_tickers(text, self.settings.ticker_list)
        companies = extract_companies(text)
        sentiment = self.sentiment.analyze(text)
        summary = await self.summarizer.summarize(payload.title, payload.content or payload.description or "")

        result = self.repository.upsert(
            payload,
            content_hash=content_hash,
            summary=summary,
            sentiment_label=sentiment.label,
            sentiment_score=sentiment.score,
            tickers=tickers,
            companies=companies,
        )

        document = f"{payload.title}\n{summary}\n{payload.content or payload.description or ''}".strip()
        embedding = await self.embeddings.embed(document)
        self.vector_store.upsert(
            article_id=result.article.id,
            embedding=embedding,
            document=document,
            metadata={
                "title": result.article.title,
                "source": result.article.source,
                "url": result.article.url,
                "tickers": ",".join(result.article.tickers),
                "published_at": result.article.published_at.isoformat(),
            },
        )
        self.repository.set_embedding_id(result.article.id, result.article.id)
        return result.created, result.updated

    def _clients(self) -> list[NewsClient]:
        if self.settings.mock_mode:
            return [MockNewsClient(self.settings)]
        clients: list[NewsClient] = [GNewsClient(self.settings), AlphaVantageNewsClient(self.settings)]
        if not self.settings.gnews_api_key and not self.settings.alpha_vantage_api_key:
            logger.warning("No news API keys configured; falling back to mock news")
            return [MockNewsClient(self.settings)]
        return clients

    @staticmethod
    def content_hash(payload: ArticleCreate) -> str:
        source = f"{payload.url}|{payload.title}|{payload.source}|{payload.published_at.isoformat()}"
        return hashlib.sha256(source.encode("utf-8")).hexdigest()
