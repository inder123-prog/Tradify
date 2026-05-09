from datetime import UTC, datetime
from typing import Any

import httpx

from app.api.schemas import ArticleCreate
from app.core.config import Settings
from app.ingestion.mock_data import mock_articles


class NewsClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def fetch(self) -> list[ArticleCreate]:
        raise NotImplementedError

    @staticmethod
    def _parse_datetime(value: str | None) -> datetime:
        if not value:
            return datetime.now(UTC)
        normalized = value.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
        except ValueError:
            return datetime.now(UTC)


class MockNewsClient(NewsClient):
    async def fetch(self) -> list[ArticleCreate]:
        return [ArticleCreate(**item) for item in mock_articles()]


class GNewsClient(NewsClient):
    async def fetch(self) -> list[ArticleCreate]:
        if not self.settings.gnews_api_key:
            return []
        params = {
            "q": self.settings.news_query,
            "lang": "en",
            "country": "us",
            "max": min(self.settings.ingestion_page_size, 100),
            "apikey": self.settings.gnews_api_key,
        }
        async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
            response = await client.get("https://gnews.io/api/v4/search", params=params)
            response.raise_for_status()
            data = response.json()
        return [article for item in data.get("articles", []) if (article := self._normalize(item)) is not None]

    def _normalize(self, item: dict[str, Any]) -> ArticleCreate | None:
        if not item.get("url"):
            return None
        return ArticleCreate(
            title=item.get("title") or "Untitled",
            url=item.get("url"),
            source=(item.get("source") or {}).get("name") or "GNews",
            author=None,
            published_at=self._parse_datetime(item.get("publishedAt")),
            description=item.get("description"),
            content=item.get("content") or item.get("description"),
            image_url=item.get("image"),
            raw_payload=item,
        )


class AlphaVantageNewsClient(NewsClient):
    async def fetch(self) -> list[ArticleCreate]:
        if not self.settings.alpha_vantage_api_key:
            return []
        params = {
            "function": "NEWS_SENTIMENT",
            "topics": "technology,financial_markets,earnings",
            "sort": "LATEST",
            "limit": self.settings.ingestion_page_size,
            "apikey": self.settings.alpha_vantage_api_key,
        }
        async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
            response = await client.get("https://www.alphavantage.co/query", params=params)
            response.raise_for_status()
            data = response.json()
        return [article for item in data.get("feed", []) if (article := self._normalize(item)) is not None]

    def _normalize(self, item: dict[str, Any]) -> ArticleCreate | None:
        if not item.get("url"):
            return None
        published = item.get("time_published")
        parsed = None
        if published:
            try:
                parsed = datetime.strptime(published, "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
            except ValueError:
                parsed = None
        return ArticleCreate(
            title=item.get("title") or "Untitled",
            url=item.get("url"),
            source=item.get("source") or "Alpha Vantage",
            author=item.get("authors", [None])[0] if item.get("authors") else None,
            published_at=parsed or datetime.now(UTC),
            description=item.get("summary"),
            content=item.get("summary"),
            image_url=item.get("banner_image"),
            raw_payload=item,
        )
