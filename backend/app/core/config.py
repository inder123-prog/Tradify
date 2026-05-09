from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment and .env files."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "AI Financial News Intelligence"
    environment: Literal["local", "test", "production"] = "local"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000"

    database_url: str = "postgresql+psycopg://postgres:postgres@postgres:5432/finnews"
    redis_url: str = "redis://redis:6379/0"
    use_redis_queue: bool = True

    chroma_host: str | None = None
    chroma_port: int = 8000
    chroma_path: str = "/data/chroma"
    chroma_collection: str = "financial_articles"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    gnews_api_key: str | None = None
    alpha_vantage_api_key: str | None = None
    news_query: str = "stock market OR earnings OR semiconductor OR AI OR Federal Reserve"
    tracked_tickers: str = "NVDA,AMD,MSFT,AAPL,GOOGL,TSLA,META,AMZN,INTC,SMCI,AVGO"

    mock_mode: bool = True
    enable_scheduler: bool = True
    ingestion_interval_seconds: int = Field(default=300, ge=60)
    ingestion_page_size: int = Field(default=25, ge=1, le=100)

    request_timeout_seconds: float = Field(default=15.0, gt=0)

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def ticker_list(self) -> list[str]:
        return [ticker.strip().upper() for ticker in self.tracked_tickers.split(",") if ticker.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
