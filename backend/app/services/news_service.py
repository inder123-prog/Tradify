from sqlalchemy.orm import Session

from app.repositories.articles import ArticleRepository


class NewsService:
    def __init__(self, db: Session):
        self.repository = ArticleRepository(db)

    def news(self, *, limit: int, offset: int, ticker: str | None, q: str | None):
        return self.repository.list_news(limit=limit, offset=offset, ticker=ticker, q=q)

    def ticker_news(self, symbol: str, *, limit: int):
        return self.repository.by_ticker(symbol, limit=limit)

    def sentiment(self, symbol: str):
        return self.repository.sentiment_for(symbol)

    def trending(self, *, limit: int):
        return self.repository.trending(limit=limit)
