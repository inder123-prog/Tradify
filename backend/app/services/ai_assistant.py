from sqlalchemy.orm import Session

from app.ai.embeddings import EmbeddingService
from app.ai.vector_store import VectorStore
from app.api.schemas import AskAiCitation
from app.core.config import Settings
from app.db.models import Article


class AiAssistantService:
    def __init__(self, settings: Settings, db: Session):
        self.settings = settings
        self.db = db
        self.embeddings = EmbeddingService(settings)
        self.vector_store = VectorStore(settings)

    async def answer(self, question: str, *, tickers: list[str] | None = None, limit: int = 6) -> tuple[str, list[AskAiCitation]]:
        embedding = await self.embeddings.embed(question)
        matches = self.vector_store.query(embedding=embedding, limit=limit * 2, tickers=tickers)
        if tickers:
            wanted = {ticker.upper() for ticker in tickers}
            matches = [match for match in matches if wanted & set((match["metadata"].get("tickers") or "").split(","))]
        matches = matches[:limit]

        articles = [self.db.get(Article, match["id"]) for match in matches]
        articles = [article for article in articles if article is not None]
        if not articles:
            return "I do not have enough stored article context to answer that yet. Trigger ingestion or broaden the query.", []

        if not self.settings.mock_mode and self.settings.openai_api_key:
            answer = await self._openai_answer(question, articles)
        else:
            answer = self._fallback_answer(question, articles)

        citations = [
            AskAiCitation(
                article_id=article.id,
                title=article.title,
                source=article.source,
                url=article.url,
                published_at=article.published_at,
            )
            for article in articles
        ]
        return answer, citations

    async def _openai_answer(self, question: str, articles: list[Article]) -> str:
        from openai import AsyncOpenAI

        context = "\n\n".join(
            f"[{idx}] {article.title}\nSource: {article.source}\nTickers: {', '.join(article.tickers)}\nSummary: {article.summary}"
            for idx, article in enumerate(articles, start=1)
        )
        client = AsyncOpenAI(api_key=self.settings.openai_api_key)
        response = await client.chat.completions.create(
            model=self.settings.openai_model,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": "Answer as a financial news analyst using only the provided article context. Cite article numbers inline. Do not give investment advice.",
                },
                {"role": "user", "content": f"Question: {question}\n\nArticles:\n{context}"},
            ],
        )
        return response.choices[0].message.content.strip()

    @staticmethod
    def _fallback_answer(question: str, articles: list[Article]) -> str:
        dominant = {}
        for article in articles:
            for ticker in article.tickers:
                dominant.setdefault(ticker, []).append(article.sentiment_score)
        ticker_view = ", ".join(
            f"{ticker} {sum(scores) / len(scores):+.2f}" for ticker, scores in sorted(dominant.items())
        )
        bullets = " ".join(f"{idx}. {article.summary or article.title}" for idx, article in enumerate(articles[:4], start=1))
        return f"Based on the retrieved news for '{question}', sentiment signals are {ticker_view or 'mixed'}. Key context: {bullets}"
