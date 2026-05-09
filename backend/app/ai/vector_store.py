import logging
from typing import Any

from app.core.config import Settings

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._collection = None

    @property
    def collection(self):
        if self._collection is None:
            import chromadb

            if self.settings.chroma_host:
                client = chromadb.HttpClient(host=self.settings.chroma_host, port=self.settings.chroma_port)
            else:
                client = chromadb.PersistentClient(path=self.settings.chroma_path)
            self._collection = client.get_or_create_collection(self.settings.chroma_collection)
        return self._collection

    def upsert(self, *, article_id: str, embedding: list[float], document: str, metadata: dict[str, Any]) -> None:
        try:
            self.collection.upsert(
                ids=[article_id],
                embeddings=[embedding],
                documents=[document],
                metadatas=[metadata],
            )
        except Exception as exc:
            logger.warning("Unable to upsert vector for article %s: %s", article_id, exc)

    def query(self, *, embedding: list[float], limit: int = 6, tickers: list[str] | None = None) -> list[dict]:
        try:
            result = self.collection.query(query_embeddings=[embedding], n_results=limit * 3 if tickers else limit)
        except Exception as exc:
            logger.warning("Vector query failed: %s", exc)
            return []

        rows = []
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0] if result.get("distances") else [None] * len(ids)
        wanted = {ticker.upper() for ticker in tickers or []}
        for article_id, document, metadata, distance in zip(ids, documents, metadatas, distances, strict=False):
            metadata = metadata or {}
            if wanted and not (wanted & set((metadata.get("tickers") or "").split(","))):
                continue
            rows.append({"id": article_id, "document": document, "metadata": metadata or {}, "distance": distance})
        return rows[:limit]
