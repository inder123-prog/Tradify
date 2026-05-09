import hashlib
import math

from app.core.config import Settings


class EmbeddingService:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def embed(self, text: str) -> list[float]:
        if not self.settings.mock_mode and self.settings.openai_api_key:
            try:
                from openai import AsyncOpenAI

                client = AsyncOpenAI(api_key=self.settings.openai_api_key)
                response = await client.embeddings.create(model=self.settings.openai_embedding_model, input=text[:8000])
                return response.data[0].embedding
            except Exception:
                pass
        return self._deterministic_embedding(text)

    @staticmethod
    def _deterministic_embedding(text: str, dimensions: int = 384) -> list[float]:
        vector = [0.0] * dimensions
        words = text.lower().split()
        for word in words:
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [round(value / norm, 6) for value in vector]
