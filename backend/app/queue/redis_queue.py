import json
from dataclasses import dataclass

import redis.asyncio as redis

from app.core.config import Settings


INGESTION_QUEUE = "finnews:ingestion"


@dataclass(frozen=True)
class QueueMessage:
    type: str
    payload: dict


class RedisQueue:
    def __init__(self, settings: Settings):
        self.client = redis.from_url(settings.redis_url, decode_responses=True)

    async def enqueue_ingestion(self) -> None:
        await self.client.rpush(INGESTION_QUEUE, json.dumps({"type": "ingest", "payload": {}}))

    async def next_message(self, timeout: int = 5) -> QueueMessage | None:
        item = await self.client.blpop(INGESTION_QUEUE, timeout=timeout)
        if not item:
            return None
        _, raw = item
        data = json.loads(raw)
        return QueueMessage(type=data["type"], payload=data.get("payload", {}))

    async def close(self) -> None:
        await self.client.aclose()
