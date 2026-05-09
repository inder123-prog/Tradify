import asyncio
import logging

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.init_db import init_db
from app.db.session import SessionLocal
from app.ingestion.scheduler import IngestionScheduler
from app.ingestion.service import IngestionService
from app.queue.redis_queue import RedisQueue


async def main() -> None:
    settings = get_settings()
    configure_logging(settings)
    init_db()

    scheduler = IngestionScheduler(settings)
    scheduler.start()
    queue = RedisQueue(settings)
    logging.info("Ingestion worker started")

    try:
        while True:
            message = await queue.next_message(timeout=5)
            if message is None:
                continue
            if message.type == "ingest":
                with SessionLocal() as db:
                    await IngestionService(settings, db).run()
    finally:
        await queue.close()
        await scheduler.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
