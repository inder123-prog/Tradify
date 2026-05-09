import asyncio
import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from app.core.config import Settings
from app.db.session import SessionLocal
from app.ingestion.service import IngestionService
from app.queue.redis_queue import RedisQueue

logger = logging.getLogger(__name__)


class IngestionScheduler:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.scheduler = AsyncIOScheduler()
        self.queue = RedisQueue(settings) if settings.use_redis_queue else None

    def start(self) -> None:
        if not self.settings.enable_scheduler:
            logger.info("Ingestion scheduler disabled")
            return
        self.scheduler.add_job(
            self.trigger,
            "interval",
            seconds=self.settings.ingestion_interval_seconds,
            id="news-ingestion",
            replace_existing=True,
            next_run_time=None,
        )
        self.scheduler.start()
        asyncio.create_task(self.trigger())
        logger.info("Ingestion scheduler started")

    async def trigger(self) -> None:
        if self.queue:
            await self.queue.enqueue_ingestion()
            return
        with SessionLocal() as db:
            await IngestionService(self.settings, db).run()

    async def shutdown(self) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)
        if self.queue:
            await self.queue.close()
