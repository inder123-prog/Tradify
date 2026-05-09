from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.init_db import has_articles, init_db
from app.db.session import SessionLocal
from app.ingestion.scheduler import IngestionScheduler
from app.ingestion.service import IngestionService

settings = get_settings()
configure_logging(settings)
scheduler = IngestionScheduler(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if settings.mock_mode:
        with SessionLocal() as db:
            if not has_articles(db):
                await IngestionService(settings, db).run()
    scheduler.start()
    yield
    await scheduler.shutdown()


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)
