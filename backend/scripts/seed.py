import asyncio

from app.core.config import get_settings
from app.db.init_db import init_db
from app.db.session import SessionLocal
from app.ingestion.service import IngestionService


async def main() -> None:
    settings = get_settings()
    init_db()
    with SessionLocal() as db:
        stats = await IngestionService(settings, db).run()
    print(stats)


if __name__ == "__main__":
    asyncio.run(main())
