from sqlalchemy.orm import Session

from app.db.models import Base
from app.db.session import engine


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def has_articles(db: Session) -> bool:
    from app.db.models import Article

    return db.query(Article.id).first() is not None
