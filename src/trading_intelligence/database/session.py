from collections.abc import Generator

from sqlalchemy.orm import Session, sessionmaker

from trading_intelligence.database.connection import get_engine


def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """Yield one database session per API request."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()
