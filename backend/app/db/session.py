"""Purpose: create PostgreSQL connections and provide request-scoped sessions."""
from collections.abc import Generator
from functools import lru_cache

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create one pooled engine; fail with a safe message if DB config is absent."""
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="Database is not configured.")
    return create_engine(settings.database_url, pool_pre_ping=True)


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Return the process-wide factory while each request gets its own session."""
    return sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """Yield a request-scoped session and always close it after the response."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()
