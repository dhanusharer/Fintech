"""
src/db/session.py
SQLAlchemy 2.x session factory supporting PostgreSQL primary and SQLite WAL local fallback.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Generator, Optional
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.core.config import settings


class Base(DeclarativeBase):
    """Declarative base for all Phase 3 persistent ORM models."""


_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker[Session]] = None
_active_db_url: Optional[str] = None


def _configure_sqlite_pragmas(engine: Engine) -> None:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_conn, _connection_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA synchronous=NORMAL;")
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.execute("PRAGMA busy_timeout=5000;")
        cursor.close()


def _create_engine_for_url(db_url: str) -> Engine:
    if db_url.startswith("sqlite"):
        engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            pool_pre_ping=True,
            future=True,
        )
        _configure_sqlite_pragmas(engine)
        return engine
    return create_engine(
        db_url,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
        future=True,
    )


def get_engine() -> Engine:
    """Return active SQLAlchemy engine, lazily initializing if needed."""
    global _engine, _SessionLocal, _active_db_url
    target_url = settings.effective_database_url()
    if _engine is None or _active_db_url != target_url:
        if _engine is not None:
            _engine.dispose()
        _engine = _create_engine_for_url(target_url)
        _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_engine, future=True)
        _active_db_url = target_url
        if settings.environment != "production":
            import src.db.models  # noqa: F401
            Base.metadata.create_all(bind=_engine)
    return _engine


def reset_database_engine(database_url: Optional[str] = None) -> Engine:
    """Rebind engine cleanly (used in isolated tests or runtime reconfiguration)."""
    global _engine, _SessionLocal, _active_db_url
    if database_url is not None:
        settings.database_url = database_url
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
    _active_db_url = None
    return get_engine()


def get_session_factory() -> sessionmaker[Session]:
    get_engine()
    assert _SessionLocal is not None
    return _SessionLocal


def init_db() -> None:
    """Create schema tables idempotently (dev/test bootstrap alongside Alembic migrations)."""
    import src.db.models  # noqa: F401
    engine = get_engine()
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy Session."""
    factory = get_session_factory()
    db = factory()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def db_session_scope() -> Generator[Session, None, None]:
    """Context manager for service scripts and CLI jobs."""
    factory = get_session_factory()
    db = factory()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_db_health() -> bool:
    """Execute lightweight SELECT 1 probe against configured relational store."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
