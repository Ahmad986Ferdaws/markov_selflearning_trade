from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, inspect
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import get_settings
from app.models.base import Base

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


class StaleSchemaError(SQLAlchemyError):
    """The database file was created by an older version and lacks a mapped column."""


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        url = get_settings().database_url
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        pool = {}
        if url.startswith("sqlite") and make_url(url).database in (None, "", ":memory:"):
            # an in-memory database lives in ONE connection: the default pool
            # would hand every thread (event loop, request workers) its own empty one
            pool["poolclass"] = StaticPool
        _engine = create_engine(url, connect_args=connect_args, **pool)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), autoflush=False, autocommit=False)
    return _SessionLocal


def init_db() -> None:
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    # create_all never alters an existing table: a file written before a column
    # was mapped used to start fine and then fail every query that names it
    inspector = inspect(engine)
    for table in Base.metadata.sorted_tables:
        live = {col["name"] for col in inspector.get_columns(table.name)}
        missing = [c.name for c in table.columns if c.name not in live]
        if missing:
            raise StaleSchemaError(
                f"table {table.name!r} lacks column(s) {', '.join(missing)}: the database "
                "predates this version. It is regenerable: delete it (or point DATABASE_URL "
                "elsewhere) and start again")


def get_db() -> Generator[Session, None, None]:
    db = get_session_factory()()
    try:
        yield db
    finally:
        db.close()
