"""SQLAlchemy database engine, session factory, and base model."""

import sqlite3
from collections.abc import Generator
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.config import settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


@event.listens_for(Engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
    """Ensure SQLite enforces foreign key constraints on every connection."""
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def _build_engine() -> Engine:
    """Create the SQLAlchemy engine using the configured DATABASE_URL."""
    db_url = settings.database_url
    connect_args: dict[str, object] = {}

    if db_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        if db_url.startswith("sqlite:///"):
            db_path = db_url.removeprefix("sqlite:///")
            if db_path and db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    return create_engine(db_url, connect_args=connect_args)


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


_COLUMN_MIGRATIONS: dict[str, list[tuple[str, str]]] = {
    "datasets": [
        ("document_collection_id", "VARCHAR(64)"),
    ],
    "questions": [
        ("expected_answer", "TEXT"),
        ("answerability", "VARCHAR(32) NOT NULL DEFAULT 'answerable'"),
        ("failure_category", "VARCHAR(64) NOT NULL DEFAULT 'none'"),
        ("question_type", "VARCHAR(32)"),
        ("document_collection_id", "VARCHAR(64)"),
        ("benchmark_category", "VARCHAR(64)"),
    ],
    "experiments": [
        ("rrf_constant", "INTEGER"),
    ],
    "experiment_results": [
        ("expected_answer", "TEXT"),
        ("answerability", "VARCHAR(32)"),
        ("failure_category", "VARCHAR(64)"),
        ("question_type", "VARCHAR(32)"),
        ("generated_answer", "TEXT"),
        ("answer_correctness", "FLOAT"),
        ("faithfulness", "FLOAT"),
        ("citation_correctness", "FLOAT"),
        ("abstention_result", "VARCHAR(32)"),
    ],
}


def ensure_schema_migrations(target_engine: Engine) -> None:
    """Safely add new nullable or defaulted columns to existing SQLite tables."""
    inspector = inspect(target_engine)
    existing_tables = set(inspector.get_table_names())

    with target_engine.begin() as conn:
        for table_name, columns in _COLUMN_MIGRATIONS.items():
            if table_name not in existing_tables:
                continue
            existing_cols = {col["name"] for col in inspector.get_columns(table_name)}
            for col_name, col_ddl in columns:
                if col_name not in existing_cols:
                    conn.execute(
                        text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl}")
                    )


def init_db() -> None:
    """Register ORM models, create missing tables, and migrate existing schema columns."""
    import backend.app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    ensure_schema_migrations(engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a database session and closes it safely."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
