"""FastAPI application entry point for Evidence-Repair RAG."""

import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api import (
    agentic,
    datasets,
    documents,
    experiments,
    generation,
    repair,
    retrieval,
)
from backend.app.api.dependencies import get_bm25_service
from backend.app.config import settings
from backend.app.database import SessionLocal, get_db, init_db
from backend.app.services.document_service import rebuild_bm25_index


def configure_logging(level_name: str) -> None:
    """Configure consistent application-wide logging."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
    """Initialize storage directories, database tables, and BM25 index on startup."""
    logger.info("Starting %s backend...", settings.app_name)
    settings.ensure_directories()
    init_db()

    bm25_provider = fastapi_app.dependency_overrides.get(get_bm25_service, get_bm25_service)
    bm25_service = bm25_provider()
    db_override = fastapi_app.dependency_overrides.get(get_db)
    if db_override is not None:
        db_gen = db_override()
        db = next(db_gen)
        try:
            indexed_count = rebuild_bm25_index(db, bm25_service)
        finally:
            db_gen.close()
    else:
        with SessionLocal() as db:
            indexed_count = rebuild_bm25_index(db, bm25_service)

    logger.info("Backend initialization complete (BM25 indexed %d chunk(s)).", indexed_count)
    yield
    logger.info("Shutting down %s backend.", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Modular local RAG question-answering and retrieval evaluation platform.",
    lifespan=lifespan,
)


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    """Return consistent JSON error payloads for HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "http_error", "detail": exc.detail},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return clear JSON payloads when request validation fails."""
    return JSONResponse(
        status_code=422,
        content={"error": "validation_error", "detail": jsonable_encoder(exc.errors())},
    )


@app.exception_handler(SQLAlchemyError)
async def sqlalchemy_exception_handler(
    _request: Request, exc: SQLAlchemyError
) -> JSONResponse:
    """Log database errors and return a safe 503 JSON response."""
    logger.exception("Database operation failed: %s", exc)
    return JSONResponse(
        status_code=503,
        content={
            "error": "database_error",
            "detail": "A database error occurred while processing the request.",
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Log unexpected server errors and return a safe 500 JSON response."""
    logger.exception("Unhandled server error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "detail": "An unexpected internal error occurred.",
        },
    )


app.include_router(documents.router)
app.include_router(retrieval.router)
app.include_router(generation.router)
app.include_router(datasets.router)
app.include_router(experiments.router)
app.include_router(agentic.router)
app.include_router(repair.router)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "healthy"}
