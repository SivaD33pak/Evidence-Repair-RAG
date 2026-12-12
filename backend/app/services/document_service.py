"""Service layer coordinating document ingestion, inspection, and deletion."""

import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import Settings
from backend.app.models.chunk import Chunk
from backend.app.models.document import Document
from backend.app.services.bm25_service import BM25Service
from backend.app.services.chunking_service import chunk_segments
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.ingestion_service import (
    delete_stored_file,
    extract_text_segments,
    validate_and_store_upload,
)
from backend.app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


class DocumentNotFoundError(Exception):
    """Raised when a requested document_id does not exist."""


def rebuild_bm25_index(db: Session, bm25_service: BM25Service) -> int:
    """Rebuild the in-memory BM25 index from all persisted SQLite chunks."""
    stmt = select(Chunk).order_by(Chunk.document_id.asc(), Chunk.chunk_index.asc())
    all_chunks = list(db.scalars(stmt).all())
    bm25_service.build_bm25_index(all_chunks)
    return len(all_chunks)


def ingest_document(
    db: Session,
    filename: str | None,
    file_bytes: bytes,
    settings: Settings,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    bm25_service: BM25Service | None = None,
) -> Document:
    """Validate, store, extract, chunk, embed, index, and persist a document."""
    document_id, safe_name, file_type, stored_path = validate_and_store_upload(
        filename=filename,
        file_bytes=file_bytes,
        upload_dir=settings.upload_directory,
    )

    resolved_embedder = embedding_service or EmbeddingService(model_name=settings.embedding_model)
    resolved_store = vector_store or VectorStore(
        persist_directory=settings.vector_database_path,
        collection_name=settings.chroma_collection_name,
    )

    try:
        segments, page_count = extract_text_segments(stored_path, file_type)
        chunk_items = chunk_segments(
            segments=segments,
            document_id=document_id,
            document_name=safe_name,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        embeddings = resolved_embedder.embed_documents([item.text for item in chunk_items])

        document = Document(
            id=document_id,
            document_name=safe_name,
            file_type=file_type,
            file_path=str(stored_path),
            file_size_bytes=len(file_bytes),
            page_count=page_count,
            chunk_count=len(chunk_items),
            ingestion_status="completed",
        )
        chunk_models = [
            Chunk(
                id=item.chunk_id,
                document_id=item.document_id,
                document_name=item.document_name,
                chunk_index=item.chunk_index,
                page_number=item.page_number,
                text=item.text,
            )
            for item in chunk_items
        ]

        db.add(document)
        db.add_all(chunk_models)
        db.flush()

        resolved_store.add_chunks(chunk_items, embeddings)

        db.commit()
        db.refresh(document)
        if bm25_service is not None:
            rebuild_bm25_index(db, bm25_service)
        return document
    except Exception:
        db.rollback()
        try:
            resolved_store.delete_document(document_id)
        except Exception:
            logger.warning(
                "Failed best-effort vector cleanup for rolled-back document '%s'.",
                document_id,
                exc_info=True,
            )
        delete_stored_file(stored_path, settings.upload_directory)
        raise


def list_documents(db: Session) -> list[Document]:
    """Return all ingested documents ordered newest first."""
    stmt = select(Document).order_by(Document.created_at.desc())
    return list(db.scalars(stmt).all())


def get_document(db: Session, document_id: str) -> Document:
    """Return a single document by ID or raise DocumentNotFoundError."""
    document = db.get(Document, document_id)
    if document is None:
        raise DocumentNotFoundError(f"Document '{document_id}' not found.")
    return document


def get_document_chunks(db: Session, document_id: str) -> tuple[Document, list[Chunk]]:
    """Return a document and its ordered chunks, or raise DocumentNotFoundError."""
    document = get_document(db, document_id)
    stmt = (
        select(Chunk)
        .where(Chunk.document_id == document_id)
        .order_by(Chunk.chunk_index.asc())
    )
    chunks = list(db.scalars(stmt).all())
    return document, chunks


def delete_document(
    db: Session,
    document_id: str,
    settings: Settings,
    vector_store: VectorStore | None = None,
    bm25_service: BM25Service | None = None,
) -> None:
    """Delete a document, its database chunks, its vectors, and its stored file."""
    document = get_document(db, document_id)
    file_path = document.file_path

    resolved_store = vector_store or VectorStore(
        persist_directory=settings.vector_database_path,
        collection_name=settings.chroma_collection_name,
    )

    try:
        db.delete(document)
        db.flush()
        resolved_store.delete_document(document_id)
        db.commit()
    except Exception:
        db.rollback()
        raise

    if bm25_service is not None:
        rebuild_bm25_index(db, bm25_service)
    delete_stored_file(file_path, settings.upload_directory)
