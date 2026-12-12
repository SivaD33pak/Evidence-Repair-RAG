"""Document ingestion, listing, chunk inspection, and deletion API routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.api.dependencies import (
    get_bm25_service,
    get_embedding_service,
    get_vector_store,
)
from backend.app.config import Settings, get_settings
from backend.app.database import get_db
from backend.app.models.chunk import Chunk
from backend.app.models.document import Document
from backend.app.schemas.chunk import ChunkResponse
from backend.app.schemas.document import (
    DocumentChunksResponse,
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentSummary,
)
from backend.app.services import document_service
from backend.app.services.bm25_service import BM25Service
from backend.app.services.document_service import DocumentNotFoundError
from backend.app.services.embedding_service import EmbeddingError, EmbeddingService
from backend.app.services.ingestion_service import (
    EmptyFileError,
    IngestionError,
    TextExtractionError,
    UnsupportedFileError,
)
from backend.app.services.vector_store import VectorStore, VectorStoreError

router = APIRouter(prefix="/documents", tags=["Documents"])


def _to_document_summary(document: Document) -> DocumentSummary:
    """Map a Document ORM instance to a DocumentSummary schema."""
    return DocumentSummary(
        document_id=document.id,
        document_name=document.document_name,
        file_type=document.file_type,
        file_size_bytes=document.file_size_bytes,
        page_count=document.page_count,
        chunk_count=document.chunk_count,
        ingestion_status=document.ingestion_status,
        created_at=document.created_at,
    )


def _to_chunk_response(chunk: Chunk) -> ChunkResponse:
    """Map a Chunk ORM instance to a ChunkResponse schema."""
    return ChunkResponse(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        document_name=chunk.document_name,
        chunk_index=chunk.chunk_index,
        page_number=chunk.page_number,
        text=chunk.text,
    )


@router.post(
    "/upload",
    response_model=DocumentSummary,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: Annotated[UploadFile, File(...)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    bm25_service: Annotated[BM25Service, Depends(get_bm25_service)],
) -> DocumentSummary:
    """Upload a PDF or TXT document, extract text, chunk, embed, and index it."""
    file_bytes = await file.read()
    try:
        document = document_service.ingest_document(
            db=db,
            filename=file.filename,
            file_bytes=file_bytes,
            settings=settings,
            embedding_service=embedding_service,
            vector_store=vector_store,
            bm25_service=bm25_service,
        )
    except (UnsupportedFileError, EmptyFileError, TextExtractionError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except IngestionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return _to_document_summary(document)


@router.get("", response_model=DocumentListResponse)
def list_documents(db: Annotated[Session, Depends(get_db)]) -> DocumentListResponse:
    """List all ingested documents with metadata."""
    documents = document_service.list_documents(db)
    summaries = [_to_document_summary(doc) for doc in documents]
    return DocumentListResponse(documents=summaries, total=len(summaries))


@router.get("/{document_id}", response_model=DocumentSummary)
def get_document(
    document_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> DocumentSummary:
    """Return metadata for a single ingested document."""
    try:
        document = document_service.get_document(db, document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return _to_document_summary(document)


@router.get("/{document_id}/chunks", response_model=DocumentChunksResponse)
def get_document_chunks(
    document_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> DocumentChunksResponse:
    """Return all chunks with full source metadata for a document."""
    try:
        document, chunks = document_service.get_document_chunks(db, document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return DocumentChunksResponse(
        document_id=document.id,
        document_name=document.document_name,
        chunk_count=len(chunks),
        chunks=[_to_chunk_response(chunk) for chunk in chunks],
    )


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(
    document_id: str,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    bm25_service: Annotated[BM25Service, Depends(get_bm25_service)],
) -> DocumentDeleteResponse:
    """Delete an ingested document, its chunks, its vectors, and its stored file."""
    try:
        document_service.delete_document(
            db=db,
            document_id=document_id,
            settings=settings,
            vector_store=vector_store,
            bm25_service=bm25_service,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return DocumentDeleteResponse(
        document_id=document_id,
        deleted=True,
        message=f"Document '{document_id}' and its chunks were deleted.",
    )
