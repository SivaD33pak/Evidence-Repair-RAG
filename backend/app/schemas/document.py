"""Pydantic schemas for document metadata and API responses."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from backend.app.schemas.chunk import ChunkResponse


class DocumentSummary(BaseModel):
    """Summary metadata for an ingested document."""

    model_config = ConfigDict(from_attributes=True)

    document_id: str
    document_name: str
    file_type: str
    file_size_bytes: int
    page_count: int | None = None
    chunk_count: int
    ingestion_status: str
    created_at: datetime


class DocumentListResponse(BaseModel):
    """Response payload for listing all ingested documents."""

    documents: list[DocumentSummary]
    total: int


class DocumentChunksResponse(BaseModel):
    """Response payload for inspecting all chunks of a document."""

    document_id: str
    document_name: str
    chunk_count: int
    chunks: list[ChunkResponse]


class DocumentDeleteResponse(BaseModel):
    """Response payload confirming document deletion."""

    document_id: str
    deleted: bool
    message: str
