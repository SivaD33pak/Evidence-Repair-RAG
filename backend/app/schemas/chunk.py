"""Pydantic schemas for document chunks."""

from pydantic import BaseModel, ConfigDict


class ChunkResponse(BaseModel):
    """Serialized chunk metadata and text returned by API endpoints."""

    model_config = ConfigDict(from_attributes=True)

    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int
    page_number: int | None = None
    text: str
