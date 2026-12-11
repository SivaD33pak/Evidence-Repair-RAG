"""Pydantic schemas for vector retrieval requests and results."""

from pydantic import BaseModel, Field, field_validator


class RetrievalResult(BaseModel):
    """Single retrieved passage with score, rank, and preserved source metadata."""

    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int | None = None
    page_number: int | None = None
    text: str
    rank: int = Field(ge=1)
    score: float
    score_type: str


class VectorSearchRequest(BaseModel):
    """Request payload for dense vector retrieval."""

    query: str
    top_k: int | None = Field(default=None, gt=0)

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        """Reject empty or whitespace-only search queries."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query must not be empty or whitespace-only.")
        return stripped


class VectorSearchResponse(BaseModel):
    """Response payload for dense vector retrieval."""

    query: str
    top_k: int
    strategy: str = "vector"
    results: list[RetrievalResult]
