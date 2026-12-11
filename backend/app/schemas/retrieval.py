"""Pydantic schemas for vector retrieval and cross-encoder reranking."""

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
    original_rank: int | None = Field(default=None, ge=1)
    original_score: float | None = None
    original_score_type: str | None = None
    reranker_score: float | None = None
    reranked: bool = False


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


class RerankRequest(BaseModel):
    """Request payload for retrieval with optional Cross-Encoder reranking."""

    query: str
    initial_top_k: int | None = Field(default=None, gt=0)
    top_k: int | None = Field(default=None, gt=0)
    strategy: str = "vector"
    rerank: bool = True
    candidates: list[RetrievalResult] | None = None

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        """Reject empty or whitespace-only search queries."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query must not be empty or whitespace-only.")
        return stripped


class RerankResponse(BaseModel):
    """Response payload comparing original and reranked passage orderings."""

    query: str
    strategy: str = "vector"
    reranked: bool
    reranker_model: str | None = None
    initial_top_k: int
    top_k: int
    results: list[RetrievalResult]
