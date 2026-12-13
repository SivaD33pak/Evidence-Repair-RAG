"""Pydantic schemas for vector, BM25, hybrid retrieval, and cross-encoder reranking."""

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.config import validate_hybrid_weights


def _validate_non_empty_query(value: str) -> str:
    """Reject empty or whitespace-only search queries."""
    stripped = value.strip()
    if not stripped:
        raise ValueError("Query must not be empty or whitespace-only.")
    return stripped


def _normalize_strategy(value: str) -> str:
    """Normalize and reject blank retrieval strategy names."""
    stripped = value.strip().lower()
    if not stripped:
        raise ValueError("strategy must not be empty or whitespace-only.")
    return stripped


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
    dense_score: float | None = None
    bm25_score: float | None = None
    normalized_dense_score: float | None = None
    normalized_bm25_score: float | None = None
    vector_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    vector_score: float | None = None
    weighted_hybrid_score: float | None = None
    rrf_score: float | None = None
    final_rank: int | None = Field(default=None, ge=1)
    retrieval_strategy: str | None = None


class VectorSearchRequest(BaseModel):
    """Request payload for dense vector retrieval."""

    query: str
    top_k: int | None = Field(default=None, gt=0)

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        """Reject empty or whitespace-only search queries."""
        return _validate_non_empty_query(value)


class VectorSearchResponse(BaseModel):
    """Response payload for dense vector retrieval."""

    query: str
    top_k: int
    strategy: str = "vector"
    results: list[RetrievalResult]


class SearchRequest(BaseModel):
    """Unified request payload for vector, BM25, and hybrid retrieval."""

    query: str
    strategy: str = "hybrid"
    top_k: int | None = Field(default=None, gt=0)
    initial_top_k: int | None = Field(default=None, gt=0)
    dense_weight: float | None = Field(default=None, ge=0.0)
    bm25_weight: float | None = Field(default=None, ge=0.0)
    rrf_constant: int | None = Field(default=None, gt=0)
    rerank: bool | None = None

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        """Reject empty or whitespace-only search queries."""
        return _validate_non_empty_query(value)

    @field_validator("strategy")
    @classmethod
    def normalize_strategy(cls, value: str) -> str:
        """Normalize and reject blank strategy names."""
        return _normalize_strategy(value)

    @model_validator(mode="after")
    def validate_weights_not_both_zero(self) -> "SearchRequest":
        """Reject explicit weights when both dense_weight and bm25_weight are zero."""
        if self.dense_weight is not None and self.bm25_weight is not None:
            validate_hybrid_weights(self.dense_weight, self.bm25_weight)
        return self


class SearchResponse(BaseModel):
    """Unified response payload across vector, BM25, and hybrid retrieval strategies."""

    query: str
    strategy: str
    top_k: int
    initial_top_k: int | None = None
    dense_weight: float | None = None
    bm25_weight: float | None = None
    rrf_constant: int | None = None
    reranked: bool
    reranker_model: str | None = None
    results: list[RetrievalResult]


class RerankRequest(BaseModel):
    """Request payload for retrieval with optional Cross-Encoder reranking."""

    query: str
    initial_top_k: int | None = Field(default=None, gt=0)
    top_k: int | None = Field(default=None, gt=0)
    strategy: str = "vector"
    dense_weight: float | None = Field(default=None, ge=0.0)
    bm25_weight: float | None = Field(default=None, ge=0.0)
    rrf_constant: int | None = Field(default=None, gt=0)
    rerank: bool = True
    candidates: list[RetrievalResult] | None = None

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        """Reject empty or whitespace-only search queries."""
        return _validate_non_empty_query(value)

    @field_validator("strategy")
    @classmethod
    def normalize_strategy(cls, value: str) -> str:
        """Normalize and reject blank strategy names."""
        return _normalize_strategy(value)

    @model_validator(mode="after")
    def validate_weights_not_both_zero(self) -> "RerankRequest":
        """Reject explicit weights when both dense_weight and bm25_weight are zero."""
        if self.dense_weight is not None and self.bm25_weight is not None:
            validate_hybrid_weights(self.dense_weight, self.bm25_weight)
        return self


class RerankResponse(BaseModel):
    """Response payload comparing original and reranked passage orderings."""

    query: str
    strategy: str = "vector"
    rrf_constant: int | None = None
    reranked: bool
    reranker_model: str | None = None
    initial_top_k: int
    top_k: int
    results: list[RetrievalResult]
