"""Pydantic schemas for grounded RAG answer generation and source citations."""

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.config import validate_hybrid_weights
from backend.app.schemas.retrieval import RetrievalResult


class SourceCitation(BaseModel):
    """Structured source citation linked to a retrieved document chunk."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None = None
    chunk_index: int | None = None
    citation_text: str


class GenerationRequest(BaseModel):
    """Request payload for grounded RAG answer generation."""

    query: str
    top_k: int | None = Field(default=None, gt=0)
    strategy: str = "vector"
    dense_weight: float | None = Field(default=None, ge=0.0)
    bm25_weight: float | None = Field(default=None, ge=0.0)
    rrf_constant: int | None = Field(default=None, gt=0)
    rerank: bool | None = None
    initial_top_k: int | None = Field(default=None, gt=0)
    use_extractive_fallback: bool = True

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        """Reject empty or whitespace-only questions."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query must not be empty or whitespace-only.")
        return stripped

    @field_validator("strategy")
    @classmethod
    def normalize_strategy(cls, value: str) -> str:
        """Normalize and reject blank strategy names."""
        stripped = value.strip().lower()
        if not stripped:
            raise ValueError("strategy must not be empty or whitespace-only.")
        return stripped

    @model_validator(mode="after")
    def validate_weights_not_both_zero(self) -> "GenerationRequest":
        """Reject explicit weights when both dense_weight and bm25_weight are zero."""
        if self.dense_weight is not None and self.bm25_weight is not None:
            validate_hybrid_weights(self.dense_weight, self.bm25_weight)
        return self


class GenerationResponse(BaseModel):
    """Response payload containing generated or fallback answer, citations, and evidence."""

    query: str
    answer: str
    sources: list[SourceCitation]
    retrieval_results: list[RetrievalResult]
    generation_model: str
    fallback_used: bool
    reranked: bool = False
    reranker_model: str | None = None
    error_message: str | None = None
    notice: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
