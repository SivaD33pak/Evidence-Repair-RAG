"""Pydantic schemas for grounded RAG answer generation and source citations."""

from pydantic import BaseModel, Field, field_validator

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
