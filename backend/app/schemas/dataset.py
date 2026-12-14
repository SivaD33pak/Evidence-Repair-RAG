"""Pydantic schemas for labeled evaluation datasets and questions."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Answerability = Literal["answerable", "unanswerable", "partially_answerable"]
FailureCategory = Literal[
    "keyword_mismatch",
    "semantic_retrieval_failure",
    "keyword_retrieval_failure",
    "ranking_failure",
    "multi_part_question",
    "insufficient_context",
    "potentially_unavailable",
    "none",
]
QuestionType = Literal[
    "factual",
    "paraphrase",
    "multi_part",
    "context_dependent",
    "unanswerable",
]
BenchmarkCategory = Literal[
    "direct_factual",
    "semantic_paraphrase",
    "keyword_mismatch",
    "multi_part",
    "surrounding_context",
    "multi_chunk_distributed",
    "unanswerable",
    "difficult_retrieval",
]


def _validate_non_empty_text(value: str, field_name: str) -> str:
    """Reject empty or whitespace-only text fields."""
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty or whitespace-only.")
    return stripped


def _normalize_optional_text(value: str | None) -> str | None:
    """Strip optional string values and collapse blank strings to None."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _normalize_relevant_chunk_ids(
    chunk_ids: list[str],
    *,
    allow_empty: bool = False,
) -> list[str]:
    """Validate, strip, and deduplicate relevant_chunk_ids preserving order."""
    if not chunk_ids:
        if allow_empty:
            return []
        raise ValueError("relevant_chunk_ids must contain at least one chunk ID.")

    normalized: list[str] = []
    seen: set[str] = set()
    for raw_id in chunk_ids:
        cleaned = raw_id.strip() if raw_id else ""
        if not cleaned:
            raise ValueError("relevant_chunk_ids must not contain empty chunk IDs.")
        if cleaned not in seen:
            seen.add(cleaned)
            normalized.append(cleaned)
    return normalized


class QuestionCreate(BaseModel):
    """Request payload for adding a labeled question to a dataset."""

    question_text: str
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    expected_answer: str | None = None
    answerability: Answerability = "answerable"
    failure_category: FailureCategory = "none"
    question_type: QuestionType | None = None
    document_collection_id: str | None = None
    benchmark_category: BenchmarkCategory | None = None

    @field_validator("question_text")
    @classmethod
    def validate_question_text(cls, value: str) -> str:
        """Reject empty or whitespace-only questions."""
        return _validate_non_empty_text(value, "question_text")

    @field_validator("expected_answer", "document_collection_id")
    @classmethod
    def normalize_optional_fields(cls, value: str | None) -> str | None:
        """Normalize optional text fields."""
        return _normalize_optional_text(value)

    @model_validator(mode="after")
    def validate_chunks_for_answerability(self) -> "QuestionCreate":
        """Require relevant chunks unless the question is marked unanswerable."""
        allow_empty = self.answerability == "unanswerable"
        self.relevant_chunk_ids = _normalize_relevant_chunk_ids(
            self.relevant_chunk_ids,
            allow_empty=allow_empty,
        )
        return self


class QuestionUpdate(BaseModel):
    """Request payload for updating an existing question or its evaluation labels."""

    question_text: str | None = None
    relevant_chunk_ids: list[str] | None = None
    expected_answer: str | None = None
    answerability: Answerability | None = None
    failure_category: FailureCategory | None = None
    question_type: QuestionType | None = None
    document_collection_id: str | None = None
    benchmark_category: BenchmarkCategory | None = None

    @field_validator("question_text")
    @classmethod
    def validate_question_text(cls, value: str | None) -> str | None:
        """Reject empty or whitespace-only questions when provided."""
        if value is None:
            return None
        return _validate_non_empty_text(value, "question_text")

    @field_validator("expected_answer", "document_collection_id")
    @classmethod
    def normalize_optional_fields(cls, value: str | None) -> str | None:
        """Normalize optional text fields."""
        return _normalize_optional_text(value)

    @field_validator("relevant_chunk_ids")
    @classmethod
    def validate_relevant_chunk_ids(cls, value: list[str] | None) -> list[str] | None:
        """Deduplicate chunk IDs when provided; service enforces answerability rules."""
        if value is None:
            return None
        return _normalize_relevant_chunk_ids(value, allow_empty=True)


class QuestionResponse(BaseModel):
    """Serialized evaluation question with ground-truth and preparation metadata."""

    model_config = ConfigDict(from_attributes=True)

    question_id: str
    dataset_id: str
    question_text: str
    relevant_chunk_ids: list[str]
    expected_answer: str | None = None
    answerability: Answerability = "answerable"
    failure_category: FailureCategory = "none"
    question_type: QuestionType | None = None
    document_collection_id: str | None = None
    benchmark_category: BenchmarkCategory | None = None
    created_at: datetime


class QuestionDeleteResponse(BaseModel):
    """Response payload confirming deletion of a dataset question."""

    dataset_id: str
    question_id: str
    deleted: bool
    message: str


class DatasetCreate(BaseModel):
    """Request payload for creating a new evaluation dataset."""

    dataset_name: str
    description: str | None = None
    document_collection_id: str | None = None

    @field_validator("dataset_name")
    @classmethod
    def validate_dataset_name(cls, value: str) -> str:
        """Reject empty or whitespace-only dataset names."""
        return _validate_non_empty_text(value, "dataset_name")

    @field_validator("description", "document_collection_id")
    @classmethod
    def normalize_optional_fields(cls, value: str | None) -> str | None:
        """Normalize optional string fields."""
        return _normalize_optional_text(value)


class DatasetSummary(BaseModel):
    """Summary metadata for a saved evaluation dataset."""

    model_config = ConfigDict(from_attributes=True)

    dataset_id: str
    dataset_name: str
    description: str | None = None
    document_collection_id: str | None = None
    question_count: int
    created_at: datetime


class DatasetListResponse(BaseModel):
    """Response payload for listing all evaluation datasets."""

    datasets: list[DatasetSummary]
    total: int


class DatasetDetailResponse(BaseModel):
    """Detailed dataset view including all labeled questions."""

    dataset_id: str
    dataset_name: str
    description: str | None = None
    document_collection_id: str | None = None
    question_count: int
    created_at: datetime
    questions: list[QuestionResponse]
