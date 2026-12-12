"""Pydantic schemas for labeled evaluation datasets and questions."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _validate_non_empty_text(value: str, field_name: str) -> str:
    """Reject empty or whitespace-only text fields."""
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty or whitespace-only.")
    return stripped


def _normalize_relevant_chunk_ids(chunk_ids: list[str]) -> list[str]:
    """Validate, strip, and deduplicate relevant_chunk_ids preserving order."""
    if not chunk_ids:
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
    relevant_chunk_ids: list[str] = Field(min_length=1)

    @field_validator("question_text")
    @classmethod
    def validate_question_text(cls, value: str) -> str:
        """Reject empty or whitespace-only questions."""
        return _validate_non_empty_text(value, "question_text")

    @field_validator("relevant_chunk_ids")
    @classmethod
    def validate_relevant_chunk_ids(cls, value: list[str]) -> list[str]:
        """Require non-empty, unique, non-blank chunk IDs."""
        return _normalize_relevant_chunk_ids(value)


class QuestionUpdate(BaseModel):
    """Request payload for updating an existing question or its relevant chunks."""

    question_text: str | None = None
    relevant_chunk_ids: list[str] | None = None

    @field_validator("question_text")
    @classmethod
    def validate_question_text(cls, value: str | None) -> str | None:
        """Reject empty or whitespace-only questions when provided."""
        if value is None:
            return None
        return _validate_non_empty_text(value, "question_text")

    @field_validator("relevant_chunk_ids")
    @classmethod
    def validate_relevant_chunk_ids(cls, value: list[str] | None) -> list[str] | None:
        """Validate non-empty, unique, non-blank chunk IDs when provided."""
        if value is None:
            return None
        return _normalize_relevant_chunk_ids(value)


class QuestionResponse(BaseModel):
    """Serialized evaluation question with its ground-truth chunk IDs."""

    model_config = ConfigDict(from_attributes=True)

    question_id: str
    dataset_id: str
    question_text: str
    relevant_chunk_ids: list[str]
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

    @field_validator("dataset_name")
    @classmethod
    def validate_dataset_name(cls, value: str) -> str:
        """Reject empty or whitespace-only dataset names."""
        return _validate_non_empty_text(value, "dataset_name")

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str | None) -> str | None:
        """Normalize optional description strings."""
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class DatasetSummary(BaseModel):
    """Summary metadata for a saved evaluation dataset."""

    model_config = ConfigDict(from_attributes=True)

    dataset_id: str
    dataset_name: str
    description: str | None = None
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
    question_count: int
    created_at: datetime
    questions: list[QuestionResponse]
