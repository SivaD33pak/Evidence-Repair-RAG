"""Service layer for managing labeled retrieval evaluation datasets and questions."""

from collections.abc import Sequence
from typing import get_args
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.app.models.chunk import Chunk
from backend.app.models.dataset import Dataset
from backend.app.models.document import Document
from backend.app.models.question import Question
from backend.app.schemas.dataset import (
    Answerability,
    BenchmarkCategory,
    FailureCategory,
    QuestionType,
)

ALLOWED_ANSWERABILITY: frozenset[str] = frozenset(get_args(Answerability))
ALLOWED_FAILURE_CATEGORIES: frozenset[str] = frozenset(get_args(FailureCategory))
ALLOWED_QUESTION_TYPES: frozenset[str] = frozenset(get_args(QuestionType))
ALLOWED_BENCHMARK_CATEGORIES: frozenset[str] = frozenset(get_args(BenchmarkCategory))


class DatasetNotFoundError(Exception):
    """Raised when a requested dataset_id does not exist."""


class QuestionNotFoundError(Exception):
    """Raised when a requested question_id does not exist in the dataset."""


class InvalidChunkReferenceError(ValueError):
    """Raised when relevant_chunk_ids reference chunks absent from the corpus."""


def _clean_optional_str(value: str | None) -> str | None:
    """Strip optional string and return None if empty."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _validate_enum_value(
    value: str,
    allowed: frozenset[str],
    field_name: str,
) -> str:
    """Validate that a string belongs to an allowed literal vocabulary."""
    cleaned = value.strip() if value else ""
    if cleaned not in allowed:
        options = ", ".join(sorted(allowed))
        raise ValueError(f"Invalid {field_name} '{value}'. Allowed values: {options}.")
    return cleaned


def validate_chunks_exist(
    db: Session,
    chunk_ids: Sequence[str],
    *,
    allow_empty: bool = False,
    document_collection_id: str | None = None,
) -> list[str]:
    """Validate chunk_ids against ingested chunks (and optional document scope)."""
    if not chunk_ids:
        if allow_empty:
            return []
        raise InvalidChunkReferenceError(
            "relevant_chunk_ids must contain at least one chunk ID."
        )

    ordered_unique: list[str] = []
    seen: set[str] = set()
    for raw_id in chunk_ids:
        cleaned = raw_id.strip() if raw_id else ""
        if not cleaned:
            raise InvalidChunkReferenceError("relevant_chunk_ids must not contain blank IDs.")
        if cleaned not in seen:
            seen.add(cleaned)
            ordered_unique.append(cleaned)

    rows = db.execute(
        select(Chunk.id, Chunk.document_id).where(Chunk.id.in_(ordered_unique))
    ).all()
    found_doc_by_chunk = {row.id: row.document_id for row in rows}
    missing = [cid for cid in ordered_unique if cid not in found_doc_by_chunk]
    if missing:
        raise InvalidChunkReferenceError(
            "Unknown relevant_chunk_ids not found in ingested chunks: "
            + ", ".join(missing)
        )

    clean_collection = _clean_optional_str(document_collection_id)
    if clean_collection is not None and db.get(Document, clean_collection) is not None:
        wrong_scope = [
            cid
            for cid in ordered_unique
            if found_doc_by_chunk[cid] != clean_collection
        ]
        if wrong_scope:
            raise InvalidChunkReferenceError(
                f"Chunk ID(s) do not belong to document collection '{clean_collection}': "
                + ", ".join(wrong_scope)
            )

    return ordered_unique


def create_dataset(
    db: Session,
    dataset_name: str,
    description: str | None = None,
    document_collection_id: str | None = None,
) -> Dataset:
    """Create and persist a new evaluation dataset."""
    clean_name = dataset_name.strip() if dataset_name else ""
    if not clean_name:
        raise ValueError("dataset_name must not be empty.")

    dataset = Dataset(
        id=f"ds_{uuid4().hex[:12]}",
        dataset_name=clean_name,
        description=_clean_optional_str(description),
        document_collection_id=_clean_optional_str(document_collection_id),
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset


def list_datasets(db: Session) -> list[Dataset]:
    """Return all evaluation datasets ordered newest first."""
    stmt = (
        select(Dataset)
        .options(selectinload(Dataset.questions))
        .order_by(Dataset.created_at.desc())
    )
    return list(db.scalars(stmt).all())


def get_dataset(db: Session, dataset_id: str) -> Dataset:
    """Return a dataset with its questions, or raise DatasetNotFoundError."""
    stmt = (
        select(Dataset)
        .options(selectinload(Dataset.questions))
        .where(Dataset.id == dataset_id)
    )
    dataset = db.scalars(stmt).first()
    if dataset is None:
        raise DatasetNotFoundError(f"Dataset '{dataset_id}' not found.")
    return dataset


def add_question(
    db: Session,
    dataset_id: str,
    question_text: str,
    relevant_chunk_ids: Sequence[str] | None = None,
    *,
    expected_answer: str | None = None,
    answerability: str = "answerable",
    failure_category: str = "none",
    question_type: str | None = None,
    document_collection_id: str | None = None,
    benchmark_category: str | None = None,
) -> Question:
    """Validate chunk references and labels, then add a question to a dataset."""
    dataset = get_dataset(db, dataset_id)
    clean_text = question_text.strip() if question_text else ""
    if not clean_text:
        raise ValueError("question_text must not be empty.")

    validated_answerability = _validate_enum_value(
        answerability, ALLOWED_ANSWERABILITY, "answerability"
    )
    validated_failure = _validate_enum_value(
        failure_category, ALLOWED_FAILURE_CATEGORIES, "failure_category"
    )
    validated_type: str | None = None
    if question_type is not None:
        validated_type = _validate_enum_value(
            question_type, ALLOWED_QUESTION_TYPES, "question_type"
        )
    validated_benchmark_cat: str | None = None
    if benchmark_category is not None:
        validated_benchmark_cat = _validate_enum_value(
            benchmark_category, ALLOWED_BENCHMARK_CATEGORIES, "benchmark_category"
        )

    effective_collection_id = _clean_optional_str(document_collection_id)
    if effective_collection_id is None:
        effective_collection_id = dataset.document_collection_id

    allow_empty = validated_answerability == "unanswerable"
    validated_chunk_ids = validate_chunks_exist(
        db,
        relevant_chunk_ids or [],
        allow_empty=allow_empty,
        document_collection_id=effective_collection_id,
    )

    question = Question(
        id=f"q_{uuid4().hex[:12]}",
        dataset_id=dataset.id,
        question_text=clean_text,
        relevant_chunk_ids=validated_chunk_ids,
        expected_answer=_clean_optional_str(expected_answer),
        answerability=validated_answerability,
        failure_category=validated_failure,
        question_type=validated_type,
        document_collection_id=effective_collection_id,
        benchmark_category=validated_benchmark_cat,
    )
    db.add(question)
    db.commit()
    db.refresh(question)
    return question


def update_question(
    db: Session,
    dataset_id: str,
    question_id: str,
    question_text: str | None = None,
    relevant_chunk_ids: Sequence[str] | None = None,
    *,
    expected_answer: str | None = None,
    answerability: str | None = None,
    failure_category: str | None = None,
    question_type: str | None = None,
    document_collection_id: str | None = None,
    benchmark_category: str | None = None,
    provided_fields: set[str] | None = None,
) -> Question:
    """Update a question's text, relevant chunks, and preparation metadata."""
    dataset = get_dataset(db, dataset_id)
    stmt = select(Question).where(
        Question.id == question_id,
        Question.dataset_id == dataset_id,
    )
    question = db.scalars(stmt).first()
    if question is None:
        raise QuestionNotFoundError(
            f"Question '{question_id}' not found in dataset '{dataset_id}'."
        )

    fields_set = set(provided_fields) if provided_fields is not None else {
        name
        for name, val in (
            ("question_text", question_text),
            ("relevant_chunk_ids", relevant_chunk_ids),
            ("expected_answer", expected_answer),
            ("answerability", answerability),
            ("failure_category", failure_category),
            ("question_type", question_type),
            ("document_collection_id", document_collection_id),
            ("benchmark_category", benchmark_category),
        )
        if val is not None
    }

    if not fields_set:
        raise ValueError("Provide at least one field to update.")

    if "question_text" in fields_set:
        clean_text = question_text.strip() if question_text else ""
        if not clean_text:
            raise ValueError("question_text must not be empty.")
        question.question_text = clean_text

    if "expected_answer" in fields_set:
        question.expected_answer = _clean_optional_str(expected_answer)

    if "answerability" in fields_set:
        if answerability is None:
            raise ValueError("answerability must not be null.")
        question.answerability = _validate_enum_value(
            answerability, ALLOWED_ANSWERABILITY, "answerability"
        )

    if "failure_category" in fields_set:
        if failure_category is None:
            raise ValueError("failure_category must not be null.")
        question.failure_category = _validate_enum_value(
            failure_category, ALLOWED_FAILURE_CATEGORIES, "failure_category"
        )

    if "question_type" in fields_set:
        question.question_type = (
            _validate_enum_value(question_type, ALLOWED_QUESTION_TYPES, "question_type")
            if question_type is not None
            else None
        )

    if "document_collection_id" in fields_set:
        question.document_collection_id = _clean_optional_str(document_collection_id)

    if "benchmark_category" in fields_set:
        question.benchmark_category = (
            _validate_enum_value(
                benchmark_category, ALLOWED_BENCHMARK_CATEGORIES, "benchmark_category"
            )
            if benchmark_category is not None
            else None
        )

    effective_collection_id = (
        question.document_collection_id or dataset.document_collection_id
    )
    allow_empty = question.answerability == "unanswerable"

    if "relevant_chunk_ids" in fields_set:
        if relevant_chunk_ids is None:
            raise ValueError("relevant_chunk_ids must not be null.")
        question.relevant_chunk_ids = validate_chunks_exist(
            db,
            relevant_chunk_ids,
            allow_empty=allow_empty,
            document_collection_id=effective_collection_id,
        )
    elif "answerability" in fields_set or "document_collection_id" in fields_set:
        question.relevant_chunk_ids = validate_chunks_exist(
            db,
            question.relevant_chunk_ids or [],
            allow_empty=allow_empty,
            document_collection_id=effective_collection_id,
        )

    db.commit()
    db.refresh(question)
    return question


def delete_question(db: Session, dataset_id: str, question_id: str) -> None:
    """Delete a question from a dataset."""
    get_dataset(db, dataset_id)
    stmt = select(Question).where(
        Question.id == question_id,
        Question.dataset_id == dataset_id,
    )
    question = db.scalars(stmt).first()
    if question is None:
        raise QuestionNotFoundError(
            f"Question '{question_id}' not found in dataset '{dataset_id}'."
        )

    db.delete(question)
    db.commit()
