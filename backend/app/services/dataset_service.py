"""Service layer for managing labeled retrieval evaluation datasets and questions."""

from collections.abc import Sequence
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.app.models.chunk import Chunk
from backend.app.models.dataset import Dataset
from backend.app.models.question import Question


class DatasetNotFoundError(Exception):
    """Raised when a requested dataset_id does not exist."""


class QuestionNotFoundError(Exception):
    """Raised when a requested question_id does not exist in the dataset."""


class InvalidChunkReferenceError(ValueError):
    """Raised when relevant_chunk_ids reference chunks absent from the corpus."""


def validate_chunks_exist(db: Session, chunk_ids: Sequence[str]) -> list[str]:
    """Validate that all chunk_ids exist in SQLite and return deduplicated IDs."""
    if not chunk_ids:
        raise InvalidChunkReferenceError("relevant_chunk_ids must contain at least one chunk ID.")

    ordered_unique: list[str] = []
    seen: set[str] = set()
    for raw_id in chunk_ids:
        cleaned = raw_id.strip() if raw_id else ""
        if not cleaned:
            raise InvalidChunkReferenceError("relevant_chunk_ids must not contain blank IDs.")
        if cleaned not in seen:
            seen.add(cleaned)
            ordered_unique.append(cleaned)

    existing_ids = set(db.scalars(select(Chunk.id).where(Chunk.id.in_(ordered_unique))).all())
    missing = [cid for cid in ordered_unique if cid not in existing_ids]
    if missing:
        raise InvalidChunkReferenceError(
            "Unknown relevant_chunk_ids not found in ingested chunks: "
            + ", ".join(missing)
        )
    return ordered_unique


def create_dataset(
    db: Session,
    dataset_name: str,
    description: str | None = None,
) -> Dataset:
    """Create and persist a new evaluation dataset."""
    clean_name = dataset_name.strip() if dataset_name else ""
    if not clean_name:
        raise ValueError("dataset_name must not be empty.")

    clean_desc = description.strip() if description and description.strip() else None
    dataset = Dataset(
        id=f"ds_{uuid4().hex[:12]}",
        dataset_name=clean_name,
        description=clean_desc,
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
    relevant_chunk_ids: Sequence[str],
) -> Question:
    """Validate chunk references and add a labeled question to a dataset."""
    dataset = get_dataset(db, dataset_id)
    clean_text = question_text.strip() if question_text else ""
    if not clean_text:
        raise ValueError("question_text must not be empty.")

    validated_chunk_ids = validate_chunks_exist(db, relevant_chunk_ids)
    question = Question(
        id=f"q_{uuid4().hex[:12]}",
        dataset_id=dataset.id,
        question_text=clean_text,
        relevant_chunk_ids=validated_chunk_ids,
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
) -> Question:
    """Update a question's text and/or validated relevant_chunk_ids."""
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

    if question_text is None and relevant_chunk_ids is None:
        raise ValueError("Provide question_text and/or relevant_chunk_ids to update.")

    if question_text is not None:
        clean_text = question_text.strip()
        if not clean_text:
            raise ValueError("question_text must not be empty.")
        question.question_text = clean_text

    if relevant_chunk_ids is not None:
        question.relevant_chunk_ids = validate_chunks_exist(db, relevant_chunk_ids)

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
