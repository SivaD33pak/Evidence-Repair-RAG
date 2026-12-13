"""Evaluation dataset and labeled question management API routes."""

from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models.dataset import Dataset
from backend.app.models.question import Question
from backend.app.schemas.dataset import (
    Answerability,
    DatasetCreate,
    DatasetDetailResponse,
    DatasetListResponse,
    DatasetSummary,
    FailureCategory,
    QuestionCreate,
    QuestionDeleteResponse,
    QuestionResponse,
    QuestionType,
    QuestionUpdate,
)
from backend.app.services import dataset_service
from backend.app.services.dataset_service import (
    DatasetNotFoundError,
    InvalidChunkReferenceError,
    QuestionNotFoundError,
)

router = APIRouter(prefix="/datasets", tags=["Datasets"])


def _to_question_response(question: Question) -> QuestionResponse:
    """Map a Question ORM instance to a QuestionResponse schema."""
    return QuestionResponse(
        question_id=question.id,
        dataset_id=question.dataset_id,
        question_text=question.question_text,
        relevant_chunk_ids=list(question.relevant_chunk_ids),
        expected_answer=question.expected_answer,
        answerability=cast(Answerability, question.answerability or "answerable"),
        failure_category=cast(FailureCategory, question.failure_category or "none"),
        question_type=cast(QuestionType | None, question.question_type),
        document_collection_id=question.document_collection_id,
        created_at=question.created_at,
    )


def _to_dataset_summary(dataset: Dataset) -> DatasetSummary:
    """Map a Dataset ORM instance to a DatasetSummary schema."""
    return DatasetSummary(
        dataset_id=dataset.id,
        dataset_name=dataset.dataset_name,
        description=dataset.description,
        document_collection_id=dataset.document_collection_id,
        question_count=len(dataset.questions),
        created_at=dataset.created_at,
    )


def _to_dataset_detail(dataset: Dataset) -> DatasetDetailResponse:
    """Map a Dataset ORM instance with questions to DatasetDetailResponse."""
    return DatasetDetailResponse(
        dataset_id=dataset.id,
        dataset_name=dataset.dataset_name,
        description=dataset.description,
        document_collection_id=dataset.document_collection_id,
        question_count=len(dataset.questions),
        created_at=dataset.created_at,
        questions=[_to_question_response(q) for q in dataset.questions],
    )


@router.post("", response_model=DatasetSummary, status_code=status.HTTP_201_CREATED)
def create_dataset(
    payload: DatasetCreate,
    db: Annotated[Session, Depends(get_db)],
) -> DatasetSummary:
    """Create a new labeled evaluation dataset."""
    try:
        dataset = dataset_service.create_dataset(
            db=db,
            dataset_name=payload.dataset_name,
            description=payload.description,
            document_collection_id=payload.document_collection_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return _to_dataset_summary(dataset)


@router.get("", response_model=DatasetListResponse)
def list_datasets(db: Annotated[Session, Depends(get_db)]) -> DatasetListResponse:
    """List all saved evaluation datasets."""
    datasets = dataset_service.list_datasets(db)
    summaries = [_to_dataset_summary(item) for item in datasets]
    return DatasetListResponse(datasets=summaries, total=len(summaries))


@router.get("/{dataset_id}", response_model=DatasetDetailResponse)
def get_dataset(
    dataset_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> DatasetDetailResponse:
    """Get dataset metadata and all labeled questions."""
    try:
        dataset = dataset_service.get_dataset(db, dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return _to_dataset_detail(dataset)


@router.post(
    "/{dataset_id}/questions",
    response_model=QuestionResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_question(
    dataset_id: str,
    payload: QuestionCreate,
    db: Annotated[Session, Depends(get_db)],
) -> QuestionResponse:
    """Add a labeled question to an evaluation dataset after validating chunk IDs."""
    try:
        question = dataset_service.add_question(
            db=db,
            dataset_id=dataset_id,
            question_text=payload.question_text,
            relevant_chunk_ids=payload.relevant_chunk_ids,
            expected_answer=payload.expected_answer,
            answerability=payload.answerability,
            failure_category=payload.failure_category,
            question_type=payload.question_type,
            document_collection_id=payload.document_collection_id,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (InvalidChunkReferenceError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return _to_question_response(question)


@router.put("/{dataset_id}/questions/{question_id}", response_model=QuestionResponse)
def update_question(
    dataset_id: str,
    question_id: str,
    payload: QuestionUpdate,
    db: Annotated[Session, Depends(get_db)],
) -> QuestionResponse:
    """Update a question's text, relevant chunks, and preparation metadata."""
    kwargs: dict[str, Any] = {
        "question_text": payload.question_text,
        "relevant_chunk_ids": payload.relevant_chunk_ids,
        "expected_answer": payload.expected_answer,
        "answerability": payload.answerability,
        "failure_category": payload.failure_category,
        "question_type": payload.question_type,
        "document_collection_id": payload.document_collection_id,
        "provided_fields": set(payload.model_fields_set),
    }
    try:
        question = dataset_service.update_question(
            db=db,
            dataset_id=dataset_id,
            question_id=question_id,
            **kwargs,
        )
    except (DatasetNotFoundError, QuestionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (InvalidChunkReferenceError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return _to_question_response(question)


@router.delete("/{dataset_id}/questions/{question_id}", response_model=QuestionDeleteResponse)
def delete_question(
    dataset_id: str,
    question_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> QuestionDeleteResponse:
    """Delete a labeled question from a dataset."""
    try:
        dataset_service.delete_question(
            db=db,
            dataset_id=dataset_id,
            question_id=question_id,
        )
    except (DatasetNotFoundError, QuestionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return QuestionDeleteResponse(
        dataset_id=dataset_id,
        question_id=question_id,
        deleted=True,
        message=f"Question '{question_id}' deleted from dataset '{dataset_id}'.",
    )
