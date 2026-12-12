"""Retrieval evaluation experiment execution and inspection API routes."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_retrieval_service
from backend.app.config import Settings, get_settings
from backend.app.database import get_db
from backend.app.schemas.experiment import (
    ExperimentDetailResponse,
    ExperimentListResponse,
    ExperimentRunRequest,
)
from backend.app.services import evaluation_service
from backend.app.services.dataset_service import DatasetNotFoundError
from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.evaluation_service import (
    EvaluationError,
    ExperimentNotFoundError,
)
from backend.app.services.reranking_service import RerankingError
from backend.app.services.retrieval_service import InvalidStrategyError, RetrievalService
from backend.app.services.vector_store import VectorStoreError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/experiments", tags=["Experiments"])


@router.post(
    "/run",
    response_model=ExperimentDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
def run_experiment(
    payload: ExperimentRunRequest,
    db: Annotated[Session, Depends(get_db)],
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ExperimentDetailResponse:
    """Execute a retrieval evaluation experiment and persist metrics and traces."""
    try:
        experiment = evaluation_service.run_experiment(
            db=db,
            retrieval_service=retrieval_service,
            settings=settings,
            payload=payload,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (EvaluationError, InvalidStrategyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError, RerankingError) as exc:
        logger.exception(
            "Retrieval failed during experiment run for dataset %r",
            payload.dataset_id,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return evaluation_service.to_experiment_detail(experiment)


@router.get("", response_model=ExperimentListResponse)
def list_experiments(db: Annotated[Session, Depends(get_db)]) -> ExperimentListResponse:
    """List saved experiments with their configurations and aggregate metrics."""
    experiments = evaluation_service.list_experiments(db)
    summaries = [evaluation_service.to_experiment_summary(item) for item in experiments]
    return ExperimentListResponse(experiments=summaries, total=len(summaries))


@router.get("/{experiment_id}", response_model=ExperimentDetailResponse)
def get_experiment(
    experiment_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> ExperimentDetailResponse:
    """Get full experiment configuration, aggregate metrics, and question-level traces."""
    try:
        experiment = evaluation_service.get_experiment(db, experiment_id)
    except ExperimentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return evaluation_service.to_experiment_detail(experiment)
