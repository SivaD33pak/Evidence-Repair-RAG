"""Retrieval evaluation experiment execution and inspection API routes."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_generation_service, get_retrieval_service
from backend.app.config import Settings, get_settings
from backend.app.database import get_db
from backend.app.schemas.agentic_experiment import (
    AgenticComparisonResponse,
    AgenticExperimentDetailResponse,
    AgenticExperimentListResponse,
    AgenticExperimentRunRequest,
    HumanGradeSubmissionRequest,
)
from backend.app.schemas.experiment import (
    ExperimentDetailResponse,
    ExperimentListResponse,
    ExperimentRunRequest,
)
from backend.app.services import agentic_evaluation_service, evaluation_service
from backend.app.services.dataset_service import DatasetNotFoundError
from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.evaluation_service import (
    EvaluationError,
    ExperimentNotFoundError,
)
from backend.app.services.generation_service import GenerationService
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


@router.post(
    "/agentic/run",
    response_model=AgenticExperimentDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
def run_agentic_experiment(
    payload: AgenticExperimentRunRequest,
    db: Annotated[Session, Depends(get_db)],
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    generation_service: Annotated[GenerationService, Depends(get_generation_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AgenticExperimentDetailResponse:
    """Run Fixed / Always-On / Evidence-Repair / Ablation experiment on a dataset."""
    try:
        experiment = agentic_evaluation_service.run_agentic_experiment(
            db=db,
            retrieval_service=retrieval_service,
            generation_service=generation_service,
            base_settings=settings,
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
            "Retrieval failed during agentic experiment run for dataset %r",
            payload.dataset_id,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return agentic_evaluation_service.to_agentic_experiment_detail(experiment)


@router.get("/agentic", response_model=AgenticExperimentListResponse)
def list_agentic_experiments(
    db: Annotated[Session, Depends(get_db)],
) -> AgenticExperimentListResponse:
    """List saved Phase 15 agentic and ablation experiments."""
    rows = agentic_evaluation_service.list_agentic_experiments(db)
    summaries = [agentic_evaluation_service.to_agentic_experiment_summary(r) for r in rows]
    return AgenticExperimentListResponse(experiments=summaries, total=len(summaries))


@router.get("/agentic/compare", response_model=AgenticComparisonResponse)
def compare_agentic_experiments(
    ids: Annotated[list[str], Query(min_length=1)],
    db: Annotated[Session, Depends(get_db)],
    baseline_id: Annotated[str | None, Query()] = None,
) -> AgenticComparisonResponse:
    """Compute paired statistical comparisons across selected agentic experiments."""
    try:
        return agentic_evaluation_service.compare_agentic_experiments(
            db=db,
            experiment_ids=ids,
            baseline_id=baseline_id,
        )
    except ExperimentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except EvaluationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/agentic/{experiment_id}", response_model=AgenticExperimentDetailResponse)
def get_agentic_experiment(
    experiment_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> AgenticExperimentDetailResponse:
    """Retrieve full Phase 15 experiment config, metrics, reliability, and traces."""
    try:
        row = agentic_evaluation_service.get_agentic_experiment(db, experiment_id)
    except ExperimentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return agentic_evaluation_service.to_agentic_experiment_detail(row)


@router.post(
    "/agentic/{experiment_id}/grades",
    response_model=AgenticExperimentDetailResponse,
)
def submit_agentic_human_grades(
    experiment_id: str,
    payload: HumanGradeSubmissionRequest,
    db: Annotated[Session, Depends(get_db)],
) -> AgenticExperimentDetailResponse:
    """Attach human evaluation rubric annotations to stored experiment results."""
    try:
        row = agentic_evaluation_service.submit_human_grades(
            db=db,
            experiment_id=experiment_id,
            payload=payload,
        )
    except ExperimentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except EvaluationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return agentic_evaluation_service.to_agentic_experiment_detail(row)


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
