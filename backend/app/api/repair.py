"""Targeted retrieval repair API routes (Phase 11)."""

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_repair_executor
from backend.app.database import get_db
from backend.app.models.chunk import Chunk
from backend.app.schemas.repair import (
    RepairExecuteRequest,
    RepairExecutionResult,
    RepairPlan,
)
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.repair_executor import RepairExecutor
from backend.app.services.reranking_service import RerankingError
from backend.app.services.retrieval_service import InvalidStrategyError
from backend.app.services.vector_store import VectorStoreError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/repair", tags=["Repair"])


def _hydrate_previous_chunks(
    db: Session,
    chunk_ids: list[str],
) -> list[RetrievalResult]:
    """Hydrate existing Chunk rows from SQLite by chunk_id, preserving caller order."""
    cleaned_ids = [cid.strip() for cid in chunk_ids if cid and cid.strip()]
    if not cleaned_ids:
        return []

    rows = list(db.scalars(select(Chunk).where(Chunk.id.in_(cleaned_ids))).all())
    by_id = {row.id: row for row in rows}
    missing = [cid for cid in cleaned_ids if cid not in by_id]
    if missing:
        raise ValueError(f"Unknown chunk_id(s) in previous_chunk_ids: {', '.join(missing)}.")

    hydrated: list[RetrievalResult] = []
    seen: set[str] = set()
    for cid in cleaned_ids:
        if cid in seen:
            continue
        seen.add(cid)
        row = by_id[cid]
        rank_idx = len(hydrated) + 1
        hydrated.append(
            RetrievalResult(
                chunk_id=row.id,
                document_id=row.document_id,
                document_name=row.document_name,
                chunk_index=row.chunk_index,
                page_number=row.page_number,
                text=row.text,
                rank=rank_idx,
                score=0.0,
                score_type="existing_chunk",
            )
        )
    return hydrated


@router.post("/execute", response_model=RepairExecutionResult)
def execute_repair_action(
    payload: RepairExecuteRequest,
    repair_executor: Annotated[RepairExecutor, Depends(get_repair_executor)],
    db: Annotated[Session, Depends(get_db)],
) -> RepairExecutionResult:
    """Execute a validated targeted retrieval repair action."""
    try:
        if payload.previous_chunks is not None:
            previous_chunks = list(payload.previous_chunks)
        else:
            previous_chunks = _hydrate_previous_chunks(db, payload.previous_chunk_ids)

        repair_plan = RepairPlan(
            selected_action=payload.action_name,
            action_parameters=dict(payload.action_parameters),
            reason=f"Direct API execution of validated action '{payload.action_name.value}'.",
            expected_improvement="Execute targeted retrieval repair via RepairExecutor.",
            estimated_cost=0.0,
        )
        workflow_state: dict[str, Any] = {
            "previous_chunks": previous_chunks,
            "strategy": payload.strategy,
            "top_k": payload.top_k,
            "initial_top_k": payload.initial_top_k,
            "dense_weight": payload.dense_weight,
            "bm25_weight": payload.bm25_weight,
            "rrf_constant": payload.rrf_constant,
            "rerank": payload.rerank,
        }
        return repair_executor.execute_repair(
            query=payload.query,
            repair_plan=repair_plan,
            workflow_state=workflow_state,
        )
    except (InvalidStrategyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError, RerankingError) as exc:
        logger.exception(
            "Retrieval failed during repair action %r for query %r",
            payload.action_name.value,
            payload.query,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
