"""Vector retrieval API routes."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.dependencies import get_retrieval_service
from backend.app.config import Settings, get_settings
from backend.app.schemas.retrieval import VectorSearchRequest, VectorSearchResponse
from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.retrieval_service import InvalidStrategyError, RetrievalService
from backend.app.services.vector_store import VectorStoreError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/retrieval", tags=["Retrieval"])


@router.post("/vector", response_model=VectorSearchResponse)
def vector_search(
    payload: VectorSearchRequest,
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> VectorSearchResponse:
    """Search indexed document chunks using dense vector similarity."""
    top_k = payload.top_k if payload.top_k is not None else settings.default_top_k
    try:
        results = retrieval_service.vector_search(query=payload.query, top_k=top_k)
    except (InvalidStrategyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError) as exc:
        logger.exception("Vector retrieval failed for query %r", payload.query)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return VectorSearchResponse(
        query=payload.query,
        top_k=top_k,
        strategy="vector",
        results=results,
    )
