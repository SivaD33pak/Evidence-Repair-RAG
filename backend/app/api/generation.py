"""RAG answer generation API routes."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.dependencies import get_generation_service
from backend.app.config import Settings, get_settings
from backend.app.schemas.generation import GenerationRequest, GenerationResponse
from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.generation_service import GenerationService
from backend.app.services.reranking_service import RerankingError
from backend.app.services.retrieval_service import InvalidStrategyError
from backend.app.services.vector_store import VectorStoreError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/generation", tags=["Generation"])


@router.post("/answer", response_model=GenerationResponse)
def generate_answer(
    payload: GenerationRequest,
    generation_service: Annotated[GenerationService, Depends(get_generation_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> GenerationResponse:
    """Retrieve context chunks and generate a grounded answer via Ollama or fallback."""
    top_k = payload.top_k if payload.top_k is not None else settings.default_top_k
    try:
        return generation_service.generate_answer(
            query=payload.query,
            top_k=top_k,
            strategy=payload.strategy,
            dense_weight=payload.dense_weight,
            bm25_weight=payload.bm25_weight,
            rrf_constant=payload.rrf_constant,
            rerank=payload.rerank,
            initial_top_k=payload.initial_top_k,
            use_extractive_fallback=payload.use_extractive_fallback,
        )
    except (InvalidStrategyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError, RerankingError) as exc:
        logger.exception("Retrieval failed during answer generation for query %r", payload.query)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
