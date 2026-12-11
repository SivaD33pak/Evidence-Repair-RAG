"""FastAPI dependency providers for shared Phase 2+ retrieval services."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends

from backend.app.config import Settings, get_settings
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.generation_service import GenerationService
from backend.app.services.retrieval_service import RetrievalService, VectorRetriever
from backend.app.services.vector_store import VectorStore


@lru_cache(maxsize=4)
def _cached_embedding_service(model_name: str) -> EmbeddingService:
    """Return a cached EmbeddingService instance per configured model name."""
    return EmbeddingService(model_name=model_name)


@lru_cache(maxsize=8)
def _cached_vector_store(persist_path: str, collection_name: str) -> VectorStore:
    """Return a cached VectorStore instance per persist directory and collection."""
    return VectorStore(persist_directory=persist_path, collection_name=collection_name)


def get_embedding_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> EmbeddingService:
    """Provide the configured EmbeddingService singleton."""
    return _cached_embedding_service(settings.embedding_model)


def get_vector_store(
    settings: Annotated[Settings, Depends(get_settings)],
) -> VectorStore:
    """Provide the configured persistent VectorStore instance."""
    resolved_path = str(Path(settings.vector_database_path).resolve())
    return _cached_vector_store(resolved_path, settings.chroma_collection_name)


def get_retrieval_service(
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
) -> RetrievalService:
    """Provide a RetrievalService wired with registered retrieval strategies."""
    vector_retriever = VectorRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    return RetrievalService(retrievers={"vector": vector_retriever})


def get_generation_service(
    settings: Annotated[Settings, Depends(get_settings)],
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
) -> GenerationService:
    """Provide a GenerationService configured for local Ollama with fallback."""
    return GenerationService(
        retrieval_service=retrieval_service,
        ollama_base_url=settings.ollama_base_url,
        ollama_model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )
