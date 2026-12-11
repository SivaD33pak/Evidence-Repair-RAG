"""Common retrieval interface and dense vector retrieval implementation."""

from abc import ABC, abstractmethod

from backend.app.config import get_settings
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.vector_store import VectorStore


class InvalidStrategyError(ValueError):
    """Raised when an unsupported retrieval strategy is requested."""


class BaseRetriever(ABC):
    """Abstract interface shared by all retrieval strategies (vector, BM25, hybrid)."""

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """Return the identifier of this retrieval strategy."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Retrieve top_k ranked passages for the given query."""


class VectorRetriever(BaseRetriever):
    """Dense semantic retriever backed by EmbeddingService and VectorStore."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    @property
    def strategy_name(self) -> str:
        """Return strategy name 'vector'."""
        return "vector"

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Embed the query and search ChromaDB for the top_k most similar chunks."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}.")

        query_embedding = self.embedding_service.embed_query(query.strip())
        return self.vector_store.search(query_embedding=query_embedding, top_k=top_k)


class RetrievalService:
    """Coordinator dispatching retrieval requests across registered strategies."""

    def __init__(self, retrievers: dict[str, BaseRetriever]) -> None:
        if not retrievers:
            raise ValueError("RetrievalService requires at least one retriever.")
        self._retrievers = retrievers

    @property
    def supported_strategies(self) -> list[str]:
        """Return sorted list of registered retrieval strategy names."""
        return sorted(self._retrievers.keys())

    def search(
        self,
        query: str,
        strategy: str = "vector",
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Run retrieval using the requested strategy and validated top_k."""
        if strategy not in self._retrievers:
            available = ", ".join(self.supported_strategies)
            raise InvalidStrategyError(
                f"Unsupported retrieval strategy '{strategy}'. Available: {available}."
            )

        resolved_top_k = get_settings().default_top_k if top_k is None else top_k
        if resolved_top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {resolved_top_k}.")

        return self._retrievers[strategy].retrieve(query=query, top_k=resolved_top_k)

    def vector_search(self, query: str, top_k: int | None = None) -> list[RetrievalResult]:
        """Convenience method for dense vector retrieval."""
        return self.search(query=query, strategy="vector", top_k=top_k)
