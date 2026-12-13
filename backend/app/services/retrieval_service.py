"""Common retrieval interface and vector, BM25, and weighted hybrid implementations."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from backend.app.config import get_settings, validate_hybrid_weights, validate_rrf_constant
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.bm25_service import BM25Service
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.reranking_service import RerankingError, RerankingService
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


def min_max_normalize(scores_by_id: dict[str, float]) -> dict[str, float]:
    """Normalize a mapping of chunk_id -> score into [0.0, 1.0] via min-max scaling.

    When all scores in a candidate set are identical (``max == min``), scores > 0
    normalize to ``1.0`` and scores <= 0 normalize to ``0.0``.
    """
    if not scores_by_id:
        return {}

    min_score = min(scores_by_id.values())
    max_score = max(scores_by_id.values())
    if max_score > min_score:
        span = max_score - min_score
        return {
            chunk_id: (score - min_score) / span
            for chunk_id, score in scores_by_id.items()
        }

    constant_value = 1.0 if max_score > 0.0 else 0.0
    return {chunk_id: constant_value for chunk_id in scores_by_id}


def _extract_dense_similarity(item: RetrievalResult) -> float:
    """Ensure dense score represents higher-is-better similarity."""
    return 1.0 - float(item.score) if item.score_type == "cosine_distance" else float(item.score)


@dataclass
class _RRFAccumulator:
    """Tracks per-chunk rank contributions and metadata during Reciprocal Rank Fusion."""

    base_item: RetrievalResult
    rrf_score: float = 0.0
    min_source_rank: int = 0
    vector_rank: int | None = None
    bm25_rank: int | None = None
    vector_score: float | None = None
    bm25_score: float | None = None


def _infer_source_kind(source_name: str | None, item: RetrievalResult) -> str | None:
    """Identify whether a result item originated from vector or bm25 retrieval."""
    if source_name is not None:
        normalized = source_name.strip().lower()
        if normalized in ("vector", "dense"):
            return "vector"
        if normalized == "bm25":
            return "bm25"

    if item.retrieval_strategy in ("vector", "bm25"):
        return item.retrieval_strategy
    if item.score_type in ("cosine_similarity", "cosine_distance"):
        return "vector"
    if item.score_type == "bm25":
        return "bm25"
    return None


def reciprocal_rank_fusion(
    retrieval_results: (
        Mapping[str, Sequence[RetrievalResult]] | Sequence[Sequence[RetrievalResult]]
    ),
    rrf_constant: int = 60,
) -> list[RetrievalResult]:
    """Fuse ranked retrieval lists using Reciprocal Rank Fusion (RRF).

    Computes ``RRF_score(doc) = sum(1 / (rrf_constant + rank))`` across each list
    in which a chunk appears, deduplicates by ``chunk_id``, and preserves source
    metadata plus original ``vector_rank``, ``bm25_rank``, ``vector_score``, and
    ``bm25_score`` values. RRF scores are rank-based fusion values (``score_type='rrf'``),
    not probabilities.
    """
    validate_rrf_constant(rrf_constant)

    named_lists: list[tuple[str | None, Sequence[RetrievalResult]]]
    if isinstance(retrieval_results, Mapping):
        named_lists = list(retrieval_results.items())
    else:
        named_lists = [(None, result_list) for result_list in retrieval_results]

    accumulators: dict[str, _RRFAccumulator] = {}
    for source_name, result_list in named_lists:
        seen_in_list: set[str] = set()
        for item in result_list:
            if item.chunk_id in seen_in_list:
                continue
            seen_in_list.add(item.chunk_id)

            rank_val = int(item.rank)
            if rank_val <= 0:
                raise ValueError(f"Retrieval rank must be >= 1, got {rank_val}.")

            acc = accumulators.get(item.chunk_id)
            if acc is None:
                acc = _RRFAccumulator(base_item=item, min_source_rank=rank_val)
                accumulators[item.chunk_id] = acc
            else:
                acc.min_source_rank = min(acc.min_source_rank, rank_val)

            acc.rrf_score += 1.0 / float(rrf_constant + rank_val)

            source_kind = _infer_source_kind(source_name, item)
            if source_kind == "vector" and acc.vector_rank is None:
                acc.vector_rank = rank_val
                acc.vector_score = _extract_dense_similarity(item)
            elif source_kind == "bm25" and acc.bm25_rank is None:
                acc.bm25_rank = rank_val
                acc.bm25_score = float(item.score)

    if not accumulators:
        return []

    ordered = sorted(
        accumulators.values(),
        key=lambda entry: (-entry.rrf_score, entry.min_source_rank, entry.base_item.chunk_id),
    )

    fused: list[RetrievalResult] = []
    for final_rank, acc in enumerate(ordered, start=1):
        fused.append(
            acc.base_item.model_copy(
                update={
                    "rank": final_rank,
                    "final_rank": final_rank,
                    "score": acc.rrf_score,
                    "score_type": "rrf",
                    "retrieval_strategy": "rrf",
                    "rrf_score": acc.rrf_score,
                    "vector_rank": acc.vector_rank,
                    "bm25_rank": acc.bm25_rank,
                    "vector_score": acc.vector_score,
                    "bm25_score": acc.bm25_score,
                    "weighted_hybrid_score": None,
                    "dense_score": None,
                    "normalized_dense_score": None,
                    "normalized_bm25_score": None,
                    "original_rank": None,
                    "original_score": None,
                    "original_score_type": None,
                    "reranker_score": None,
                    "reranked": False,
                }
            )
        )
    return fused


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


class BM25Retriever(BaseRetriever):
    """Keyword lexical retriever backed by BM25Service."""

    def __init__(self, bm25_service: BM25Service) -> None:
        self.bm25_service = bm25_service

    @property
    def strategy_name(self) -> str:
        """Return strategy name 'bm25'."""
        return "bm25"

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Search the BM25 index for the top_k matching chunks."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}.")

        return self.bm25_service.search_bm25(query=query.strip(), top_k=top_k)


class HybridRetriever(BaseRetriever):
    """Weighted score-fusion retriever combining vector and BM25 candidates."""

    def __init__(
        self,
        vector_retriever: BaseRetriever,
        bm25_retriever: BaseRetriever,
        default_dense_weight: float | None = None,
        default_bm25_weight: float | None = None,
        candidate_pool_k: int | None = None,
    ) -> None:
        settings = get_settings()
        resolved_dense = (
            settings.dense_weight if default_dense_weight is None else default_dense_weight
        )
        resolved_bm25 = (
            settings.bm25_weight if default_bm25_weight is None else default_bm25_weight
        )
        validate_hybrid_weights(resolved_dense, resolved_bm25)

        resolved_pool = (
            settings.initial_retrieval_top_k if candidate_pool_k is None else candidate_pool_k
        )
        if resolved_pool <= 0:
            raise ValueError(f"candidate_pool_k must be > 0, got {resolved_pool}.")

        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.default_dense_weight = resolved_dense
        self.default_bm25_weight = resolved_bm25
        self.candidate_pool_k = resolved_pool

    @property
    def strategy_name(self) -> str:
        """Return strategy name 'hybrid'."""
        return "hybrid"

    def retrieve(
        self,
        query: str,
        top_k: int,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        candidate_pool_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve vector and BM25 candidates, min-max normalize, and fuse by weight."""
        clean_query = query.strip() if query else ""
        if not clean_query:
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}.")

        resolved_dense_w = (
            self.default_dense_weight if dense_weight is None else dense_weight
        )
        resolved_bm25_w = (
            self.default_bm25_weight if bm25_weight is None else bm25_weight
        )
        validate_hybrid_weights(resolved_dense_w, resolved_bm25_w)

        base_pool = self.candidate_pool_k if candidate_pool_k is None else candidate_pool_k
        if base_pool <= 0:
            raise ValueError(f"candidate_pool_k must be > 0, got {base_pool}.")
        pool_k = max(top_k, base_pool)

        dense_results = self.vector_retriever.retrieve(query=clean_query, top_k=pool_k)
        bm25_results = self.bm25_retriever.retrieve(query=clean_query, top_k=pool_k)

        if not dense_results and not bm25_results:
            return []

        candidates_by_id: dict[str, RetrievalResult] = {}
        dense_raw_scores: dict[str, float] = {}
        bm25_raw_scores: dict[str, float] = {}
        dense_ranks: dict[str, int] = {}
        bm25_ranks: dict[str, int] = {}

        for item in dense_results:
            candidates_by_id.setdefault(item.chunk_id, item)
            dense_raw_scores[item.chunk_id] = _extract_dense_similarity(item)
            dense_ranks.setdefault(item.chunk_id, int(item.rank))

        for item in bm25_results:
            candidates_by_id.setdefault(item.chunk_id, item)
            bm25_raw_scores[item.chunk_id] = float(item.score)
            bm25_ranks.setdefault(item.chunk_id, int(item.rank))

        dense_normalized = min_max_normalize(dense_raw_scores)
        bm25_normalized = min_max_normalize(bm25_raw_scores)

        fused_items: list[tuple[float, float, float, str, RetrievalResult]] = []
        for chunk_id, base_item in candidates_by_id.items():
            norm_dense = dense_normalized.get(chunk_id, 0.0)
            norm_bm25 = bm25_normalized.get(chunk_id, 0.0)
            hybrid_score = (resolved_dense_w * norm_dense) + (resolved_bm25_w * norm_bm25)
            raw_dense = dense_raw_scores.get(chunk_id)

            fused_result = base_item.model_copy(
                update={
                    "score": hybrid_score,
                    "score_type": "hybrid_weighted_sum",
                    "retrieval_strategy": "hybrid",
                    "weighted_hybrid_score": hybrid_score,
                    "dense_score": raw_dense,
                    "vector_score": raw_dense,
                    "bm25_score": bm25_raw_scores.get(chunk_id),
                    "vector_rank": dense_ranks.get(chunk_id),
                    "bm25_rank": bm25_ranks.get(chunk_id),
                    "normalized_dense_score": norm_dense,
                    "normalized_bm25_score": norm_bm25,
                    "rrf_score": None,
                    "original_rank": None,
                    "original_score": None,
                    "original_score_type": None,
                    "reranker_score": None,
                    "reranked": False,
                }
            )
            fused_items.append((hybrid_score, norm_dense, norm_bm25, chunk_id, fused_result))

        fused_items.sort(key=lambda entry: (-entry[0], -entry[1], -entry[2], entry[3]))

        return [
            entry[4].model_copy(update={"rank": rank_idx, "final_rank": rank_idx})
            for rank_idx, entry in enumerate(fused_items[:top_k], start=1)
        ]


class RRFHybridRetriever(BaseRetriever):
    """Reciprocal Rank Fusion retriever combining vector and BM25 rankings."""

    def __init__(
        self,
        vector_retriever: BaseRetriever,
        bm25_retriever: BaseRetriever,
        default_rrf_constant: int | None = None,
        candidate_pool_k: int | None = None,
    ) -> None:
        settings = get_settings()
        resolved_rrf_k = (
            settings.rrf_constant if default_rrf_constant is None else default_rrf_constant
        )
        validate_rrf_constant(resolved_rrf_k)

        resolved_pool = (
            settings.initial_retrieval_top_k if candidate_pool_k is None else candidate_pool_k
        )
        if resolved_pool <= 0:
            raise ValueError(f"candidate_pool_k must be > 0, got {resolved_pool}.")

        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.default_rrf_constant = resolved_rrf_k
        self.candidate_pool_k = resolved_pool

    @property
    def strategy_name(self) -> str:
        """Return strategy name 'rrf'."""
        return "rrf"

    def retrieve(
        self,
        query: str,
        top_k: int,
        rrf_constant: int | None = None,
        candidate_pool_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve vector and BM25 rankings and fuse them with Reciprocal Rank Fusion."""
        clean_query = query.strip() if query else ""
        if not clean_query:
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}.")

        resolved_rrf_k = self.default_rrf_constant if rrf_constant is None else rrf_constant
        validate_rrf_constant(resolved_rrf_k)

        base_pool = self.candidate_pool_k if candidate_pool_k is None else candidate_pool_k
        if base_pool <= 0:
            raise ValueError(f"candidate_pool_k must be > 0, got {base_pool}.")
        pool_k = max(top_k, base_pool)

        dense_results = self.vector_retriever.retrieve(query=clean_query, top_k=pool_k)
        bm25_results = self.bm25_retriever.retrieve(query=clean_query, top_k=pool_k)

        fused = reciprocal_rank_fusion(
            {"vector": dense_results, "bm25": bm25_results},
            rrf_constant=resolved_rrf_k,
        )
        return fused[:top_k]


class RetrievalService:
    """Coordinator dispatching retrieval requests across registered strategies."""

    def __init__(
        self,
        retrievers: dict[str, BaseRetriever],
        reranking_service: RerankingService | None = None,
    ) -> None:
        if not retrievers:
            raise ValueError("RetrievalService requires at least one retriever.")
        self._retrievers = retrievers
        self._reranking_service = reranking_service

    @property
    def supported_strategies(self) -> list[str]:
        """Return sorted list of registered retrieval strategy names."""
        return sorted(self._retrievers.keys())

    @property
    def reranker_model_name(self) -> str | None:
        """Return the configured reranker model name if a RerankingService is attached."""
        if self._reranking_service is None:
            return None
        return self._reranking_service.model_name

    def rerank_candidates(
        self,
        query: str,
        candidate_chunks: list[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Rerank an explicit list of candidate passages using the configured reranker."""
        if self._reranking_service is None:
            raise RerankingError(
                "Reranking was requested, but no RerankingService is configured."
            )
        return self._reranking_service.rerank(
            query=query,
            candidate_chunks=candidate_chunks,
            top_k=top_k,
        )

    def _run_retriever(
        self,
        strategy: str,
        query: str,
        top_k: int,
        dense_weight: float | None,
        bm25_weight: float | None,
        rrf_constant: int | None,
        candidate_pool_k: int | None,
    ) -> list[RetrievalResult]:
        """Execute a registered retriever, forwarding hybrid/RRF parameters when applicable."""
        retriever = self._retrievers[strategy]
        if isinstance(retriever, HybridRetriever):
            return retriever.retrieve(
                query=query,
                top_k=top_k,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                candidate_pool_k=candidate_pool_k,
            )
        if isinstance(retriever, RRFHybridRetriever):
            return retriever.retrieve(
                query=query,
                top_k=top_k,
                rrf_constant=rrf_constant,
                candidate_pool_k=candidate_pool_k,
            )
        return retriever.retrieve(query=query, top_k=top_k)

    def search(
        self,
        query: str,
        strategy: str = "vector",
        top_k: int | None = None,
        rerank: bool | None = None,
        initial_top_k: int | None = None,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        rrf_constant: int | None = None,
    ) -> list[RetrievalResult]:
        """Run retrieval using the requested strategy with optional Cross-Encoder reranking."""
        if strategy not in self._retrievers:
            available = ", ".join(self.supported_strategies)
            raise InvalidStrategyError(
                f"Unsupported retrieval strategy '{strategy}'. Available: {available}."
            )

        settings = get_settings()
        if dense_weight is not None or bm25_weight is not None:
            validate_hybrid_weights(
                settings.dense_weight if dense_weight is None else dense_weight,
                settings.bm25_weight if bm25_weight is None else bm25_weight,
            )
        if rrf_constant is not None:
            validate_rrf_constant(rrf_constant)

        use_rerank = settings.reranking_enabled if rerank is None else rerank

        if not use_rerank:
            resolved_top_k = settings.default_top_k if top_k is None else top_k
            if resolved_top_k <= 0:
                raise ValueError(f"top_k must be > 0, got {resolved_top_k}.")
            if initial_top_k is not None and initial_top_k <= 0:
                raise ValueError(f"initial_top_k must be > 0, got {initial_top_k}.")
            return self._run_retriever(
                strategy=strategy,
                query=query,
                top_k=resolved_top_k,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                rrf_constant=rrf_constant,
                candidate_pool_k=initial_top_k,
            )

        if self._reranking_service is None:
            raise RerankingError(
                "Reranking was requested, but no RerankingService is configured."
            )

        final_top_k = settings.final_top_k if top_k is None else top_k
        if final_top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {final_top_k}.")

        if initial_top_k is not None:
            if initial_top_k <= 0:
                raise ValueError(f"initial_top_k must be > 0, got {initial_top_k}.")
            if initial_top_k < final_top_k:
                raise ValueError(
                    f"initial_top_k ({initial_top_k}) must be >= top_k ({final_top_k})."
                )
            candidate_top_k = initial_top_k
        else:
            candidate_top_k = max(settings.initial_retrieval_top_k, final_top_k)

        candidates = self._run_retriever(
            strategy=strategy,
            query=query,
            top_k=candidate_top_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            rrf_constant=rrf_constant,
            candidate_pool_k=candidate_top_k,
        )
        return self._reranking_service.rerank(
            query=query,
            candidate_chunks=candidates,
            top_k=final_top_k,
        )

    def vector_search(self, query: str, top_k: int | None = None) -> list[RetrievalResult]:
        """Convenience method for dense vector retrieval."""
        return self.search(query=query, strategy="vector", top_k=top_k)
