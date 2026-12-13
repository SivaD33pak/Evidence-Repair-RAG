"""Cross-Encoder reranking service for refining retrieved candidate passages."""

import logging
import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from backend.app.config import get_settings
from backend.app.schemas.retrieval import RetrievalResult

logger = logging.getLogger(__name__)


class RerankingError(Exception):
    """Raised when Cross-Encoder loading, scoring, or output validation fails."""


@lru_cache(maxsize=4)
def _load_cross_encoder(model_name: str) -> Any:
    """Load and cache a CrossEncoder model once per model name."""
    try:
        from sentence_transformers import CrossEncoder

        logger.info("Loading Cross-Encoder reranker model: %s", model_name)
        return CrossEncoder(model_name)
    except Exception as exc:
        raise RerankingError(
            f"Failed to load reranker model '{model_name}': {exc}"
        ) from exc


def _to_finite_float_scores(raw_scores: Any, expected_count: int) -> list[float]:
    """Convert raw CrossEncoder output into validated finite Python floats."""
    if hasattr(raw_scores, "tolist"):
        score_list = raw_scores.tolist()
    elif isinstance(raw_scores, Sequence) and not isinstance(raw_scores, (str, bytes)):
        score_list = list(raw_scores)
    else:
        try:
            score_list = list(raw_scores)
        except TypeError as exc:
            raise RerankingError("Reranker output is not an iterable sequence of scores.") from exc

    if len(score_list) != expected_count:
        raise RerankingError(
            f"Expected {expected_count} reranker score(s), got {len(score_list)}."
        )

    validated: list[float] = []
    for idx, value in enumerate(score_list):
        # Some CrossEncoder setups return nested 1-element lists per pair.
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if len(value) != 1:
                raise RerankingError(
                    f"Reranker score at index {idx} has unexpected shape (len={len(value)})."
                )
            value = value[0]

        try:
            float_val = float(value)
        except (TypeError, ValueError) as exc:
            raise RerankingError(
                f"Reranker score at index {idx} is not numeric: {value!r}."
            ) from exc

        if not math.isfinite(float_val):
            raise RerankingError(
                f"Reranker score at index {idx} is non-finite: {float_val!r}."
            )

        validated.append(float_val)

    return validated


class RerankingService:
    """Reranks initial retrieval candidates using a cached Cross-Encoder model.

    Cross-Encoder models score ``(query, passage)`` pairs jointly and typically output
    unbounded logits (``score_type = "cross_encoder_logit"``). Original ranks, scores,
    score types, and chunk source metadata are preserved on every returned result.
    """

    def __init__(
        self,
        model_name: str | None = None,
        model: Any | None = None,
        default_top_k: int | None = None,
        max_candidates: int | None = None,
    ) -> None:
        settings = get_settings()
        resolved_name = settings.reranker_model if model_name is None else model_name
        if not resolved_name or not resolved_name.strip():
            raise RerankingError("Reranker model name must not be empty.")

        resolved_top_k = settings.final_top_k if default_top_k is None else default_top_k
        if resolved_top_k <= 0:
            raise ValueError(f"default_top_k must be > 0, got {resolved_top_k}.")

        resolved_max_candidates = (
            settings.rerank_candidates if max_candidates is None else max_candidates
        )
        if resolved_max_candidates <= 0:
            raise ValueError(f"max_candidates must be > 0, got {resolved_max_candidates}.")

        self.model_name = resolved_name.strip()
        self.default_top_k = resolved_top_k
        self.max_candidates = resolved_max_candidates
        self._injected_model = model

    def _get_model(self) -> Any:
        """Return the injected test model or the cached CrossEncoder instance."""
        if self._injected_model is not None:
            return self._injected_model
        return _load_cross_encoder(self.model_name)

    def rerank(
        self,
        query: str,
        candidate_chunks: list[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Score and reorder candidate chunks by descending Cross-Encoder relevance."""
        clean_query = query.strip() if query else ""
        if not clean_query:
            raise ValueError("Query must not be empty.")

        resolved_top_k = self.default_top_k if top_k is None else top_k
        if resolved_top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {resolved_top_k}.")

        if not candidate_chunks:
            return []

        candidates = candidate_chunks[: self.max_candidates]
        pairs = [(clean_query, chunk.text) for chunk in candidates]

        model = self._get_model()
        try:
            raw_scores = model.predict(pairs)
        except Exception as exc:
            raise RerankingError(
                f"Failed to rerank {len(candidates)} candidate(s) with '{self.model_name}': {exc}"
            ) from exc

        scores = _to_finite_float_scores(raw_scores, expected_count=len(candidates))

        scored_items = [
            (
                rerank_score,
                candidate.original_rank if candidate.original_rank is not None else candidate.rank,
                candidate,
            )
            for candidate, rerank_score in zip(candidates, scores, strict=True)
        ]
        # Sort descending by reranker score; break ties deterministically by original rank.
        scored_items.sort(key=lambda item: (-item[0], item[1]))

        reranked_results: list[RetrievalResult] = []
        for final_rank, (rerank_score, orig_rank, candidate) in enumerate(
            scored_items[:resolved_top_k],
            start=1,
        ):
            orig_score = (
                candidate.original_score
                if candidate.original_score is not None
                else candidate.score
            )
            orig_score_type = (
                candidate.original_score_type
                if candidate.original_score_type is not None
                else candidate.score_type
            )
            reranked_results.append(
                candidate.model_copy(
                    update={
                        "rank": final_rank,
                        "final_rank": final_rank,
                        "score": rerank_score,
                        "score_type": "cross_encoder_logit",
                        "original_rank": orig_rank,
                        "original_score": orig_score,
                        "original_score_type": orig_score_type,
                        "reranker_score": rerank_score,
                        "reranked": True,
                    }
                )
            )

        return reranked_results
