"""Retrieval evaluation metrics and reproducible experiment execution service.

All metric functions are independent of FastAPI and Streamlit so they can be
unit-tested directly and reused by future Evidence-Repair RAG modules.
"""

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.app.config import Settings, validate_hybrid_weights, validate_rrf_constant
from backend.app.models.chunk import Chunk
from backend.app.models.experiment import Experiment, ExperimentQuestionResult
from backend.app.schemas.dataset import Answerability, FailureCategory, QuestionType
from backend.app.schemas.experiment import (
    ExperimentDetailResponse,
    ExperimentRunRequest,
    ExperimentSummary,
    QuestionEvaluationResult,
)
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.dataset_service import get_dataset
from backend.app.services.retrieval_service import (
    InvalidStrategyError,
    RetrievalService,
    VectorRetriever,
)


class EvaluationError(ValueError):
    """Raised when an evaluation run or metric calculation cannot be completed."""


class MissingRelevanceLabelsError(EvaluationError):
    """Raised when a metric requiring ground-truth labels receives none."""


class ExperimentNotFoundError(Exception):
    """Raised when a requested experiment_id does not exist."""


@dataclass(frozen=True)
class AggregateMetrics:
    """Dataset-level aggregate retrieval metrics across labeled questions."""

    question_count: int
    labeled_question_count: int
    skipped_unlabeled_count: int
    avg_precision_at_k: float
    avg_recall_at_k: float
    mrr: float
    hit_rate_at_k: float
    avg_latency_ms: float


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    """Return unique non-blank IDs in their original order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        cleaned = item.strip() if item else ""
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return ordered


def _validate_k(k: int) -> None:
    """Ensure cutoff K is strictly positive."""
    if k <= 0:
        raise ValueError(f"k must be greater than 0, got {k}.")


def precision_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Sequence[str],
    k: int,
) -> float:
    """Compute Precision@K: ``(|retrieved_top_k ∩ relevant_chunks|) / K``.

    Raises ``ValueError`` when ``k <= 0``.
    """
    _validate_k(k)
    top_k_ids = _dedupe_preserve_order(retrieved_chunk_ids)[:k]
    relevant_set = set(_dedupe_preserve_order(relevant_chunk_ids))
    hits = sum(1 for chunk_id in top_k_ids if chunk_id in relevant_set)
    return hits / float(k)


def recall_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Sequence[str],
    k: int,
) -> float:
    """Compute Recall@K: ``(|retrieved_top_k ∩ relevant_chunks|) / |relevant_chunks|``.

    Raises ``ValueError`` when ``k <= 0`` and ``MissingRelevanceLabelsError`` when
    ``relevant_chunk_ids`` is empty.
    """
    _validate_k(k)
    relevant_set = set(_dedupe_preserve_order(relevant_chunk_ids))
    if not relevant_set:
        raise MissingRelevanceLabelsError(
            "Recall@K is undefined when relevant_chunk_ids is empty."
        )

    top_k_ids = _dedupe_preserve_order(retrieved_chunk_ids)[:k]
    hits = sum(1 for chunk_id in top_k_ids if chunk_id in relevant_set)
    return hits / float(len(relevant_set))


def reciprocal_rank_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Sequence[str],
    k: int,
) -> float:
    """Compute Reciprocal Rank@K: ``1 / rank_of_first_relevant_chunk`` or ``0.0``.

    Raises ``ValueError`` when ``k <= 0`` and ``MissingRelevanceLabelsError`` when
    ``relevant_chunk_ids`` is empty.
    """
    _validate_k(k)
    relevant_set = set(_dedupe_preserve_order(relevant_chunk_ids))
    if not relevant_set:
        raise MissingRelevanceLabelsError(
            "Reciprocal Rank is undefined when relevant_chunk_ids is empty."
        )

    top_k_ids = _dedupe_preserve_order(retrieved_chunk_ids)[:k]
    for rank_idx, chunk_id in enumerate(top_k_ids, start=1):
        if chunk_id in relevant_set:
            return 1.0 / float(rank_idx)
    return 0.0


def hit_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Sequence[str],
    k: int,
) -> float:
    """Compute Hit@K: ``1.0`` if any relevant chunk appears in top K else ``0.0``.

    Raises ``ValueError`` when ``k <= 0`` and ``MissingRelevanceLabelsError`` when
    ``relevant_chunk_ids`` is empty.
    """
    _validate_k(k)
    relevant_set = set(_dedupe_preserve_order(relevant_chunk_ids))
    if not relevant_set:
        raise MissingRelevanceLabelsError(
            "Hit@K is undefined when relevant_chunk_ids is empty."
        )

    top_k_ids = _dedupe_preserve_order(retrieved_chunk_ids)[:k]
    return 1.0 if any(chunk_id in relevant_set for chunk_id in top_k_ids) else 0.0


def _build_retrieval_metrics_dict(
    precision: float | None,
    recall: float | None,
    reciprocal_rank: float | None,
    hit: float | None,
) -> dict[str, float | None]:
    """Return structured per-question retrieval metrics dictionary."""
    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "reciprocal_rank": reciprocal_rank,
        "hit_at_k": hit,
    }


def evaluate_question_retrieval(
    question_id: str,
    question_text: str,
    retrieved_results: Sequence[RetrievalResult],
    relevant_chunk_ids: Sequence[str],
    k: int,
    latency_ms: float,
    *,
    expected_answer: str | None = None,
    answerability: Answerability | None = None,
    failure_category: FailureCategory | None = None,
    question_type: QuestionType | None = None,
) -> QuestionEvaluationResult:
    """Evaluate retrieved results for one question, handling missing labels explicitly."""
    _validate_k(k)
    normalized_relevant = _dedupe_preserve_order(relevant_chunk_ids)
    retrieved_list = list(retrieved_results)
    retrieved_ids = [item.chunk_id for item in retrieved_list]

    if not normalized_relevant:
        return QuestionEvaluationResult(
            question_id=question_id,
            question_text=question_text,
            status="skipped_unlabeled",
            relevant_chunk_ids=[],
            retrieved_chunk_ids=retrieved_ids,
            retrieved_chunks=retrieved_list,
            precision_at_k=None,
            recall_at_k=None,
            reciprocal_rank=None,
            hit_at_k=None,
            retrieval_metrics=_build_retrieval_metrics_dict(None, None, None, None),
            latency_ms=latency_ms,
            expected_answer=expected_answer,
            generated_answer=None,
            answer_correctness=None,
            faithfulness=None,
            citation_correctness=None,
            answerability=answerability,
            failure_category=failure_category,
            question_type=question_type,
            abstention_result=None,
        )

    precision_val = precision_at_k(retrieved_ids, normalized_relevant, k)
    recall_val = recall_at_k(retrieved_ids, normalized_relevant, k)
    rr_val = reciprocal_rank_at_k(retrieved_ids, normalized_relevant, k)
    hit_val = hit_at_k(retrieved_ids, normalized_relevant, k)

    return QuestionEvaluationResult(
        question_id=question_id,
        question_text=question_text,
        status="evaluated",
        relevant_chunk_ids=normalized_relevant,
        retrieved_chunk_ids=retrieved_ids,
        retrieved_chunks=retrieved_list,
        precision_at_k=precision_val,
        recall_at_k=recall_val,
        reciprocal_rank=rr_val,
        hit_at_k=hit_val,
        retrieval_metrics=_build_retrieval_metrics_dict(
            precision_val, recall_val, rr_val, hit_val
        ),
        latency_ms=latency_ms,
        expected_answer=expected_answer,
        generated_answer=None,
        answer_correctness=None,
        faithfulness=None,
        citation_correctness=None,
        answerability=answerability,
        failure_category=failure_category,
        question_type=question_type,
        abstention_result=None,
    )


def compute_aggregate_metrics(
    question_results: Sequence[QuestionEvaluationResult],
) -> AggregateMetrics:
    """Compute dataset-level averages excluding unlabeled questions from denominators."""
    evaluated = [item for item in question_results if item.status == "evaluated"]
    skipped = len(question_results) - len(evaluated)
    if not evaluated:
        raise EvaluationError(
            "Cannot compute evaluation metrics: dataset contains no labeled questions."
        )

    count = float(len(evaluated))
    return AggregateMetrics(
        question_count=len(question_results),
        labeled_question_count=len(evaluated),
        skipped_unlabeled_count=skipped,
        avg_precision_at_k=sum(float(item.precision_at_k) for item in evaluated) / count,
        avg_recall_at_k=sum(float(item.recall_at_k) for item in evaluated) / count,
        mrr=sum(float(item.reciprocal_rank) for item in evaluated) / count,
        hit_rate_at_k=sum(float(item.hit_at_k) for item in evaluated) / count,
        avg_latency_ms=sum(float(item.latency_ms) for item in evaluated) / count,
    )


def _resolve_embedding_model_name(
    retrieval_service: RetrievalService,
    settings: Settings,
    strategy: str,
) -> str | None:
    """Return the active embedding model name when dense retrieval is used."""
    if strategy not in ("vector", "hybrid", "rrf"):
        return None

    vector_retriever = retrieval_service._retrievers.get("vector")
    if isinstance(vector_retriever, VectorRetriever):
        return vector_retriever.embedding_service.model_name
    return settings.embedding_model


def _write_experiment_trace(
    experiments_dir: str | Path,
    detail: ExperimentDetailResponse,
) -> str:
    """Persist full experiment configuration and question traces as JSON."""
    target_dir = Path(experiments_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    trace_path = target_dir / f"{detail.experiment_id}.json"
    trace_path.write_text(
        json.dumps(detail.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return str(trace_path)


def to_experiment_summary(experiment: Experiment) -> ExperimentSummary:
    """Convert an Experiment ORM row into an ExperimentSummary schema."""
    return ExperimentSummary(
        experiment_id=experiment.id,
        dataset_id=experiment.dataset_id,
        dataset_name=experiment.dataset_name,
        retrieval_strategy=experiment.retrieval_strategy,
        embedding_model=experiment.embedding_model,
        chunk_size=experiment.chunk_size,
        chunk_overlap=experiment.chunk_overlap,
        top_k=experiment.top_k,
        initial_top_k=experiment.initial_top_k,
        dense_weight=experiment.dense_weight,
        bm25_weight=experiment.bm25_weight,
        rrf_constant=experiment.rrf_constant,
        reranking_enabled=experiment.reranking_enabled,
        reranker_model=experiment.reranker_model,
        question_count=experiment.question_count,
        labeled_question_count=experiment.labeled_question_count,
        skipped_unlabeled_count=experiment.skipped_unlabeled_count,
        avg_precision_at_k=experiment.avg_precision_at_k,
        avg_recall_at_k=experiment.avg_recall_at_k,
        mrr=experiment.mrr,
        hit_rate_at_k=experiment.hit_rate_at_k,
        avg_latency_ms=experiment.avg_latency_ms,
        created_at=experiment.created_at,
    )


def to_experiment_detail(experiment: Experiment) -> ExperimentDetailResponse:
    """Convert an Experiment ORM row with question traces into ExperimentDetailResponse."""
    summary = to_experiment_summary(experiment)
    question_results = [
        QuestionEvaluationResult(
            question_id=row.question_id,
            question_text=row.question_text,
            status=row.status,
            relevant_chunk_ids=list(row.relevant_chunk_ids),
            retrieved_chunk_ids=[item["chunk_id"] for item in row.retrieved_chunks],
            retrieved_chunks=[RetrievalResult(**item) for item in row.retrieved_chunks],
            precision_at_k=row.precision_at_k,
            recall_at_k=row.recall_at_k,
            reciprocal_rank=row.reciprocal_rank,
            hit_at_k=row.hit_at_k,
            retrieval_metrics=_build_retrieval_metrics_dict(
                row.precision_at_k,
                row.recall_at_k,
                row.reciprocal_rank,
                row.hit_at_k,
            ),
            latency_ms=row.latency_ms,
            expected_answer=row.expected_answer,
            generated_answer=row.generated_answer,
            answer_correctness=row.answer_correctness,
            faithfulness=row.faithfulness,
            citation_correctness=row.citation_correctness,
            answerability=cast(Answerability | None, row.answerability),
            failure_category=cast(FailureCategory | None, row.failure_category),
            question_type=cast(QuestionType | None, row.question_type),
            abstention_result=row.abstention_result,
        )
        for row in experiment.question_results
    ]
    return ExperimentDetailResponse(
        **summary.model_dump(),
        trace_file_path=experiment.trace_file_path,
        question_results=question_results,
    )


def run_experiment(
    db: Session,
    retrieval_service: RetrievalService,
    settings: Settings,
    payload: ExperimentRunRequest,
) -> Experiment:
    """Execute retrieval evaluation across a dataset and persist results + traces."""
    dataset = get_dataset(db, payload.dataset_id)
    if not dataset.questions:
        raise EvaluationError(
            f"Dataset '{dataset.id}' has no questions to evaluate."
        )

    corpus_chunk_count = int(db.scalar(select(func.count(Chunk.id))) or 0)
    if corpus_chunk_count == 0:
        raise EvaluationError(
            "Cannot run experiment on an empty document corpus. Upload documents first."
        )

    strategy = payload.retrieval_strategy
    if strategy not in retrieval_service.supported_strategies:
        available = ", ".join(retrieval_service.supported_strategies)
        raise InvalidStrategyError(
            f"Unsupported retrieval strategy '{strategy}'. Available: {available}."
        )

    resolved_top_k = (
        payload.top_k
        if payload.top_k is not None
        else (settings.final_top_k if payload.reranking_enabled else settings.default_top_k)
    )
    if resolved_top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {resolved_top_k}.")

    is_hybrid = strategy == "hybrid"
    used_dense_weight: float | None = None
    used_bm25_weight: float | None = None
    if is_hybrid:
        used_dense_weight = (
            payload.dense_weight if payload.dense_weight is not None else settings.dense_weight
        )
        used_bm25_weight = (
            payload.bm25_weight if payload.bm25_weight is not None else settings.bm25_weight
        )
        validate_hybrid_weights(used_dense_weight, used_bm25_weight)

    is_rrf = strategy == "rrf"
    used_rrf_constant: int | None = None
    if is_rrf:
        used_rrf_constant = (
            payload.rrf_constant if payload.rrf_constant is not None else settings.rrf_constant
        )
        validate_rrf_constant(used_rrf_constant)

    used_initial_top_k: int | None = None
    if payload.reranking_enabled or is_hybrid or is_rrf:
        used_initial_top_k = (
            payload.initial_top_k
            if payload.initial_top_k is not None
            else max(settings.initial_retrieval_top_k, resolved_top_k)
        )
        if used_initial_top_k < resolved_top_k:
            raise ValueError(
                f"initial_top_k ({used_initial_top_k}) must be >= top_k ({resolved_top_k})."
            )

    used_embedding_model = _resolve_embedding_model_name(
        retrieval_service=retrieval_service,
        settings=settings,
        strategy=strategy,
    )
    used_reranker_model = (
        retrieval_service.reranker_model_name if payload.reranking_enabled else None
    )

    question_eval_results: list[QuestionEvaluationResult] = []
    for question in dataset.questions:
        normalized_labels = _dedupe_preserve_order(question.relevant_chunk_ids or [])
        q_answerability = cast(
            Answerability, question.answerability or "answerable"
        )
        q_failure = cast(FailureCategory, question.failure_category or "none")
        q_type = cast(QuestionType | None, question.question_type)

        start_time = time.perf_counter()
        retrieved = retrieval_service.search(
            query=question.question_text,
            strategy=strategy,
            top_k=resolved_top_k,
            rerank=payload.reranking_enabled,
            initial_top_k=used_initial_top_k,
            dense_weight=used_dense_weight,
            bm25_weight=used_bm25_weight,
            rrf_constant=used_rrf_constant,
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        question_eval_results.append(
            evaluate_question_retrieval(
                question_id=question.id,
                question_text=question.question_text,
                retrieved_results=retrieved,
                relevant_chunk_ids=normalized_labels,
                k=resolved_top_k,
                latency_ms=elapsed_ms,
                expected_answer=question.expected_answer,
                answerability=q_answerability,
                failure_category=q_failure,
                question_type=q_type,
            )
        )

    aggregate = compute_aggregate_metrics(question_eval_results)
    experiment_id = f"exp_{uuid4().hex[:12]}"

    experiment = Experiment(
        id=experiment_id,
        dataset_id=dataset.id,
        dataset_name=dataset.dataset_name,
        retrieval_strategy=strategy,
        embedding_model=used_embedding_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k=resolved_top_k,
        initial_top_k=used_initial_top_k,
        dense_weight=used_dense_weight,
        bm25_weight=used_bm25_weight,
        rrf_constant=used_rrf_constant,
        reranking_enabled=payload.reranking_enabled,
        reranker_model=used_reranker_model,
        question_count=aggregate.question_count,
        labeled_question_count=aggregate.labeled_question_count,
        skipped_unlabeled_count=aggregate.skipped_unlabeled_count,
        avg_precision_at_k=aggregate.avg_precision_at_k,
        avg_recall_at_k=aggregate.avg_recall_at_k,
        mrr=aggregate.mrr,
        hit_rate_at_k=aggregate.hit_rate_at_k,
        avg_latency_ms=aggregate.avg_latency_ms,
    )
    result_rows = [
        ExperimentQuestionResult(
            experiment_id=experiment_id,
            question_id=item.question_id,
            question_text=item.question_text,
            relevant_chunk_ids=item.relevant_chunk_ids,
            retrieved_chunks=[chunk.model_dump() for chunk in item.retrieved_chunks],
            status=item.status,
            precision_at_k=item.precision_at_k,
            recall_at_k=item.recall_at_k,
            reciprocal_rank=item.reciprocal_rank,
            hit_at_k=item.hit_at_k,
            latency_ms=item.latency_ms,
            expected_answer=item.expected_answer,
            answerability=item.answerability,
            failure_category=item.failure_category,
            question_type=item.question_type,
            generated_answer=None,
            answer_correctness=None,
            faithfulness=None,
            citation_correctness=None,
            abstention_result=None,
        )
        for item in question_eval_results
    ]

    db.add(experiment)
    db.add_all(result_rows)
    db.flush()
    db.refresh(experiment)

    detail_for_trace = to_experiment_detail(experiment)
    trace_path = _write_experiment_trace(settings.experiments_directory, detail_for_trace)
    experiment.trace_file_path = trace_path
    db.commit()
    db.refresh(experiment)
    return experiment


def list_experiments(db: Session) -> list[Experiment]:
    """Return all saved experiments ordered newest first."""
    stmt = select(Experiment).order_by(Experiment.created_at.desc())
    return list(db.scalars(stmt).all())


def get_experiment(db: Session, experiment_id: str) -> Experiment:
    """Return a saved experiment with traces, or raise ExperimentNotFoundError."""
    stmt = (
        select(Experiment)
        .options(selectinload(Experiment.question_results))
        .where(Experiment.id == experiment_id)
    )
    experiment = db.scalars(stmt).first()
    if experiment is None:
        raise ExperimentNotFoundError(f"Experiment '{experiment_id}' not found.")
    return experiment
