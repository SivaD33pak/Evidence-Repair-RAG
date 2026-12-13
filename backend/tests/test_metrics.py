"""Unit tests for Phase 6 retrieval evaluation metrics using manually computed examples."""

import pytest

from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.evaluation_service import (
    EvaluationError,
    MissingRelevanceLabelsError,
    compute_aggregate_metrics,
    evaluate_question_retrieval,
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


def _make_result(chunk_id: str, rank: int) -> RetrievalResult:
    """Build a minimal valid RetrievalResult for unit-testing evaluation."""
    return RetrievalResult(
        chunk_id=chunk_id,
        document_id="doc_1",
        document_name="sample.txt",
        chunk_index=rank - 1,
        page_number=None,
        text=f"Text for {chunk_id}",
        rank=rank,
        score=1.0 / rank,
        score_type="cosine_similarity",
    )


def test_precision_recall_rr_and_hit_manual_calculations() -> None:
    """Verify Precision@K, Recall@K, RR, and Hit@K against hand-computed values."""
    # Retrieved top-5: [c1, c2, c3, c4, c5]
    # Relevant chunks: {c2, c4, c6} -> 2 hits in top-5 (at ranks 2 and 4), 3 relevant total.
    retrieved = ["c1", "c2", "c3", "c4", "c5"]
    relevant = ["c2", "c4", "c6"]

    assert precision_at_k(retrieved, relevant, k=5) == pytest.approx(2 / 5)
    assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(2 / 3)
    assert reciprocal_rank_at_k(retrieved, relevant, k=5) == pytest.approx(1 / 2)
    assert hit_at_k(retrieved, relevant, k=5) == pytest.approx(1.0)

    # At k=1, only c1 is inspected -> 0 hits.
    assert precision_at_k(retrieved, relevant, k=1) == pytest.approx(0.0)
    assert recall_at_k(retrieved, relevant, k=1) == pytest.approx(0.0)
    assert reciprocal_rank_at_k(retrieved, relevant, k=1) == pytest.approx(0.0)
    assert hit_at_k(retrieved, relevant, k=1) == pytest.approx(0.0)


def test_metrics_handle_fewer_retrieved_than_k_and_no_hits() -> None:
    """Precision@K divides by K even when fewer than K passages are returned."""
    retrieved = ["c1", "c2"]
    relevant = ["c2"]
    assert precision_at_k(retrieved, relevant, k=4) == pytest.approx(1 / 4)
    assert recall_at_k(retrieved, relevant, k=4) == pytest.approx(1.0)
    assert reciprocal_rank_at_k(retrieved, relevant, k=4) == pytest.approx(1 / 2)

    assert precision_at_k([], relevant, k=3) == pytest.approx(0.0)
    assert recall_at_k([], relevant, k=3) == pytest.approx(0.0)
    assert reciprocal_rank_at_k([], relevant, k=3) == pytest.approx(0.0)
    assert hit_at_k([], relevant, k=3) == pytest.approx(0.0)


@pytest.mark.parametrize("bad_k", [0, -1, -5])
def test_metrics_guard_against_non_positive_k(bad_k: int) -> None:
    """All metric functions must reject K <= 0 to prevent division by zero."""
    with pytest.raises(ValueError, match="k must be greater than 0"):
        precision_at_k(["c1"], ["c1"], k=bad_k)
    with pytest.raises(ValueError, match="k must be greater than 0"):
        recall_at_k(["c1"], ["c1"], k=bad_k)
    with pytest.raises(ValueError, match="k must be greater than 0"):
        reciprocal_rank_at_k(["c1"], ["c1"], k=bad_k)
    with pytest.raises(ValueError, match="k must be greater than 0"):
        hit_at_k(["c1"], ["c1"], k=bad_k)


def test_metrics_raise_explicitly_on_missing_relevance_labels() -> None:
    """Recall@K, RR, and Hit@K must never silently divide by zero or fake 0.0 on empty labels."""
    with pytest.raises(MissingRelevanceLabelsError):
        recall_at_k(["c1", "c2"], [], k=2)
    with pytest.raises(MissingRelevanceLabelsError):
        reciprocal_rank_at_k(["c1", "c2"], [], k=2)
    with pytest.raises(MissingRelevanceLabelsError):
        hit_at_k(["c1", "c2"], [], k=2)


def test_aggregate_metrics_exclude_unlabeled_questions_explicitly() -> None:
    """Unlabeled questions must be marked skipped and excluded from metric denominators."""
    q1 = evaluate_question_retrieval(
        question_id="q1",
        question_text="Q1",
        retrieved_results=[_make_result("c1", 1), _make_result("c2", 2)],
        relevant_chunk_ids=["c1"],
        k=2,
        latency_ms=10.0,
    )
    # P@2 = 0.5, R@2 = 1.0, RR = 1.0, Hit = 1.0

    q2 = evaluate_question_retrieval(
        question_id="q2",
        question_text="Q2",
        retrieved_results=[_make_result("c3", 1), _make_result("c4", 2)],
        relevant_chunk_ids=["c4", "c5"],
        k=2,
        latency_ms=20.0,
    )
    # P@2 = 0.5, R@2 = 0.5, RR = 0.5, Hit = 1.0

    q_unlabeled = evaluate_question_retrieval(
        question_id="q3",
        question_text="Q3 unlabeled",
        retrieved_results=[_make_result("c1", 1)],
        relevant_chunk_ids=[],
        k=2,
        latency_ms=5.0,
    )
    assert q_unlabeled.status == "skipped_unlabeled"
    assert q_unlabeled.precision_at_k is None
    assert q_unlabeled.recall_at_k is None

    agg = compute_aggregate_metrics([q1, q2, q_unlabeled])
    assert agg.question_count == 3
    assert agg.labeled_question_count == 2
    assert agg.skipped_unlabeled_count == 1
    assert agg.avg_precision_at_k == pytest.approx((0.5 + 0.5) / 2)
    assert agg.avg_recall_at_k == pytest.approx((1.0 + 0.5) / 2)
    assert agg.mrr == pytest.approx((1.0 + 0.5) / 2)
    assert agg.hit_rate_at_k == pytest.approx(1.0)
    assert agg.avg_latency_ms == pytest.approx(15.0)


def test_aggregate_metrics_fail_when_all_questions_are_unlabeled() -> None:
    """Evaluating a dataset with zero labeled questions must raise EvaluationError."""
    unlabeled_only = evaluate_question_retrieval(
        question_id="q_empty",
        question_text="Unlabeled",
        retrieved_results=[],
        relevant_chunk_ids=[],
        k=3,
        latency_ms=1.0,
    )
    with pytest.raises(EvaluationError, match="no labeled questions"):
        compute_aggregate_metrics([unlabeled_only])


def test_question_evaluation_preserves_extended_metadata_and_nullable_placeholders() -> None:
    """Extended question labels carry through without fabricating future Phase 15 scores."""
    evaluated = evaluate_question_retrieval(
        question_id="q_ext",
        question_text="What CGPA is required?",
        retrieved_results=[_make_result("c1", 1)],
        relevant_chunk_ids=["c1"],
        k=1,
        latency_ms=4.2,
        expected_answer="7.0 CGPA",
        answerability="answerable",
        failure_category="none",
        question_type="factual",
    )
    assert evaluated.retrieval_metrics == {
        "precision_at_k": 1.0,
        "recall_at_k": 1.0,
        "reciprocal_rank": 1.0,
        "hit_at_k": 1.0,
    }
    assert evaluated.expected_answer == "7.0 CGPA"
    assert evaluated.answerability == "answerable"
    assert evaluated.failure_category == "none"
    assert evaluated.question_type == "factual"
    assert evaluated.generated_answer is None
    assert evaluated.answer_correctness is None
    assert evaluated.faithfulness is None
    assert evaluated.citation_correctness is None
    assert evaluated.abstention_result is None
