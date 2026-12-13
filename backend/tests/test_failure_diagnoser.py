"""Unit tests for Phase 10 Retrieval Failure Diagnoser (7 categories, validation, LLM/policy)."""

import json

import httpx
import pytest
from pydantic import ValidationError

from backend.app.schemas.diagnosis import (
    FailureCategory,
    FailureDiagnosis,
    RepairActionType,
)
from backend.app.schemas.evidence import EvidenceInspectionResult
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.failure_diagnoser import (
    FailureDiagnoser,
    _LLMDiagnosisPayload,
    diagnose_failure,
)


def _chunk(
    chunk_id: str,
    text: str,
    *,
    rank: int = 1,
    score: float = 0.75,
    score_type: str = "cosine_similarity",
    original_rank: int | None = None,
    reranked: bool = False,
    vector_rank: int | None = None,
    bm25_rank: int | None = None,
    vector_score: float | None = None,
    bm25_score: float | None = None,
    retrieval_strategy: str | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        document_id="doc_1",
        document_name="policy.txt",
        chunk_index=rank - 1,
        page_number=1,
        text=text,
        rank=rank,
        score=score,
        score_type=score_type,
        original_rank=original_rank,
        reranked=reranked,
        vector_rank=vector_rank,
        bm25_rank=bm25_rank,
        vector_score=vector_score,
        bm25_score=bm25_score,
        retrieval_strategy=retrieval_strategy,
    )


def _inspection(
    *,
    is_sufficient: bool = False,
    relevance: float = 0.35,
    coverage: float = 0.40,
    completeness: float = 0.35,
    missing_aspects: list[str] | None = None,
    supporting_chunk_ids: list[str] | None = None,
    quality_issues: list[str] | None = None,
) -> EvidenceInspectionResult:
    return EvidenceInspectionResult(
        is_sufficient=is_sufficient,
        relevance_score=relevance,
        coverage_score=coverage,
        completeness_score=completeness,
        missing_aspects=missing_aspects or [],
        supporting_chunk_ids=supporting_chunk_ids or [],
        explanation="Test inspection outcome.",
        inspection_method="heuristic",
        quality_issues=quality_issues or [],
    )


def test_diagnose_keyword_mismatch() -> None:
    """High semantic similarity with near-zero lexical overlap diagnoses keyword_mismatch."""
    chunks = [
        _chunk(
            "c1",
            "Scholarship stipends are disbursed in two equal semester installments.",
            score=0.72,
            score_type="cosine_similarity",
            vector_score=0.72,
            bm25_score=0.0,
            vector_rank=1,
            retrieval_strategy="hybrid",
        )
    ]
    inspection = _inspection(
        relevance=0.52,
        coverage=0.0,
        completeness=0.30,
        missing_aspects=["financial remuneration disbursed"],
        supporting_chunk_ids=[],
    )
    result = diagnose_failure("How is financial remuneration paid?", chunks, inspection)

    assert result.primary_failure == FailureCategory.KEYWORD_MISMATCH
    assert RepairActionType.QUERY_REWRITING in result.recommended_actions
    assert result.diagnostic_signals["max_lexical_overlap"] <= 0.15


def test_diagnose_semantic_retrieval_failure() -> None:
    """Weak vector score with BM25/lexical matches diagnoses semantic_retrieval_failure."""
    chunks = [
        _chunk(
            "c1",
            "Policy code PLC-2026 covers campus placement registration.",
            score=0.28,
            score_type="cosine_similarity",
            vector_score=0.28,
            bm25_score=4.2,
            bm25_rank=1,
            retrieval_strategy="vector",
        )
    ]
    inspection = _inspection(
        relevance=0.28,
        coverage=0.50,
        completeness=0.30,
        missing_aspects=["PLC-2026 registration"],
        supporting_chunk_ids=[],
    )
    result = diagnose_failure(
        "What is PLC-2026 registration policy?",
        chunks,
        inspection,
        diagnostic_context={"vector_probe_count": 0, "bm25_probe_count": 2},
    )

    assert result.primary_failure == FailureCategory.SEMANTIC_RETRIEVAL_FAILURE
    assert RepairActionType.STRATEGY_SWITCH in result.recommended_actions


def test_diagnose_keyword_retrieval_failure() -> None:
    """BM25 zero hits with vector probe hits diagnoses keyword_retrieval_failure."""
    inspection = _inspection(
        relevance=0.0,
        coverage=0.0,
        completeness=0.0,
        missing_aspects=["monthly allowance"],
        supporting_chunk_ids=[],
    )
    result = diagnose_failure(
        "What is the monthly allowance for scholars?",
        [],
        inspection,
        diagnostic_context={"vector_probe_count": 3, "bm25_probe_count": 0},
    )

    assert result.primary_failure == FailureCategory.KEYWORD_RETRIEVAL_FAILURE
    assert RepairActionType.STRATEGY_SWITCH in result.recommended_actions


def test_diagnose_ranking_failure() -> None:
    """Supporting chunk ranked low (or found only at larger K) diagnoses ranking_failure."""
    chunks = [
        _chunk("c_noise_1", "Cafeteria breakfast timings are 7:30 to 9:30 AM.", rank=1, score=0.55),
        _chunk("c_noise_2", "Gymnasium opens at 6:00 AM daily.", rank=2, score=0.52),
        _chunk("c_noise_3", "Parking permits are issued at gate 2.", rank=3, score=0.49),
        _chunk(
            "c_support",
            "Students must hold a minimum cumulative CGPA of 7.0 for placement.",
            rank=4,
            score=0.78,
        ),
    ]
    inspection = _inspection(
        relevance=0.65,
        coverage=0.60,
        completeness=0.45,
        supporting_chunk_ids=["c_support"],
    )
    result = diagnose_failure("What is the minimum CGPA for placement?", chunks, inspection)

    assert result.primary_failure == FailureCategory.RANKING_FAILURE
    assert result.diagnostic_signals["best_supporting_rank"] == 4
    assert RepairActionType.RERANKING in result.recommended_actions

    # expanded_k_found_new_candidates must not trigger ranking_failure when rank 1 already supports.
    rank1_chunks = [
        _chunk(
            "c_top",
            "Campus hostel policy mentions general campus facilities and rules.",
            rank=1,
            score=0.50,
        )
    ]
    rank1_insp = _inspection(
        relevance=0.45,
        coverage=0.0,
        completeness=0.35,
        supporting_chunk_ids=["c_top"],
    )
    rank1_res = diagnose_failure(
        "What is the campus swimming pool timing?",
        rank1_chunks,
        rank1_insp,
        diagnostic_context={"expanded_k_found_new_candidates": True},
    )
    assert rank1_res.primary_failure != FailureCategory.RANKING_FAILURE


def test_diagnose_multi_part_question() -> None:
    """Multi-aspect query with missing aspect(s) diagnoses multi_part_question."""
    chunks = [
        _chunk(
            "c1",
            "Final-year students need a minimum cumulative CGPA of 7.0 for placement.",
            rank=1,
            score=0.82,
        )
    ]
    inspection = _inspection(
        relevance=0.75,
        coverage=0.50,
        completeness=0.45,
        missing_aspects=["hostel curfew"],
        supporting_chunk_ids=["c1"],
    )
    result = diagnose_failure(
        "What minimum CGPA is required for placement and what is the hostel curfew?",
        chunks,
        inspection,
    )

    assert result.primary_failure == FailureCategory.MULTI_PART_QUESTION
    assert RepairActionType.QUERY_DECOMPOSITION in result.recommended_actions


def test_diagnose_insufficient_context() -> None:
    """Fragmented/short passage with missing adjacent chunks diagnoses insufficient_context."""
    chunks = [
        _chunk(
            "c1",
            "...minimum CGPA of 7.0 applies only when",
            rank=1,
            score=0.78,
        )
    ]
    inspection = _inspection(
        relevance=0.72,
        coverage=0.60,
        completeness=0.40,
        supporting_chunk_ids=["c1"],
    )
    result = diagnose_failure(
        "What is the minimum CGPA policy?",
        chunks,
        inspection,
        diagnostic_context={"missing_adjacent_neighbor_count": 2},
    )

    assert result.primary_failure == FailureCategory.INSUFFICIENT_CONTEXT
    assert RepairActionType.ADJACENT_CHUNK_RETRIEVAL in result.recommended_actions


def test_diagnose_potentially_unavailable_and_epistemic_honesty() -> None:
    """Empty retrieval with no probe hits diagnoses potentially_unavailable honestly."""
    inspection = _inspection(
        relevance=0.0,
        coverage=0.0,
        completeness=0.0,
        missing_aspects=["No passages were retrieved for the query."],
        supporting_chunk_ids=[],
    )
    result = diagnose_failure("What is the campus swimming pool timing?", [], inspection)

    assert result.primary_failure == FailureCategory.POTENTIALLY_UNAVAILABLE
    assert RepairActionType.BROADER_RETRIEVAL in result.recommended_actions
    lowered = result.explanation.lower()
    assert "potentially unavailable" in lowered
    assert "does not exist" not in lowered


def test_schema_rejects_unsupported_failure_categories_and_actions() -> None:
    """Pydantic validation must reject invalid categories (including 'none') and actions."""
    with pytest.raises(ValidationError):
        FailureDiagnosis(
            primary_failure="none",  # type: ignore[arg-type]
            secondary_failures=[],
            explanation="Invalid",
            recommended_actions=[],
            diagnostic_signals={},
            diagnosis_method="rule_based",
        )

    with pytest.raises(ValidationError):
        FailureDiagnosis(
            primary_failure=FailureCategory.RANKING_FAILURE,
            secondary_failures=["made_up_failure"],  # type: ignore[list-item]
            explanation="Invalid secondary",
            recommended_actions=[],
            diagnostic_signals={},
            diagnosis_method="rule_based",
        )

    with pytest.raises(ValidationError):
        FailureDiagnosis(
            primary_failure=FailureCategory.RANKING_FAILURE,
            secondary_failures=[],
            explanation="Invalid action",
            recommended_actions=["delete_database"],  # type: ignore[list-item]
            diagnostic_signals={},
            diagnosis_method="rule_based",
        )

    with pytest.raises(ValidationError):
        _LLMDiagnosisPayload.model_validate(
            {
                "primary_failure": "unsupported_cat",
                "secondary_failures": [],
                "recommended_actions": ["reranking"],
                "explanation": "bad",
            }
        )


def test_rule_based_diagnosis_is_deterministic() -> None:
    """Identical inputs must produce identical rule-based FailureDiagnosis outputs."""
    chunks = [_chunk("c1", "Library fine is 5 INR per day.", rank=1, score=0.45)]
    inspection = _inspection(
        relevance=0.45, coverage=0.5, completeness=0.4, supporting_chunk_ids=[]
    )
    first = diagnose_failure("What is the library fine?", chunks, inspection, mode="rule_based")
    second = diagnose_failure("What is the library fine?", chunks, inspection, mode="rule_based")
    assert first == second


def test_combined_mode_records_disagreement_and_policies() -> None:
    """Combined mode must transparently record disagreement under both policies."""

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert "UNTRUSTED DATA" in body["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "primary_failure": "keyword_mismatch",
                            "secondary_failures": [],
                            "recommended_actions": ["query_rewriting", "query_expansion"],
                            "referenced_chunk_ids": ["c1", "fake_chunk_99"],
                            "explanation": "Query terminology differs from passage wording.",
                        }
                    )
                }
            },
        )

    chunks = [
        _chunk(
            "c1",
            "Cafeteria menu excludes weekend snacks.",
            rank=1,
            score=0.20,
            score_type="cosine_similarity",
        )
    ]
    inspection = _inspection(
        relevance=0.20,
        coverage=0.0,
        completeness=0.15,
        missing_aspects=["stipend disbursement"],
        supporting_chunk_ids=[],
    )

    # Ambiguous Stage A (potentially_unavailable on non-empty chunks) -> LLM adopted.
    prefer_llm = FailureDiagnoser(
        diagnosis_mode="combined",
        diagnosis_policy="prefer_llm_when_ambiguous",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    res_llm = prefer_llm.diagnose_failure("How is stipend disbursed?", chunks, inspection)
    assert res_llm.diagnosis_method == "combined"
    assert res_llm.primary_failure == FailureCategory.KEYWORD_MISMATCH
    assert FailureCategory.POTENTIALLY_UNAVAILABLE in res_llm.secondary_failures
    assert res_llm.diagnostic_signals["signals_disagreed"] is True
    assert res_llm.diagnostic_signals["stage_a_rule_diagnosis"]["primary_failure"] == (
        "potentially_unavailable"
    )
    assert res_llm.diagnostic_signals["stage_b_llm_diagnosis"]["primary_failure"] == (
        "keyword_mismatch"
    )
    assert res_llm.diagnostic_signals["stage_b_llm_diagnosis"][
        "hallucinated_chunk_ids_stripped"
    ] == ["fake_chunk_99"]

    # rule_first retains Stage A while still recording Stage B disagreement.
    rule_first = FailureDiagnoser(
        diagnosis_mode="combined",
        diagnosis_policy="rule_first",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    res_rule = rule_first.diagnose_failure("How is stipend disbursed?", chunks, inspection)
    assert res_rule.primary_failure == FailureCategory.POTENTIALLY_UNAVAILABLE
    assert FailureCategory.KEYWORD_MISMATCH in res_rule.secondary_failures
    assert res_rule.diagnostic_signals["signals_disagreed"] is True


@pytest.mark.parametrize(
    "transport_fn",
    [
        lambda _req: (_ for _ in ()).throw(httpx.ReadTimeout("timed out")),
        lambda _req: (_ for _ in ()).throw(httpx.ConnectError("connection refused")),
        lambda _req: httpx.Response(500, json={"error": "server error"}),
        lambda _req: httpx.Response(200, json={"message": {"content": "not json"}}),
        lambda _req: httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "primary_failure": "invented_category",
                            "recommended_actions": ["reranking"],
                        }
                    )
                }
            },
        ),
    ],
)
def test_llm_failures_fall_back_cleanly_to_stage_a(transport_fn) -> None:
    """Timeouts, HTTP errors, and invalid LLM JSON/enums fall back to Stage A cleanly."""
    diagnoser = FailureDiagnoser(
        diagnosis_mode="llm_assisted",
        http_client=httpx.Client(transport=httpx.MockTransport(transport_fn)),
    )
    chunks = [_chunk("c1", "Unrelated text.", rank=1, score=0.15)]
    inspection = _inspection(
        relevance=0.15, coverage=0.0, completeness=0.1, supporting_chunk_ids=[]
    )

    result = diagnoser.diagnose_failure("What is the CGPA cutoff?", chunks, inspection)
    assert result.diagnosis_method == "rule_based"
    assert result.diagnostic_signals["fallback_used"] is True
    assert result.primary_failure == FailureCategory.POTENTIALLY_UNAVAILABLE


def test_sufficient_evidence_returns_empty_recommended_actions() -> None:
    """When evidence is already sufficient, diagnoser returns no repair actions."""
    chunks = [_chunk("c1", "Minimum CGPA is 7.0.", rank=1, score=0.90)]
    inspection = _inspection(
        is_sufficient=True,
        relevance=0.90,
        coverage=1.0,
        completeness=0.90,
        supporting_chunk_ids=["c1"],
    )
    result = diagnose_failure("What is the minimum CGPA?", chunks, inspection)
    assert result.recommended_actions == []
    assert result.diagnostic_signals["evidence_already_sufficient"] is True
