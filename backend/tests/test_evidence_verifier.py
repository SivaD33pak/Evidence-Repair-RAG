"""Unit tests for Phase 13 EvidenceVerifier (7 dimensions, scale consistency, traceability)."""

from backend.app.schemas.evidence import EvidenceInspectionResult
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.evidence_inspector import (
    EVIDENCE_INSPECTOR_PROMPT_VERSION,
    EvidenceInspector,
    inspect_evidence,
)
from backend.app.services.evidence_verifier import EvidenceVerifier, verify_repair


def _chunk(
    chunk_id: str,
    text: str,
    *,
    rank: int = 1,
    score: float = 0.80,
    score_type: str = "hybrid_weighted_sum",
    doc_id: str = "doc_1",
    doc_name: str = "rules.txt",
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        document_id=doc_id,
        document_name=doc_name,
        chunk_index=rank - 1,
        page_number=1,
        text=text,
        rank=rank,
        score=score,
        score_type=score_type,
    )


def test_verify_repair_accepts_genuine_improvement_to_sufficiency() -> None:
    """Resolving missing aspects to sufficiency returns improvement and accept."""
    query = "What is the minimum CGPA and what is the hostel curfew?"
    prev_chunks = [
        _chunk("c1", "Placement requires a minimum cumulative CGPA of 7.5.", score=0.82),
    ]
    new_chunks = [
        _chunk("c1", "Placement requires a minimum cumulative CGPA of 7.5.", rank=1, score=0.82),
        _chunk(
            "c2",
            "Hostel curfew for all undergraduate residents is 10:30 PM.",
            rank=2,
            score=0.85,
            doc_id="doc_2",
            doc_name="hostel.txt",
        ),
    ]
    prev_insp = inspect_evidence(query, prev_chunks, mode="heuristic")
    new_insp = inspect_evidence(query, new_chunks, mode="heuristic")

    result = verify_repair(query, prev_chunks, new_chunks, prev_insp, new_insp)

    assert result.improved is True
    assert result.outcome == "improvement"
    assert result.decision == "accept"
    assert result.is_preliminary is False
    assert result.new_coverage > result.previous_coverage
    assert result.new_supporting_chunk_ids == ["c2"]
    assert result.removed_chunk_ids == []
    assert result.improvement_score > 0.0
    assert result.dimension_breakdown["coverage"]["resolved_aspects"]


def test_verify_repair_returns_continue_when_improved_but_still_incomplete() -> None:
    """Partial improvement (2 of 3 aspects) returns improved=True and decision='continue'."""
    query = "What is the minimum CGPA, what is the hostel curfew, and what is the library fine?"
    prev_chunks = [
        _chunk("c1", "Placement requires a minimum cumulative CGPA of 7.5.", score=0.82),
    ]
    new_chunks = [
        _chunk("c1", "Placement requires a minimum cumulative CGPA of 7.5.", rank=1, score=0.82),
        _chunk(
            "c2",
            "Hostel curfew for all undergraduate residents is 10:30 PM.",
            rank=2,
            score=0.84,
            doc_id="doc_2",
        ),
    ]
    prev_insp = inspect_evidence(query, prev_chunks, mode="heuristic")
    new_insp = inspect_evidence(query, new_chunks, mode="heuristic")

    result = verify_repair(query, prev_chunks, new_chunks, prev_insp, new_insp)

    assert prev_insp.is_sufficient is False
    assert new_insp.is_sufficient is False
    assert result.improved is True
    assert result.outcome == "improvement"
    assert result.decision == "continue"
    assert result.new_supporting_chunk_ids == ["c2"]


def test_verify_repair_rejects_raw_score_and_chunk_count_inflation() -> None:
    """Higher raw BM25 scores or extra irrelevant chunks alone must NOT count as improvement."""
    query = "What is the minimum CGPA and what is the hostel curfew?"
    prev_chunks = [
        _chunk(
            "c1",
            "Placement requires a minimum cumulative CGPA of 7.5.",
            score=0.70,
            score_type="cosine_similarity",
        ),
    ]
    # Larger candidate list + higher raw BM25 score, but same supporting chunk + irrelevant noise.
    repaired_chunks = [
        _chunk(
            "c1",
            "Placement requires a minimum cumulative CGPA of 7.5.",
            rank=1,
            score=14.5,
            score_type="bm25",
        ),
        _chunk(
            "c_noise_1",
            "Annual sports day takes place in February at the main stadium.",
            rank=2,
            score=9.2,
            score_type="bm25",
        ),
        _chunk(
            "c_noise_2",
            "Cafeteria serves breakfast between 7:30 AM and 9:30 AM.",
            rank=3,
            score=8.1,
            score_type="bm25",
        ),
    ]
    prev_insp = inspect_evidence(query, prev_chunks, mode="heuristic")
    new_insp = inspect_evidence(query, repaired_chunks, mode="heuristic")

    result = verify_repair(query, prev_chunks, repaired_chunks, prev_insp, new_insp)

    assert result.improved is False
    assert result.decision == "reject"
    assert result.outcome in ("no_meaningful_change", "degradation")
    assert result.new_supporting_chunk_ids == []


def test_verify_repair_rejects_degradation_from_duplicates_or_lost_support() -> None:
    """Duplicate additions or lost supporting chunks classify as degradation and reject."""
    query = "What is the minimum CGPA?"
    prev_chunks = [
        _chunk("c1", "Placement requires a minimum cumulative CGPA of 7.5.", score=0.86),
    ]
    prev_insp = inspect_evidence(query, prev_chunks, mode="heuristic")

    # Case A: Added near-duplicate chunks without new supporting information
    dup_chunks = [
        _chunk("c1", "Placement requires a minimum cumulative CGPA of 7.5.", rank=1, score=0.86),
        _chunk("c2", "Placement requires a minimum cumulative CGPA of 7.5!", rank=2, score=0.85),
    ]
    dup_insp = inspect_evidence(query, dup_chunks, mode="heuristic")
    dup_res = verify_repair(query, prev_chunks, dup_chunks, prev_insp, dup_insp)

    assert dup_res.improved is False
    assert dup_res.outcome == "degradation"
    assert dup_res.decision == "reject"
    assert dup_res.new_duplicate_count == 1

    # Case B: Fewer supporting chunks (lost c1, replaced by unrelated passage)
    lost_chunks = [
        _chunk("c_bad", "Campus holiday notice for Republic Day.", rank=1, score=0.20),
    ]
    lost_insp = inspect_evidence(query, lost_chunks, mode="heuristic")
    lost_res = verify_repair(query, prev_chunks, lost_chunks, prev_insp, lost_insp)

    assert lost_res.improved is False
    assert lost_res.outcome == "degradation"
    assert lost_res.decision == "reject"
    assert lost_res.removed_chunk_ids == ["c1"]


def test_verify_repair_rejects_introduced_contradictions() -> None:
    """Introducing contradictory evidence must classify as degradation and reject."""
    query = "What minimum CGPA is required for campus placement?"
    prev_chunks = [
        _chunk("c1", "Campus placement eligibility requires a minimum cumulative CGPA of 7.0."),
    ]
    contradictory_chunks = [
        _chunk(
            "c1",
            "Campus placement eligibility requires a minimum cumulative CGPA of 7.0.",
            rank=1,
        ),
        _chunk(
            "c2",
            "Campus placement eligibility requires a minimum cumulative CGPA of 8.5.",
            rank=2,
        ),
    ]
    prev_insp = inspect_evidence(query, prev_chunks, mode="heuristic")
    new_insp = inspect_evidence(query, contradictory_chunks, mode="heuristic")

    result = verify_repair(query, prev_chunks, contradictory_chunks, prev_insp, new_insp)

    assert result.improved is False
    assert result.outcome == "degradation"
    assert result.decision == "reject"
    assert result.new_has_contradictions is True
    assert result.dimension_breakdown["contradictions"]["introduced"] is True


def test_verify_repair_normalizes_mismatched_methods_and_records_traceability() -> None:
    """Mismatched methods normalize to heuristic; matched LLM keeps model & prompt."""
    query = "What is the minimum CGPA and what is the hostel curfew?"
    prev_chunks = [
        _chunk("c1", "Placement requires a minimum cumulative CGPA of 7.5.", score=0.82)
    ]
    new_chunks = [
        _chunk("c1", "Placement requires a minimum cumulative CGPA of 7.5.", rank=1, score=0.82),
        _chunk("c2", "Hostel curfew for all residents is 10:30 PM.", rank=2, score=0.84),
    ]

    # Case 1: Mismatched scales (combined before -> heuristic fallback after)
    prev_combined = EvidenceInspectionResult(
        is_sufficient=False,
        relevance_score=0.90,
        coverage_score=0.50,
        completeness_score=0.55,
        missing_aspects=["hostel curfew"],
        supporting_chunk_ids=["c1"],
        explanation="Combined inspection.",
        inspection_method="combined",
        model_name="llama3.2",
        prompt_version=EVIDENCE_INSPECTOR_PROMPT_VERSION,
    )
    new_heuristic = EvidenceInspector(inspection_mode="heuristic").inspect_evidence(
        query, new_chunks
    )
    verifier = EvidenceVerifier()
    norm_res = verifier.verify_repair(
        query, prev_chunks, new_chunks, prev_combined, new_heuristic
    )

    assert norm_res.dimension_breakdown["method_mismatch_normalized"] is True
    assert norm_res.inspection_method_used == "heuristic"
    assert norm_res.model_name is None
    assert norm_res.decision == "accept"

    # Case 2: Matched LLM-assisted inspection preserves model_name and prompt_version
    new_combined = EvidenceInspectionResult(
        is_sufficient=True,
        relevance_score=0.92,
        coverage_score=1.0,
        completeness_score=0.95,
        missing_aspects=[],
        supporting_chunk_ids=["c1", "c2"],
        explanation="Combined inspection.",
        inspection_method="combined",
        model_name="llama3.2",
        prompt_version=EVIDENCE_INSPECTOR_PROMPT_VERSION,
    )
    llm_res = verifier.verify_repair(
        query, prev_chunks, new_chunks, prev_combined, new_combined
    )
    assert llm_res.dimension_breakdown["method_mismatch_normalized"] is False
    assert llm_res.verification_method == "deterministic_with_llm_inspection"
    assert llm_res.model_name == "llama3.2"
    assert llm_res.prompt_version == EVIDENCE_INSPECTOR_PROMPT_VERSION
