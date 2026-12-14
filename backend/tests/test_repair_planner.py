"""Unit tests for Phase 11 Targeted Repair Planner."""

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
from backend.app.schemas.repair import RepairPlan
from backend.app.services.repair_planner import (
    NoRepairActionAvailableError,
    RepairPlanner,
    plan_repair,
)


def _inspection(
    *,
    is_sufficient: bool = False,
    missing_aspects: list[str] | None = None,
) -> EvidenceInspectionResult:
    return EvidenceInspectionResult(
        is_sufficient=is_sufficient,
        relevance_score=0.45,
        coverage_score=0.4,
        completeness_score=0.4,
        missing_aspects=missing_aspects or ["remuneration schedule"],
        supporting_chunk_ids=["c1"],
        explanation="Test inspection.",
        inspection_method="heuristic",
    )


def _diagnosis(
    primary: FailureCategory,
    *,
    recommended: list[RepairActionType] | None = None,
    signals: dict[str, object] | None = None,
) -> FailureDiagnosis:
    return FailureDiagnosis(
        primary_failure=primary,
        secondary_failures=[],
        explanation=f"Diagnosed {primary.value}.",
        recommended_actions=recommended or [],
        diagnostic_signals=signals
        or {
            "retrieved_count": 3,
            "strategies_seen": ["hybrid"],
            "reranked": False,
            "vector_candidate_count": 2,
            "bm25_candidate_count": 1,
        },
        diagnosis_method="rule_based",
    )


@pytest.mark.parametrize(
    ("category", "expected_action"),
    [
        (FailureCategory.KEYWORD_MISMATCH, RepairActionType.QUERY_REWRITING),
        (FailureCategory.KEYWORD_RETRIEVAL_FAILURE, RepairActionType.QUERY_EXPANSION),
        (FailureCategory.SEMANTIC_RETRIEVAL_FAILURE, RepairActionType.STRATEGY_SWITCH),
        (FailureCategory.RANKING_FAILURE, RepairActionType.RERANKING),
        (FailureCategory.MULTI_PART_QUESTION, RepairActionType.QUERY_DECOMPOSITION),
        (FailureCategory.INSUFFICIENT_CONTEXT, RepairActionType.ADJACENT_CHUNK_RETRIEVAL),
        (FailureCategory.POTENTIALLY_UNAVAILABLE, RepairActionType.BROADER_RETRIEVAL),
    ],
)
def test_planner_policy_maps_all_failure_categories(
    category: FailureCategory,
    expected_action: RepairActionType,
) -> None:
    """Rule-based policy maps every Phase 10 failure category to its targeted repair."""
    diag = _diagnosis(category)
    plan = plan_repair(
        query="What is the placement stipend and attendance rule?",
        diagnosis=diag,
        inspection_result=_inspection(),
        workflow_state={"strategy": "hybrid", "top_k": 5, "repair_attempts": []},
    )
    assert isinstance(plan, RepairPlan)
    assert plan.selected_action == expected_action
    assert plan.planner_method == "rule_based"
    assert plan.estimated_cost >= 0.0
    assert plan.reason


def test_planner_never_repeats_attempted_actions_and_stops_when_exhausted() -> None:
    """Planner skips previously attempted/failed actions and raises when none remain."""
    diag = _diagnosis(
        FailureCategory.KEYWORD_MISMATCH,
        recommended=[RepairActionType.QUERY_REWRITING, RepairActionType.QUERY_EXPANSION],
    )
    insp = _inspection()

    first_plan = plan_repair("What is remuneration?", diag, insp, {"repair_attempts": []})
    assert first_plan.selected_action == RepairActionType.QUERY_REWRITING

    second_plan = plan_repair(
        "What is remuneration?",
        diag,
        insp,
        {
            "repair_attempts": [
                {"repair_plan": {"selected_action": "query_rewriting"}, "accepted": False}
            ]
        },
    )
    assert second_plan.selected_action == RepairActionType.QUERY_EXPANSION

    all_actions = [a.value for a in RepairActionType]
    with pytest.raises(NoRepairActionAvailableError):
        plan_repair(
            "What is remuneration?",
            diag,
            insp,
            {"attempted_actions": all_actions},
        )


def test_planner_adapts_already_reranked_and_respects_budget_hints() -> None:
    """Planner avoids redundant reranking when already reranked and respects zero LLM budget."""
    ranking_diag = _diagnosis(
        FailureCategory.RANKING_FAILURE,
        signals={
            "retrieved_count": 5,
            "strategies_seen": ["hybrid"],
            "reranked": True,
        },
    )
    plan = plan_repair(
        "What is minimum CGPA?",
        ranking_diag,
        _inspection(),
        {"reranked": True, "top_k": 5},
    )
    assert plan.selected_action == RepairActionType.CANDIDATE_POOL_EXPANSION

    mismatch_diag = _diagnosis(FailureCategory.KEYWORD_MISMATCH)
    budget_plan = plan_repair(
        "What is remuneration?",
        mismatch_diag,
        _inspection(),
        {"budget_state": {"remaining_llm_calls": 0}},
    )
    assert budget_plan.selected_action == RepairActionType.QUERY_EXPANSION


def test_planner_rejects_unsupported_actions_and_invalid_mode() -> None:
    """RepairPlan rejects unsupported action names and planner rejects invalid mode."""
    with pytest.raises(ValidationError):
        RepairPlan(
            selected_action="drop_database",  # type: ignore[arg-type]
            action_parameters={},
            reason="Invalid",
            expected_improvement="None",
            estimated_cost=1.0,
        )

    with pytest.raises(ValueError):
        RepairPlanner(planner_mode="invalid_mode")  # type: ignore[arg-type]


def test_planner_llm_assisted_and_fallback_on_invalid_or_attempted_action() -> None:
    """LLM-assisted planner validates enum + history and falls back cleanly on errors."""
    diag = _diagnosis(FailureCategory.KEYWORD_MISMATCH)
    insp = _inspection()

    def _valid_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "selected_action": "strategy_switch",
                            "reason": "Switch from hybrid to RRF.",
                            "expected_improvement": "Better rank fusion.",
                        }
                    )
                }
            },
        )

    planner = RepairPlanner(
        planner_mode="llm_assisted",
        http_client=httpx.Client(transport=httpx.MockTransport(_valid_handler)),
    )
    llm_plan = planner.plan_repair("What is remuneration?", diag, insp, {"strategy": "hybrid"})
    assert llm_plan.selected_action == RepairActionType.STRATEGY_SWITCH
    assert llm_plan.planner_method == "llm_assisted"
    assert llm_plan.fallback_used is False

    # If LLM suggests an already-attempted action, planner must reject it and fall back.
    fb_plan = planner.plan_repair(
        "What is remuneration?",
        diag,
        insp,
        {"strategy": "hybrid", "attempted_actions": ["strategy_switch"]},
    )
    assert fb_plan.selected_action == RepairActionType.QUERY_REWRITING
    assert fb_plan.planner_method == "rule_based"
    assert fb_plan.fallback_used is True


def test_planner_prefers_lower_cost_repairs_and_respects_budget_limits() -> None:
    """Planner prefers cheaper targeted actions over decomposition and enforces limits."""
    # When primary_failure is not multi_part_question and recommended_actions contains
    # expensive query_decomposition alongside a lower-cost targeted action, prefer lower cost.
    diag = _diagnosis(
        FailureCategory.POTENTIALLY_UNAVAILABLE,
        recommended=[RepairActionType.QUERY_DECOMPOSITION, RepairActionType.STRATEGY_SWITCH],
    )
    plan = plan_repair(
        "What is the hostel policy?",
        diag,
        _inspection(),
        {
            "strategy": "hybrid",
            "top_k": 5,
            "attempted_actions": ["broader_retrieval"],
        },
    )
    assert plan.selected_action == RepairActionType.STRATEGY_SWITCH

    # When decomposition budget is exhausted (remaining_decomposition_calls == 0),
    # multi_part_question falls back to lower-cost candidate_pool_expansion.
    multi_diag = _diagnosis(FailureCategory.MULTI_PART_QUESTION)
    budget_plan = plan_repair(
        "What is the CGPA and curfew?",
        multi_diag,
        _inspection(),
        {
            "strategy": "hybrid",
            "top_k": 3,
            "budget_state": {
                "max_decomposition_calls": 1,
                "decomposition_calls": 1,
            },
        },
    )
    assert budget_plan.selected_action == RepairActionType.CANDIDATE_POOL_EXPANSION

    # When candidate chunk budget is exhausted, planner raises blocked_by_budget=True.
    with pytest.raises(NoRepairActionAvailableError) as exc_info:
        plan_repair(
            "What is the CGPA and curfew?",
            multi_diag,
            _inspection(),
            {
                "strategy": "hybrid",
                "top_k": 3,
                "budget_state": {
                    "max_candidate_chunks": 5,
                    "retrieved_candidate_count": 5,
                },
            },
        )
    assert exc_info.value.blocked_by_budget is True
