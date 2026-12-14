"""Unit tests for Phase 14 BudgetController, hard limits, token telemetry, and cost scoring."""

import pytest
from pydantic import ValidationError

from backend.app.config import Settings
from backend.app.schemas.budget import BudgetState, UsageRecord
from backend.app.services.budget_controller import (
    BudgetController,
    can_execute,
    extract_ollama_token_usage,
    get_remaining_budget,
    record_usage,
)


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "max_repair_attempts": 3,
        "max_llm_calls": 6,
        "max_query_rewrites": 2,
        "max_decomposition_calls": 1,
        "max_candidate_chunks": 40,
        "max_workflow_duration_seconds": 60.0,
        "max_context_tokens": 2000,
        "max_generation_tokens": 500,
        "budget_retrieval_weight": 0.25,
        "budget_reranking_weight": 0.50,
        "budget_llm_weight": 1.00,
        "budget_token_weight": 0.001,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_budget_controller_enforces_all_limits_without_bypass() -> None:
    """Every configured Phase 14 limit blocks execution and cannot be bypassed repeatedly."""
    cfg = _settings()
    ctrl = BudgetController(settings=cfg)

    # 1. MAX_REPAIR_ATTEMPTS
    s_att = BudgetState(max_repair_attempts=2, repair_attempts=2)
    dec_att = ctrl.can_execute("strategy_switch", s_att)
    assert dec_att.allowed is False
    assert dec_att.blocked_by == "max_repair_attempts"
    assert ctrl.can_execute("query_expansion", s_att).allowed is False

    # 2. MAX_LLM_CALLS
    s_llm = BudgetState(max_llm_calls=3, llm_calls=3)
    dec_llm = ctrl.can_execute("inspect_evidence_llm", s_llm)
    assert dec_llm.allowed is False
    assert dec_llm.blocked_by == "max_llm_calls"
    assert ctrl.can_execute("query_rewriting", s_llm).allowed is False

    # 3. MAX_QUERY_REWRITES
    s_rw = BudgetState(max_query_rewrites=1, query_rewriting_calls=1)
    dec_rw = ctrl.can_execute("query_rewriting", s_rw)
    assert dec_rw.allowed is False
    assert dec_rw.blocked_by == "max_query_rewrites"

    # 4. MAX_DECOMPOSITION_CALLS
    s_dec = BudgetState(max_decomposition_calls=1, decomposition_calls=1)
    dec_decomp = ctrl.can_execute("query_decomposition", s_dec)
    assert dec_decomp.allowed is False
    assert dec_decomp.blocked_by == "max_decomposition_calls"

    # 5. MAX_CANDIDATE_CHUNKS (cumulative and projected single-call overshoot)
    s_cand = BudgetState(max_candidate_chunks=10, retrieved_candidate_count=8)
    dec_cand_over = ctrl.can_execute(
        "candidate_pool_expansion", s_cand, candidate_chunks_requested=5
    )
    assert dec_cand_over.allowed is False
    assert dec_cand_over.blocked_by == "max_candidate_chunks"
    assert ctrl.can_execute("strategy_switch", s_cand, candidate_chunks_requested=2).allowed is True

    s_cand_full = BudgetState(max_candidate_chunks=10, retrieved_candidate_count=10)
    assert ctrl.can_execute("strategy_switch", s_cand_full).allowed is False

    # 6. MAX_WORKFLOW_DURATION_SECONDS
    s_dur = BudgetState(max_workflow_duration_seconds=5.0)
    dec_dur = ctrl.can_execute("initial_retrieval", s_dur, elapsed_seconds=5.01)
    assert dec_dur.allowed is False
    assert dec_dur.blocked_by == "max_workflow_duration_seconds"

    # 7. MAX_CONTEXT_TOKENS & MAX_GENERATION_TOKENS
    s_ctx = BudgetState(max_context_tokens=100, input_tokens=100)
    dec_ctx = ctrl.can_execute("generate_answer_llm", s_ctx)
    assert dec_ctx.allowed is False
    assert dec_ctx.blocked_by == "max_context_tokens"

    s_ctx_proj = BudgetState(max_context_tokens=100, input_tokens=70)
    dec_proj = ctrl.can_execute("generate_answer_llm", s_ctx_proj, projected_context_tokens=40)
    assert dec_proj.allowed is False
    assert dec_proj.blocked_by == "max_context_tokens"

    s_gen = BudgetState(max_generation_tokens=50, output_tokens=50)
    dec_gen = ctrl.can_execute("generate_answer_llm", s_gen)
    assert dec_gen.allowed is False
    assert dec_gen.blocked_by == "max_generation_tokens"


def test_missing_ollama_token_counts_never_fabricated() -> None:
    """When Ollama omits token counts, input/output tokens remain None and unavailable."""
    assert extract_ollama_token_usage({"model": "llama3.2", "message": {"content": "hi"}}) == (
        None,
        None,
    )
    assert extract_ollama_token_usage(None) == (None, None)

    ctrl = BudgetController(settings=_settings())
    state = ctrl.create_initial_state()
    ctrl.record_usage(
        "generate_answer",
        UsageRecord(llm_calls=1, retrieval_calls=2, input_tokens=None, output_tokens=None),
        state,
    )
    summary = ctrl.get_remaining_budget(state, elapsed_seconds=0.5)

    assert summary.input_tokens is None
    assert summary.output_tokens is None
    assert summary.total_tokens is None
    assert summary.tokens_available is False
    assert summary.token_status == "unavailable"
    # Estimated cost still computes cleanly from call counts without inventing tokens.
    assert summary.estimated_internal_cost == pytest.approx(2 * 0.25 + 1 * 1.0)


def test_observed_tokens_and_estimated_internal_cost_formula() -> None:
    """Observed Ollama tokens and cost formula match manual calculation."""
    in_t, out_t = extract_ollama_token_usage(
        {"model": "llama3.2", "prompt_eval_count": 120, "eval_count": 30}
    )
    assert (in_t, out_t) == (120, 30)

    cfg = _settings(
        budget_retrieval_weight=0.25,
        budget_reranking_weight=0.50,
        budget_llm_weight=1.00,
        budget_token_weight=0.002,
    )
    ctrl = BudgetController(settings=cfg)
    state = ctrl.create_initial_state()

    record_usage(
        "initial_retrieval",
        UsageRecord(retrieval_calls=1, reranking_calls=1, retrieved_candidate_count=5),
        state,
        settings=cfg,
    )
    record_usage(
        "query_rewriting",
        UsageRecord(
            repair_attempts=1,
            retrieval_calls=1,
            llm_calls=1,
            query_rewriting_calls=1,
            retrieved_candidate_count=5,
            input_tokens=120,
            output_tokens=30,
        ),
        state,
        settings=cfg,
    )
    record_usage(
        "generate_answer",
        UsageRecord(llm_calls=1, input_tokens=200, output_tokens=50),
        state,
        settings=cfg,
    )

    summary = get_remaining_budget(state, settings=cfg, elapsed_seconds=1.25)
    # Manual calculation:
    # retrieval=2*0.25=0.50, reranking=1*0.50=0.50, llm=2*1.00=2.00,
    # tokens=(320+80)*0.002=0.80 -> total = 3.80
    assert summary.retrieval_calls == 2
    assert summary.reranking_calls == 1
    assert summary.llm_calls == 2
    assert summary.input_tokens == 320
    assert summary.output_tokens == 80
    assert summary.total_tokens == 400
    assert summary.tokens_available is True
    assert summary.token_status == "observed"
    assert summary.total_duration == pytest.approx(1.25)
    assert summary.estimated_internal_cost == pytest.approx(3.80)
    assert "not real monetary spend" in summary.cost_note.lower()
    assert summary.initial_budget["max_candidate_chunks"] == 40
    assert summary.consumed_budget["retrieved_candidate_count"] == 10
    assert summary.remaining_budget["candidate_chunks"] == 30


def test_budget_controller_module_helpers_and_ablation_disabled_mode() -> None:
    """Module-level helpers and disabled ablation mode record usage without blocking."""
    cfg = _settings(max_repair_attempts=1)
    state = BudgetState(max_repair_attempts=1, repair_attempts=1)
    assert can_execute("strategy_switch", state, settings=cfg).allowed is False

    ablation_ctrl = BudgetController(settings=cfg, enabled=False)
    dec = ablation_ctrl.can_execute("strategy_switch", state)
    assert dec.allowed is True
    assert "ablation" in dec.reason.lower()


def test_settings_validate_phase14_budget_bounds() -> None:
    """Invalid negative or zero Phase 14 budget settings are rejected at startup."""
    with pytest.raises(ValidationError):
        Settings(max_query_rewrites=-1)
    with pytest.raises(ValidationError):
        Settings(max_decomposition_calls=-1)
    with pytest.raises(ValidationError):
        Settings(max_candidate_chunks=0)
    with pytest.raises(ValidationError):
        Settings(max_workflow_duration_seconds=0.0)
    with pytest.raises(ValidationError):
        Settings(max_context_tokens=0)
    with pytest.raises(ValidationError):
        Settings(max_generation_tokens=0)
    with pytest.raises(ValidationError):
        Settings(budget_llm_weight=-0.1)
