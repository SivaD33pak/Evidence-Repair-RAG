"""Phase 15 evaluation runner for Fixed, Always-On Iterative, Evidence-Repair, and Ablations.

Executes controlled experiments under identical corpus, embedding, chunking, LLM,
top_k, and citation settings, persisting full configs, metrics, and question traces
to SQLite and ``data/experiments/``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import httpx
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.app.config import Settings, validate_hybrid_weights, validate_rrf_constant
from backend.app.models.agentic_experiment import (
    AgenticExperiment,
    AgenticExperimentQuestionResult,
)
from backend.app.models.chunk import Chunk
from backend.app.schemas.agentic import AgenticAnswerRequest, AgenticAnswerResponse
from backend.app.schemas.agentic_experiment import (
    AgenticComparisonResponse,
    AgenticExperimentDetailResponse,
    AgenticExperimentRunRequest,
    AgenticExperimentSummary,
    AgenticQuestionEvalResult,
    DatasetSplitName,
    HumanGradeSubmissionRequest,
    PairedComparisonResult,
    SystemType,
)
from backend.app.schemas.budget import BudgetState, UsageRecord
from backend.app.schemas.dataset import (
    Answerability,
    BenchmarkCategory,
    FailureCategory,
    QuestionType,
)
from backend.app.schemas.diagnosis import RepairActionType
from backend.app.schemas.repair import RepairPlan
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.agentic_metrics import (
    classify_benchmark_category,
    compute_answer_completeness,
    compute_answer_correctness,
    compute_appropriate_abstention,
    compute_citation_correctness,
    compute_experiment_aggregates,
    compute_faithfulness,
    compute_paired_comparison,
    compute_retrieval_snapshot,
)
from backend.app.services.agentic_orchestrator import AblationMode, AgenticOrchestrator
from backend.app.services.budget_controller import BudgetController, extract_ollama_token_usage
from backend.app.services.dataset_service import get_dataset
from backend.app.services.evaluation_service import EvaluationError, ExperimentNotFoundError
from backend.app.services.evidence_inspector import EvidenceInspector, extract_json_object
from backend.app.services.evidence_verifier import EvidenceVerifier
from backend.app.services.failure_diagnoser import FailureDiagnoser
from backend.app.services.generation_service import GenerationService
from backend.app.services.repair_executor import RepairExecutor
from backend.app.services.repair_planner import RepairPlanner
from backend.app.services.retrieval_service import InvalidStrategyError, RetrievalService

_SYSTEM_TO_ABLATION: dict[SystemType, tuple[AblationMode, str | None]] = {
    "evidence_repair": ("none", None),
    "ablation_no_inspector": ("no_inspector", "Evidence Inspector"),
    "ablation_no_diagnoser": ("no_diagnoser", "Failure Diagnoser"),
    "ablation_no_planner": ("no_planner", "Targeted Repair Planner"),
    "ablation_no_verifier": ("no_verifier", "Evidence Verifier"),
    "ablation_no_budget": ("no_budget", "Budget Controller"),
}


def _apply_tuning_overrides(
    base_settings: Settings,
    payload: AgenticExperimentRunRequest,
) -> Settings:
    """Create a non-mutating Settings copy with any requested validation-tuning overrides."""
    updates: dict[str, Any] = {}
    if payload.inspection_mode is not None:
        updates["evidence_inspection_mode"] = payload.inspection_mode
    if payload.diagnosis_mode is not None:
        updates["diagnosis_mode"] = payload.diagnosis_mode
    if payload.planner_mode is not None:
        updates["repair_planner_mode"] = payload.planner_mode
    if payload.evidence_min_relevance is not None:
        updates["evidence_min_relevance"] = payload.evidence_min_relevance
    if payload.evidence_min_coverage is not None:
        updates["evidence_min_coverage"] = payload.evidence_min_coverage
    if payload.evidence_min_completeness is not None:
        updates["evidence_min_completeness"] = payload.evidence_min_completeness
    if payload.max_repair_attempts is not None:
        updates["max_repair_attempts"] = payload.max_repair_attempts
    if payload.max_llm_calls is not None:
        updates["max_llm_calls"] = payload.max_llm_calls
    if payload.verification_min_improvement_delta is not None:
        updates["verification_min_improvement_delta"] = payload.verification_min_improvement_delta
    if not updates:
        return base_settings
    return base_settings.model_copy(update=updates)


def _merge_unique_chunks(
    existing: list[RetrievalResult],
    new_chunks: list[RetrievalResult],
    limit: int,
) -> list[RetrievalResult]:
    """Merge retrieval results preserving existing order and renumbering ranks."""
    merged: list[RetrievalResult] = []
    seen: set[str] = set()
    for item in list(existing) + list(new_chunks):
        if item.chunk_id in seen:
            continue
        seen.add(item.chunk_id)
        rank_num = len(merged) + 1
        merged.append(item.model_copy(update={"rank": rank_num, "final_rank": rank_num}))
        if len(merged) >= limit:
            break
    return merged


def _run_supplementary_llm_judge(
    *,
    settings: Settings,
    query: str,
    expected_answer: str | None,
    generated_answer: str,
    evidence_chunks: list[RetrievalResult],
) -> dict[str, Any] | None:
    """Optional supplementary Ollama judge (never treated as ground truth)."""
    if not generated_answer.strip():
        return None
    endpoint = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    evidence_preview = "\n".join(f"[{c.chunk_id}] {c.text[:350]}" for c in evidence_chunks[:5])
    prompt = {
        "question": query,
        "expected_answer": expected_answer,
        "generated_answer": generated_answer,
        "evidence_preview": evidence_preview,
        "instruction": (
            "Return JSON with numeric scores in [0.0, 1.0]: "
            "correctness, faithfulness, completeness, and brief rationale."
        ),
    }
    try:
        with httpx.Client(timeout=min(settings.ollama_timeout_seconds, 30.0)) as client:
            resp = client.post(
                endpoint,
                json={
                    "model": settings.ollama_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are a supplementary RAG evaluator. Respond ONLY with JSON "
                                "keys: correctness, faithfulness, completeness, rationale."
                            ),
                        },
                        {"role": "user", "content": json.dumps(prompt)},
                    ],
                    "format": "json",
                    "stream": False,
                },
            )
            resp.raise_for_status()
            raw = resp.json()
            content = (raw.get("message") or {}).get("content") or raw.get("response") or ""
            parsed = json.loads(extract_json_object(content))
            return {
                "supplementary_only": True,
                "model": raw.get("model") or settings.ollama_model,
                "correctness": float(parsed.get("correctness", 0.0)),
                "faithfulness": float(parsed.get("faithfulness", 0.0)),
                "completeness": float(parsed.get("completeness", 0.0)),
                "rationale": str(parsed.get("rationale", "")),
            }
    except Exception as exc:
        return {"supplementary_only": True, "error": str(exc)}


def _run_fixed_rag_question(
    *,
    query: str,
    retrieval_service: RetrievalService,
    generation_service: GenerationService,
    budget_controller: BudgetController,
    strategy: str,
    top_k: int,
    rerank: bool,
    initial_top_k: int | None,
    dense_weight: float | None,
    bm25_weight: float | None,
    rrf_constant: int | None,
    use_extractive_fallback: bool,
) -> tuple[
    list[RetrievalResult],
    list[RetrievalResult],
    str,
    str | None,
    list[Any],
    dict[str, Any],
    float,
]:
    """Execute System A (Fixed RAG): single retrieval pass + grounded generation."""
    t0 = time.perf_counter()
    budget_state: BudgetState = budget_controller.create_initial_state()

    initial_chunks = retrieval_service.search(
        query=query,
        strategy=strategy,
        top_k=top_k,
        rerank=rerank,
        initial_top_k=initial_top_k,
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
        rrf_constant=rrf_constant,
    )
    budget_controller.record_usage(
        "initial_retrieval",
        UsageRecord(
            retrieval_calls=1,
            reranking_calls=1 if rerank else 0,
            retrieved_candidate_count=len(initial_chunks),
        ),
        budget_state,
    )

    gen_resp = generation_service.generate_from_evidence(
        query=query,
        retrieval_results=initial_chunks,
        use_extractive_fallback=use_extractive_fallback,
        allow_llm=True,
        max_generation_tokens=budget_state.max_generation_tokens,
    )
    if initial_chunks:
        budget_controller.record_usage(
            "generate_answer",
            UsageRecord(
                llm_calls=1,
                input_tokens=gen_resp.input_tokens,
                output_tokens=gen_resp.output_tokens,
            ),
            budget_state,
        )

    elapsed_s = max(0.0, time.perf_counter() - t0)
    budget_summary = budget_controller.get_remaining_budget(
        budget_state, elapsed_seconds=elapsed_s
    ).model_dump(mode="json")
    return (
        initial_chunks,
        initial_chunks,
        gen_resp.answer,
        gen_resp.generation_model,
        list(gen_resp.sources),
        budget_summary,
        round(elapsed_s * 1000.0, 2),
    )


def _run_always_on_iterative_question(
    *,
    query: str,
    retrieval_service: RetrievalService,
    generation_service: GenerationService,
    repair_executor: RepairExecutor,
    budget_controller: BudgetController,
    settings: Settings,
    strategy: str,
    top_k: int,
    rerank: bool,
    initial_top_k: int | None,
    dense_weight: float | None,
    bm25_weight: float | None,
    rrf_constant: int | None,
    always_on_actions: list[str],
    use_extractive_fallback: bool,
) -> tuple[
    list[RetrievalResult],
    list[RetrievalResult],
    str,
    str | None,
    list[Any],
    dict[str, Any],
    int,
    float,
]:
    """Execute System B (Always-On Iterative RAG): fixed repair sequence on every query."""
    t0 = time.perf_counter()
    budget_state: BudgetState = budget_controller.create_initial_state()

    initial_chunks = retrieval_service.search(
        query=query,
        strategy=strategy,
        top_k=top_k,
        rerank=rerank,
        initial_top_k=initial_top_k,
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
        rrf_constant=rrf_constant,
    )
    budget_controller.record_usage(
        "initial_retrieval",
        UsageRecord(
            retrieval_calls=1,
            reranking_calls=1 if rerank else 0,
            retrieved_candidate_count=len(initial_chunks),
        ),
        budget_state,
    )

    current_chunks = list(initial_chunks)
    attempts_run = 0
    for raw_action in always_on_actions[: settings.max_repair_attempts]:
        try:
            action = RepairActionType(raw_action.strip().lower())
        except ValueError:
            continue

        params: dict[str, Any] = {}
        if action == RepairActionType.CANDIDATE_POOL_EXPANSION:
            params = {
                "original_top_k": top_k,
                "expanded_top_k": min(top_k * 2, settings.repair_max_expanded_top_k),
                "strategy": strategy,
            }
        elif action == RepairActionType.STRATEGY_SWITCH:
            target = "rrf" if strategy != "rrf" else "hybrid"
            params = {
                "previous_strategy": strategy,
                "target_strategy": target,
                "top_k": top_k,
            }
        elif action == RepairActionType.BROADER_RETRIEVAL:
            params = {
                "expanded_top_k": min(
                    max(top_k * 2, settings.repair_broader_top_k),
                    settings.repair_max_expanded_top_k,
                ),
                "target_strategy": "rrf" if strategy in ("vector", "bm25") else strategy,
            }

        plan = RepairPlan(
            selected_action=action,
            action_parameters=params,
            reason="Always-On Iterative RAG fixed policy.",
            expected_improvement="Unconditional iterative expansion.",
            estimated_cost=budget_controller.estimate_action_cost(
                action.value, action_parameters=params, use_rerank=rerank
            ),
            planner_method="rule_based",
        )
        exec_res = repair_executor.execute_repair(
            query=query,
            repair_plan=plan,
            workflow_state={
                "previous_chunks": current_chunks,
                "strategy": strategy,
                "top_k": top_k,
                "initial_top_k": initial_top_k,
                "dense_weight": dense_weight,
                "bm25_weight": bm25_weight,
                "rrf_constant": rrf_constant,
                "reranked": rerank,
            },
        )
        attempts_run += 1
        usage = exec_res.usage_counts or {}
        budget_controller.record_usage(
            action.value,
            UsageRecord(
                repair_attempts=1,
                retrieval_calls=int(usage.get("retrieval_calls", 0)),
                reranking_calls=int(usage.get("reranking_calls", 0)),
                llm_calls=int(usage.get("llm_calls", 0)),
                retrieved_candidate_count=int(
                    usage.get("raw_candidate_count", len(exec_res.retrieved_chunks))
                ),
                input_tokens=exec_res.input_tokens,
                output_tokens=exec_res.output_tokens,
            ),
            budget_state,
        )
        if exec_res.success and exec_res.retrieved_chunks:
            current_chunks = _merge_unique_chunks(
                current_chunks,
                exec_res.retrieved_chunks,
                limit=max(top_k, len(exec_res.retrieved_chunks)),
            )

    gen_resp = generation_service.generate_from_evidence(
        query=query,
        retrieval_results=current_chunks,
        use_extractive_fallback=use_extractive_fallback,
        allow_llm=True,
        max_generation_tokens=budget_state.max_generation_tokens,
    )
    if current_chunks:
        budget_controller.record_usage(
            "generate_answer",
            UsageRecord(
                llm_calls=1,
                input_tokens=gen_resp.input_tokens,
                output_tokens=gen_resp.output_tokens,
            ),
            budget_state,
        )

    elapsed_s = max(0.0, time.perf_counter() - t0)
    budget_summary = budget_controller.get_remaining_budget(
        budget_state, elapsed_seconds=elapsed_s
    ).model_dump(mode="json")
    return (
        initial_chunks,
        current_chunks,
        gen_resp.answer,
        gen_resp.generation_model,
        list(gen_resp.sources),
        budget_summary,
        attempts_run,
        round(elapsed_s * 1000.0, 2),
    )


def _write_agentic_experiment_trace(
    experiments_dir: str | Path,
    detail: AgenticExperimentDetailResponse,
) -> str:
    """Persist full Phase 15 experiment payload to ``data/experiments/``."""
    target_dir = Path(experiments_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    trace_path = target_dir / f"{detail.experiment_id}.json"
    trace_path.write_text(
        json.dumps(detail.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return str(trace_path)


def to_agentic_experiment_summary(row: AgenticExperiment) -> AgenticExperimentSummary:
    """Convert an AgenticExperiment ORM row to AgenticExperimentSummary."""
    return AgenticExperimentSummary(
        experiment_id=row.id,
        system_type=cast(SystemType, row.system_type),
        ablation_component=row.ablation_component,
        dataset_id=row.dataset_id,
        dataset_name=row.dataset_name,
        split_name=cast(DatasetSplitName, row.split_name),
        model_configuration=dict(row.model_configuration),
        retrieval_configuration=dict(row.retrieval_configuration),
        inspection_configuration=dict(row.inspection_configuration),
        repair_configuration=dict(row.repair_configuration),
        budget_configuration=dict(row.budget_configuration),
        aggregate_metrics=dict(row.aggregate_metrics),
        reliability_metrics=dict(row.reliability_metrics),
        efficiency_metrics=dict(row.efficiency_metrics),
        statistical_summary=dict(row.statistical_summary),
        created_at=row.created_at,
    )


def to_agentic_experiment_detail(row: AgenticExperiment) -> AgenticExperimentDetailResponse:
    """Convert an AgenticExperiment ORM row with question rows to detail response."""
    summary = to_agentic_experiment_summary(row)
    q_results = [
        AgenticQuestionEvalResult(
            question_id=q.question_id,
            question_text=q.question_text,
            benchmark_category=cast(BenchmarkCategory | None, q.benchmark_category),
            answerability=cast(Answerability, q.answerability),
            failure_category=cast(FailureCategory, q.failure_category),
            question_type=cast(QuestionType | None, q.question_type),
            workflow_id=q.workflow_id,
            relevant_chunk_ids=list(q.relevant_chunk_ids),
            initial_retrieved_chunks=list(q.initial_retrieved_chunks),
            final_retrieved_chunks=list(q.final_retrieved_chunks),
            initial_retrieval_metrics=dict(q.initial_retrieval_metrics),
            final_retrieval_metrics=dict(q.final_retrieval_metrics),
            retrieval_delta=dict(q.retrieval_delta),
            repair_triggered=q.repair_triggered,
            repair_succeeded=q.repair_succeeded,
            repair_attempts_count=q.repair_attempts_count,
            stop_reason=q.stop_reason,
            expected_answer=q.expected_answer,
            generated_answer=q.generated_answer,
            generation_model=q.generation_model,
            citations=list(q.citations),
            abstained=q.abstained,
            abstention_reason=q.abstention_reason,
            abstention_result=q.abstention_result,
            answer_correctness=q.answer_correctness,
            faithfulness=q.faithfulness,
            citation_correctness=q.citation_correctness,
            answer_completeness=q.answer_completeness,
            appropriate_abstention=q.appropriate_abstention,
            human_grades=q.human_grades,
            llm_judge_scores=q.llm_judge_scores,
            budget_consumption=dict(q.budget_consumption),
            latency_ms=q.latency_ms,
        )
        for q in row.question_results
    ]
    return AgenticExperimentDetailResponse(
        **summary.model_dump(),
        trace_file_path=row.trace_file_path,
        question_results=q_results,
    )


def run_agentic_experiment(
    *,
    db: Session,
    retrieval_service: RetrievalService,
    generation_service: GenerationService,
    base_settings: Settings,
    payload: AgenticExperimentRunRequest,
) -> AgenticExperiment:
    """Execute one controlled Phase 15 experiment across a dataset and persist all traces."""
    dataset = get_dataset(db, payload.dataset_id)
    if not dataset.questions:
        raise EvaluationError(f"Dataset '{dataset.id}' has no questions to evaluate.")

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

    effective_settings = _apply_tuning_overrides(base_settings, payload)
    resolved_top_k = (
        payload.top_k
        if payload.top_k is not None
        else (
            effective_settings.final_top_k
            if payload.reranking_enabled
            else effective_settings.default_top_k
        )
    )
    if strategy == "hybrid":
        dw = (
            payload.dense_weight
            if payload.dense_weight is not None
            else effective_settings.dense_weight
        )
        bw = (
            payload.bm25_weight
            if payload.bm25_weight is not None
            else effective_settings.bm25_weight
        )
        validate_hybrid_weights(dw, bw)
    else:
        dw = None
        bw = None

    if strategy == "rrf":
        rrf_k = (
            payload.rrf_constant
            if payload.rrf_constant is not None
            else effective_settings.rrf_constant
        )
        validate_rrf_constant(rrf_k)
    else:
        rrf_k = None

    ablation_mode: AblationMode = "none"
    ablation_component: str | None = None
    if payload.system_type in _SYSTEM_TO_ABLATION:
        ablation_mode, ablation_component = _SYSTEM_TO_ABLATION[payload.system_type]

    budget_enabled = ablation_mode != "no_budget"
    budget_controller = BudgetController(
        settings=effective_settings,
        enabled=budget_enabled,
    )
    repair_executor = RepairExecutor(
        retrieval_service=retrieval_service,
        db=db,
        settings=effective_settings,
    )

    orchestrator: AgenticOrchestrator | None = None
    if payload.system_type in _SYSTEM_TO_ABLATION:
        inspector = EvidenceInspector(
            ollama_base_url=effective_settings.ollama_base_url,
            ollama_model=effective_settings.ollama_model,
            timeout_seconds=effective_settings.ollama_timeout_seconds,
            min_relevance=effective_settings.evidence_min_relevance,
            min_coverage=effective_settings.evidence_min_coverage,
            min_completeness=effective_settings.evidence_min_completeness,
            inspection_mode=effective_settings.evidence_inspection_mode,  # type: ignore[arg-type]
        )
        diagnoser = FailureDiagnoser(
            ollama_base_url=effective_settings.ollama_base_url,
            ollama_model=effective_settings.ollama_model,
            timeout_seconds=effective_settings.ollama_timeout_seconds,
            diagnosis_mode=effective_settings.diagnosis_mode,  # type: ignore[arg-type]
            diagnosis_policy=effective_settings.diagnosis_policy,  # type: ignore[arg-type]
            low_rank_threshold=effective_settings.diagnosis_low_rank_threshold,
            min_lexical_overlap=effective_settings.diagnosis_min_lexical_overlap,
            short_chunk_chars=effective_settings.diagnosis_short_chunk_chars,
            min_relevance=effective_settings.evidence_min_relevance,
        )
        planner = RepairPlanner(
            ollama_base_url=effective_settings.ollama_base_url,
            ollama_model=effective_settings.ollama_model,
            timeout_seconds=effective_settings.ollama_timeout_seconds,
            planner_mode=effective_settings.repair_planner_mode,  # type: ignore[arg-type]
            budget_controller=budget_controller,
        )
        verifier = EvidenceVerifier(
            settings=effective_settings,
            evidence_inspector=inspector,
        )
        orchestrator = AgenticOrchestrator(
            retrieval_service=retrieval_service,
            generation_service=generation_service,
            evidence_inspector=inspector,
            failure_diagnoser=diagnoser,
            repair_planner=planner,
            repair_executor=repair_executor,
            evidence_verifier=verifier,
            budget_controller=budget_controller,
            db=db,
            settings=effective_settings,
            ablation_mode=ablation_mode,
        )

    question_evals: list[AgenticQuestionEvalResult] = []
    for question in dataset.questions:
        rel_ids = list(question.relevant_chunk_ids or [])
        q_answerability = cast(Answerability, question.answerability or "answerable")
        q_failure = cast(FailureCategory, question.failure_category or "none")
        q_type = cast(QuestionType | None, question.question_type)
        bench_cat = classify_benchmark_category(
            benchmark_category=getattr(question, "benchmark_category", None),
            question_type=q_type,
            failure_category=q_failure,
            answerability=q_answerability,
            relevant_chunk_count=len(rel_ids),
        )

        workflow_id: str | None = None
        abstained = False
        abstention_reason: str | None = None
        stop_reason: str | None = None
        repair_triggered = False
        repair_attempts_count = 0

        if payload.system_type == "fixed_rag":
            (
                init_chunks,
                final_chunks,
                gen_answer,
                gen_model,
                citations,
                budget_summary,
                latency_ms,
            ) = _run_fixed_rag_question(
                query=question.question_text,
                retrieval_service=retrieval_service,
                generation_service=generation_service,
                budget_controller=budget_controller,
                strategy=strategy,
                top_k=resolved_top_k,
                rerank=payload.reranking_enabled,
                initial_top_k=payload.initial_top_k,
                dense_weight=dw,
                bm25_weight=bw,
                rrf_constant=rrf_k,
                use_extractive_fallback=payload.use_extractive_fallback,
            )
            stop_reason = "single_pass_fixed"
        elif payload.system_type == "always_on_iterative":
            (
                init_chunks,
                final_chunks,
                gen_answer,
                gen_model,
                citations,
                budget_summary,
                attempts_run,
                latency_ms,
            ) = _run_always_on_iterative_question(
                query=question.question_text,
                retrieval_service=retrieval_service,
                generation_service=generation_service,
                repair_executor=repair_executor,
                budget_controller=budget_controller,
                settings=effective_settings,
                strategy=strategy,
                top_k=resolved_top_k,
                rerank=payload.reranking_enabled,
                initial_top_k=payload.initial_top_k,
                dense_weight=dw,
                bm25_weight=bw,
                rrf_constant=rrf_k,
                always_on_actions=payload.always_on_actions,
                use_extractive_fallback=payload.use_extractive_fallback,
            )
            repair_triggered = attempts_run > 0
            repair_attempts_count = attempts_run
            stop_reason = "always_on_policy_complete"
        else:
            assert orchestrator is not None
            wf_resp: AgenticAnswerResponse = orchestrator.run_workflow(
                AgenticAnswerRequest(
                    query=question.question_text,
                    retrieval_strategy=strategy,
                    top_k=resolved_top_k,
                    enable_reranking=payload.reranking_enabled,
                    enable_repair=True,
                    initial_top_k=payload.initial_top_k,
                    dense_weight=dw,
                    bm25_weight=bw,
                    rrf_constant=rrf_k,
                    inspection_mode=payload.inspection_mode,
                    diagnosis_mode=payload.diagnosis_mode,
                    planner_mode=payload.planner_mode,
                    document_collection=question.document_collection_id,
                    use_extractive_fallback=payload.use_extractive_fallback,
                )
            )
            workflow_id = wf_resp.workflow_id
            init_chunks = list(wf_resp.initial_evidence)
            final_chunks = list(wf_resp.accepted_evidence)
            gen_answer = wf_resp.final_answer
            gen_model = wf_resp.generation_model
            citations = list(wf_resp.citations)
            budget_summary = dict(wf_resp.budget_summary)
            latency_ms = float(wf_resp.total_duration_ms)
            repair_attempts_count = len(wf_resp.repair_attempts)
            repair_triggered = repair_attempts_count > 0
            stop_reason = wf_resp.stop_reason
            abstained = (
                wf_resp.workflow_status == "abstained" or wf_resp.abstention_reason is not None
            )
            abstention_reason = wf_resp.abstention_reason

        init_metrics = compute_retrieval_snapshot(init_chunks, rel_ids, resolved_top_k)
        final_metrics = compute_retrieval_snapshot(final_chunks, rel_ids, resolved_top_k)

        retrieval_delta: dict[str, float | None] = {}
        repair_succeeded: bool | None = None
        if rel_ids:
            for key in (
                "precision_at_k",
                "recall_at_k",
                "reciprocal_rank",
                "hit_at_k",
                "evidence_coverage",
            ):
                iv = init_metrics.get(key)
                fv = final_metrics.get(key)
                retrieval_delta[key] = (
                    round(float(fv) - float(iv), 4) if iv is not None and fv is not None else None
                )
            if repair_triggered:
                repair_succeeded = bool(
                    (retrieval_delta.get("recall_at_k") or 0.0) > 0.0
                    or (retrieval_delta.get("reciprocal_rank") or 0.0) > 0.0
                    or (retrieval_delta.get("evidence_coverage") or 0.0) > 0.0
                )

        ans_corr = compute_answer_correctness(
            gen_answer, question.expected_answer, abstained=abstained
        )
        ans_comp = compute_answer_completeness(
            gen_answer, question.expected_answer, abstained=abstained
        )
        faith = compute_faithfulness(gen_answer, final_chunks, abstained=abstained)
        cit_corr = compute_citation_correctness(
            citations, final_chunks, gen_answer, abstained=abstained
        )
        app_abst, abst_outcome = compute_appropriate_abstention(
            answerability=q_answerability, abstained=abstained
        )

        judge_scores: dict[str, Any] | None = None
        if payload.enable_llm_judge and not abstained:
            judge_scores = _run_supplementary_llm_judge(
                settings=effective_settings,
                query=question.question_text,
                expected_answer=question.expected_answer,
                generated_answer=gen_answer,
                evidence_chunks=final_chunks,
            )

        question_evals.append(
            AgenticQuestionEvalResult(
                question_id=question.id,
                question_text=question.question_text,
                benchmark_category=bench_cat,
                answerability=q_answerability,
                failure_category=q_failure,
                question_type=q_type,
                workflow_id=workflow_id,
                relevant_chunk_ids=rel_ids,
                initial_retrieved_chunks=[c.model_dump(mode="json") for c in init_chunks],
                final_retrieved_chunks=[c.model_dump(mode="json") for c in final_chunks],
                initial_retrieval_metrics=init_metrics,
                final_retrieval_metrics=final_metrics,
                retrieval_delta=retrieval_delta,
                repair_triggered=repair_triggered,
                repair_succeeded=repair_succeeded,
                repair_attempts_count=repair_attempts_count,
                stop_reason=stop_reason,
                expected_answer=question.expected_answer,
                generated_answer=gen_answer,
                generation_model=gen_model,
                citations=[c.model_dump(mode="json") for c in citations],
                abstained=abstained,
                abstention_reason=abstention_reason,
                abstention_result=abst_outcome,
                answer_correctness=ans_corr,
                faithfulness=faith,
                citation_correctness=cit_corr,
                answer_completeness=ans_comp,
                appropriate_abstention=app_abst,
                human_grades=None,
                llm_judge_scores=judge_scores,
                budget_consumption=budget_summary,
                latency_ms=latency_ms,
            )
        )

    agg, rel_m, eff_m, stat_m = compute_experiment_aggregates(question_evals)
    experiment_id = f"aexp_{uuid4().hex[:12]}"

    model_cfg = {
        "embedding_model": effective_settings.embedding_model,
        "reranker_model": (
            effective_settings.reranker_model if payload.reranking_enabled else None
        ),
        "ollama_model": effective_settings.ollama_model,
        "use_extractive_fallback": payload.use_extractive_fallback,
        "enable_llm_judge": payload.enable_llm_judge,
    }
    retrieval_cfg = {
        "strategy": strategy,
        "top_k": resolved_top_k,
        "initial_top_k": payload.initial_top_k,
        "dense_weight": dw,
        "bm25_weight": bw,
        "rrf_constant": rrf_k,
        "reranking_enabled": payload.reranking_enabled,
        "chunk_size": effective_settings.chunk_size,
        "chunk_overlap": effective_settings.chunk_overlap,
    }
    inspection_cfg = {
        "enabled": payload.system_type
        not in ("fixed_rag", "always_on_iterative", "ablation_no_inspector"),
        "mode": effective_settings.evidence_inspection_mode,
        "min_relevance": effective_settings.evidence_min_relevance,
        "min_coverage": effective_settings.evidence_min_coverage,
        "min_completeness": effective_settings.evidence_min_completeness,
    }
    repair_cfg = {
        "enabled": payload.system_type != "fixed_rag",
        "always_on_actions": (
            payload.always_on_actions if payload.system_type == "always_on_iterative" else None
        ),
        "diagnosis_enabled": payload.system_type
        not in ("fixed_rag", "always_on_iterative", "ablation_no_diagnoser"),
        "diagnosis_mode": effective_settings.diagnosis_mode,
        "planner_enabled": payload.system_type
        not in ("fixed_rag", "always_on_iterative", "ablation_no_planner"),
        "planner_mode": effective_settings.repair_planner_mode,
        "verifier_enabled": payload.system_type
        not in ("fixed_rag", "always_on_iterative", "ablation_no_verifier"),
        "verification_min_improvement_delta": effective_settings.verification_min_improvement_delta,
    }
    budget_cfg = {
        "enabled": budget_enabled,
        "max_repair_attempts": effective_settings.max_repair_attempts,
        "max_llm_calls": effective_settings.max_llm_calls,
        "max_query_rewrites": effective_settings.max_query_rewrites,
        "max_decomposition_calls": effective_settings.max_decomposition_calls,
        "max_candidate_chunks": effective_settings.max_candidate_chunks,
        "max_workflow_duration_seconds": effective_settings.max_workflow_duration_seconds,
        "cost_weights": {
            "retrieval": effective_settings.budget_retrieval_weight,
            "reranking": effective_settings.budget_reranking_weight,
            "llm": effective_settings.budget_llm_weight,
            "token": effective_settings.budget_token_weight,
        },
    }

    row = AgenticExperiment(
        id=experiment_id,
        system_type=payload.system_type,
        ablation_component=ablation_component,
        dataset_id=dataset.id,
        dataset_name=dataset.dataset_name,
        split_name=payload.split_name,
        model_configuration=model_cfg,
        retrieval_configuration=retrieval_cfg,
        inspection_configuration=inspection_cfg,
        repair_configuration=repair_cfg,
        budget_configuration=budget_cfg,
        aggregate_metrics=agg,
        reliability_metrics=rel_m,
        efficiency_metrics=eff_m,
        statistical_summary=stat_m,
    )
    q_rows = [
        AgenticExperimentQuestionResult(
            experiment_id=experiment_id,
            question_id=q.question_id,
            question_text=q.question_text,
            benchmark_category=q.benchmark_category,
            answerability=q.answerability,
            failure_category=q.failure_category,
            question_type=q.question_type,
            workflow_id=q.workflow_id,
            relevant_chunk_ids=q.relevant_chunk_ids,
            initial_retrieved_chunks=q.initial_retrieved_chunks,
            final_retrieved_chunks=q.final_retrieved_chunks,
            initial_retrieval_metrics=q.initial_retrieval_metrics,
            final_retrieval_metrics=q.final_retrieval_metrics,
            retrieval_delta=q.retrieval_delta,
            repair_triggered=q.repair_triggered,
            repair_succeeded=q.repair_succeeded,
            repair_attempts_count=q.repair_attempts_count,
            stop_reason=q.stop_reason,
            expected_answer=q.expected_answer,
            generated_answer=q.generated_answer,
            generation_model=q.generation_model,
            citations=q.citations,
            abstained=q.abstained,
            abstention_reason=q.abstention_reason,
            abstention_result=q.abstention_result,
            answer_correctness=q.answer_correctness,
            faithfulness=q.faithfulness,
            citation_correctness=q.citation_correctness,
            answer_completeness=q.answer_completeness,
            appropriate_abstention=q.appropriate_abstention,
            human_grades=q.human_grades,
            llm_judge_scores=q.llm_judge_scores,
            budget_consumption=q.budget_consumption,
            latency_ms=q.latency_ms,
        )
        for q in question_evals
    ]

    db.add(row)
    db.add_all(q_rows)
    db.flush()
    db.refresh(row)

    detail = to_agentic_experiment_detail(row)
    trace_path = _write_agentic_experiment_trace(effective_settings.experiments_directory, detail)
    row.trace_file_path = trace_path
    db.commit()
    db.refresh(row)
    return row


def list_agentic_experiments(db: Session) -> list[AgenticExperiment]:
    """List saved Phase 15 experiments ordered newest first."""
    stmt = select(AgenticExperiment).order_by(AgenticExperiment.created_at.desc())
    return list(db.scalars(stmt).all())


def get_agentic_experiment(db: Session, experiment_id: str) -> AgenticExperiment:
    """Return a saved Phase 15 experiment with question rows."""
    stmt = (
        select(AgenticExperiment)
        .options(selectinload(AgenticExperiment.question_results))
        .where(AgenticExperiment.id == experiment_id)
    )
    row = db.scalars(stmt).first()
    if row is None:
        raise ExperimentNotFoundError(f"Agentic experiment '{experiment_id}' not found.")
    return row


def submit_human_grades(
    *,
    db: Session,
    experiment_id: str,
    payload: HumanGradeSubmissionRequest,
) -> AgenticExperiment:
    """Attach human evaluation rubric scores onto stored question results."""
    row = get_agentic_experiment(db, experiment_id)
    by_qid = {q.question_id: q for q in row.question_results}
    for grade in payload.grades:
        target = by_qid.get(grade.question_id)
        if target is None:
            raise EvaluationError(
                f"Question '{grade.question_id}' not found in experiment '{experiment_id}'."
            )
        target.human_grades = {
            "reviewer": payload.reviewer,
            "correctness": grade.correctness,
            "faithfulness": grade.faithfulness,
            "completeness": grade.completeness,
            "notes": grade.notes,
        }
    db.commit()
    db.refresh(row)
    return row


def compare_agentic_experiments(
    *,
    db: Session,
    experiment_ids: list[str],
    baseline_id: str | None = None,
) -> AgenticComparisonResponse:
    """Compute paired comparisons across selected Phase 15 experiments."""
    if not experiment_ids:
        raise EvaluationError("Provide at least one experiment_id to compare.")

    loaded = [get_agentic_experiment(db, eid) for eid in experiment_ids]
    summaries = [to_agentic_experiment_summary(item) for item in loaded]
    details = [to_agentic_experiment_detail(item) for item in loaded]

    base_detail = details[0]
    if baseline_id is not None:
        matched = next((d for d in details if d.experiment_id == baseline_id), None)
        if matched is None:
            raise EvaluationError(
                f"baseline_id '{baseline_id}' must be included in experiment_ids."
            )
        base_detail = matched

    paired_list: list[PairedComparisonResult] = []
    for cand in details:
        if cand.experiment_id == base_detail.experiment_id:
            continue
        shared_n, metric_rows = compute_paired_comparison(
            base_detail.question_results, cand.question_results
        )
        paired_list.append(
            PairedComparisonResult(
                baseline_experiment_id=base_detail.experiment_id,
                baseline_system_type=base_detail.system_type,
                candidate_experiment_id=cand.experiment_id,
                candidate_system_type=cand.system_type,
                shared_question_count=shared_n,
                metrics=metric_rows,
            )
        )

    return AgenticComparisonResponse(
        experiments=summaries,
        paired_comparisons=paired_list,
    )


# Silence unused import check if extract_ollama_token_usage is referenced later
_ = extract_ollama_token_usage
