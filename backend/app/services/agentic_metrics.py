"""Phase 15 evaluation metrics, reliability/efficiency aggregations, and paired statistics.

Independent of FastAPI and Streamlit so every metric formula can be unit-tested
with manually calculated examples. Never fabricates missing labels, token counts,
or statistical significance claims.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from backend.app.schemas.agentic_experiment import (
    AgenticQuestionEvalResult,
    PairedComparisonMetric,
)
from backend.app.schemas.dataset import BenchmarkCategory
from backend.app.schemas.generation import SourceCitation
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.evaluation_service import (
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from backend.app.services.evidence_inspector import extract_content_tokens

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def classify_benchmark_category(
    *,
    benchmark_category: str | None,
    question_type: str | None,
    failure_category: str | None,
    answerability: str | None,
    relevant_chunk_count: int,
) -> BenchmarkCategory:
    """Resolve one of the 8 Phase 15 question categories cleanly from question metadata."""
    if benchmark_category in (
        "direct_factual",
        "semantic_paraphrase",
        "keyword_mismatch",
        "multi_part",
        "surrounding_context",
        "multi_chunk_distributed",
        "unanswerable",
        "difficult_retrieval",
    ):
        return benchmark_category  # type: ignore[return-value]

    if answerability == "unanswerable" or question_type == "unanswerable":
        return "unanswerable"
    if failure_category == "keyword_mismatch":
        return "keyword_mismatch"
    if failure_category in (
        "semantic_retrieval_failure",
        "keyword_retrieval_failure",
        "ranking_failure",
    ):
        return "difficult_retrieval"
    if question_type == "context_dependent" or failure_category == "insufficient_context":
        return "surrounding_context"
    if relevant_chunk_count >= 2 and question_type != "multi_part":
        return "multi_chunk_distributed"
    if question_type == "multi_part" or failure_category == "multi_part_question":
        return "multi_part"
    if question_type == "paraphrase":
        return "semantic_paraphrase"
    return "direct_factual"


def _strip_fallback_banner(text: str) -> str:
    """Remove extractive fallback header/citation footer before lexical scoring."""
    cleaned = text.strip()
    if cleaned.startswith("[Extractive Fallback - Ollama Unavailable]"):
        cleaned = cleaned.removeprefix("[Extractive Fallback - Ollama Unavailable]").strip()
    cleaned = re.sub(r"\(Source: [^)]+\)\s*$", "", cleaned).strip()
    return cleaned


def _norm_tokens_and_numbers(text: str) -> list[str]:
    """Extract content tokens plus numeric literals for deterministic comparison."""
    tokens = list(extract_content_tokens(text))
    numbers = _NUMBER_RE.findall(text)
    return tokens + numbers


def compute_retrieval_snapshot(
    retrieved_chunks: Sequence[RetrievalResult],
    relevant_chunk_ids: Sequence[str],
    k: int,
) -> dict[str, float | None]:
    """Compute Phase 6 retrieval metrics + evidence_coverage for one chunk list.

    ``evidence_coverage`` measures ``|all_accepted_chunks ∩ relevant| / |relevant|``
    while ``Precision@K``, ``Recall@K``, ``MRR``, and ``Hit Rate@K`` remain strictly
    evaluated at cutoff ``K`` for apples-to-apples comparison with Phase 6.
    """
    if k <= 0:
        raise ValueError(f"k must be greater than 0, got {k}.")
    rel_unique = list(
        dict.fromkeys(cid.strip() for cid in relevant_chunk_ids if cid and cid.strip())
    )
    if not rel_unique:
        return {
            "precision_at_k": None,
            "recall_at_k": None,
            "reciprocal_rank": None,
            "hit_at_k": None,
            "evidence_coverage": None,
        }

    retrieved_ids = [chunk.chunk_id for chunk in retrieved_chunks]
    rel_set = set(rel_unique)
    accepted_unique = set(retrieved_ids)
    coverage = len(accepted_unique & rel_set) / float(len(rel_set))

    return {
        "precision_at_k": round(precision_at_k(retrieved_ids, rel_unique, k), 4),
        "recall_at_k": round(recall_at_k(retrieved_ids, rel_unique, k), 4),
        "reciprocal_rank": round(reciprocal_rank_at_k(retrieved_ids, rel_unique, k), 4),
        "hit_at_k": round(hit_at_k(retrieved_ids, rel_unique, k), 4),
        "evidence_coverage": round(coverage, 4),
    }


def compute_answer_correctness(
    generated_answer: str | None,
    expected_answer: str | None,
    *,
    abstained: bool,
) -> float | None:
    """Compute deterministic token/number F1 between generated and expected answers.

    Returns ``None`` when ``expected_answer`` is unavailable or when the system
    abstained (abstention accuracy is tracked separately via ``appropriate_abstention``).
    """
    if abstained or not expected_answer or not expected_answer.strip():
        return None
    if not generated_answer or not generated_answer.strip():
        return 0.0

    pred_tokens = _norm_tokens_and_numbers(_strip_fallback_banner(generated_answer))
    gold_tokens = _norm_tokens_and_numbers(expected_answer)
    if not gold_tokens:
        return None
    if not pred_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    gold_counts = Counter(gold_tokens)
    overlap = sum((pred_counts & gold_counts).values())
    if overlap == 0:
        return 0.0

    precision = overlap / float(len(pred_tokens))
    recall = overlap / float(len(gold_tokens))
    f1 = (2.0 * precision * recall) / (precision + recall)
    return round(min(1.0, max(0.0, f1)), 4)


def compute_answer_completeness(
    generated_answer: str | None,
    expected_answer: str | None,
    *,
    abstained: bool,
) -> float | None:
    """Compute recall of expected answer content tokens and numeric facts."""
    if abstained or not expected_answer or not expected_answer.strip():
        return None
    if not generated_answer or not generated_answer.strip():
        return 0.0

    pred_set = set(_norm_tokens_and_numbers(_strip_fallback_banner(generated_answer)))
    gold_tokens = list(dict.fromkeys(_norm_tokens_and_numbers(expected_answer)))
    if not gold_tokens:
        return None
    covered = sum(1 for tok in gold_tokens if tok in pred_set)
    return round(covered / float(len(gold_tokens)), 4)


def compute_faithfulness(
    generated_answer: str | None,
    evidence_chunks: Sequence[RetrievalResult],
    *,
    abstained: bool,
) -> float | None:
    """Measure fraction of non-trivial answer claims/tokens supported by retrieved evidence."""
    if abstained:
        return None
    cleaned = _strip_fallback_banner(generated_answer or "")
    if not cleaned:
        return None
    if not evidence_chunks:
        return 0.0

    evidence_text = "\n".join(chunk.text for chunk in evidence_chunks)
    evidence_tokens = set(_norm_tokens_and_numbers(evidence_text))
    if not evidence_tokens:
        return 0.0

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    if not sentences:
        sentences = [cleaned]

    supported_weight = 0.0
    total_claims = 0
    for sentence in sentences:
        claim_tokens = _norm_tokens_and_numbers(sentence)
        if not claim_tokens:
            continue
        total_claims += 1
        hits = sum(1 for tok in claim_tokens if tok in evidence_tokens)
        supported_weight += hits / float(len(claim_tokens))

    if total_claims == 0:
        return None
    return round(min(1.0, max(0.0, supported_weight / float(total_claims))), 4)


def compute_citation_correctness(
    citations: Sequence[SourceCitation],
    evidence_chunks: Sequence[RetrievalResult],
    generated_answer: str | None,
    *,
    abstained: bool,
) -> float | None:
    """Measure whether returned citations map to real accepted chunks supporting the answer."""
    if abstained:
        return None
    if not generated_answer or not generated_answer.strip():
        return None
    if not citations:
        return 0.0 if evidence_chunks else None

    chunks_by_id = {c.chunk_id: c for c in evidence_chunks}
    answer_tokens = set(_norm_tokens_and_numbers(_strip_fallback_banner(generated_answer)))
    valid_score = 0.0

    for citation in citations:
        chunk = chunks_by_id.get(citation.chunk_id)
        if chunk is None:
            continue
        if not answer_tokens:
            valid_score += 1.0
            continue
        chunk_tokens = set(_norm_tokens_and_numbers(chunk.text))
        if chunk_tokens & answer_tokens:
            valid_score += 1.0
        else:
            # Real cited chunk from accepted evidence, though weak lexical overlap with answer
            valid_score += 0.5

    return round(valid_score / float(len(citations)), 4)


def compute_appropriate_abstention(
    *,
    answerability: str,
    abstained: bool,
) -> tuple[float, str]:
    """Evaluate abstention appropriateness and classify outcome."""
    is_unanswerable = answerability == "unanswerable"
    if is_unanswerable and abstained:
        return 1.0, "correct_abstention"
    if is_unanswerable and not abstained:
        return 0.0, "false_answer_on_unanswerable"
    if not is_unanswerable and not abstained:
        return 1.0, "answered_answerable"
    return 0.0, "missed_answerable_abstention"


def compute_distribution_stats(values: Sequence[float]) -> dict[str, float | int | None]:
    """Compute sample count n, mean, sample SD, median, IQR, and P95."""
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "sd": None,
            "median": None,
            "iqr": None,
            "p95": None,
        }

    ordered = sorted(float(v) for v in values)
    mean_val = sum(ordered) / float(n)
    sd_val = math.sqrt(sum((v - mean_val) ** 2 for v in ordered) / float(n - 1)) if n >= 2 else 0.0

    def _percentile(sorted_vals: list[float], pct: float) -> float:
        if len(sorted_vals) == 1:
            return sorted_vals[0]
        idx = pct * (len(sorted_vals) - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return sorted_vals[lo]
        frac = idx - lo
        return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac

    median_val = _percentile(ordered, 0.50)
    q1 = _percentile(ordered, 0.25)
    q3 = _percentile(ordered, 0.75)
    p95 = _percentile(ordered, 0.95)

    return {
        "n": n,
        "mean": round(mean_val, 4),
        "sd": round(sd_val, 4),
        "median": round(median_val, 4),
        "iqr": round(q3 - q1, 4),
        "p95": round(p95, 4),
    }


def compute_experiment_aggregates(
    results: Sequence[AgenticQuestionEvalResult],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compute aggregate, reliability, efficiency, and statistical summaries.

    Every rate explicitly carries its numerator, denominator, and sample count ``n``.
    """
    total_n = len(results)

    def _extract(key_fn: Any) -> list[float]:
        vals: list[float] = []
        for item in results:
            val = key_fn(item)
            if val is not None:
                vals.append(float(val))
        return vals

    init_p = _extract(lambda r: r.initial_retrieval_metrics.get("precision_at_k"))
    init_r = _extract(lambda r: r.initial_retrieval_metrics.get("recall_at_k"))
    init_mrr = _extract(lambda r: r.initial_retrieval_metrics.get("reciprocal_rank"))
    init_hit = _extract(lambda r: r.initial_retrieval_metrics.get("hit_at_k"))
    init_cov = _extract(lambda r: r.initial_retrieval_metrics.get("evidence_coverage"))

    fin_p = _extract(lambda r: r.final_retrieval_metrics.get("precision_at_k"))
    fin_r = _extract(lambda r: r.final_retrieval_metrics.get("recall_at_k"))
    fin_mrr = _extract(lambda r: r.final_retrieval_metrics.get("reciprocal_rank"))
    fin_hit = _extract(lambda r: r.final_retrieval_metrics.get("hit_at_k"))
    fin_cov = _extract(lambda r: r.final_retrieval_metrics.get("evidence_coverage"))

    delta_r = _extract(lambda r: r.retrieval_delta.get("recall_at_k"))
    delta_mrr = _extract(lambda r: r.retrieval_delta.get("reciprocal_rank"))
    delta_cov = _extract(lambda r: r.retrieval_delta.get("evidence_coverage"))

    repair_labeled = [r for r in results if r.repair_triggered and r.repair_succeeded is not None]
    repair_success_num = sum(1 for r in repair_labeled if r.repair_succeeded)
    repair_success_rate = (
        round(repair_success_num / float(len(repair_labeled)), 4) if repair_labeled else None
    )

    ans_corr = _extract(lambda r: r.answer_correctness)
    faith = _extract(lambda r: r.faithfulness)
    cit_corr = _extract(lambda r: r.citation_correctness)
    ans_comp = _extract(lambda r: r.answer_completeness)
    app_abst = _extract(lambda r: r.appropriate_abstention)

    aggregate_metrics: dict[str, Any] = {
        "question_count": total_n,
        "labeled_question_count": len(fin_r),
        "initial_avg_precision_at_k": compute_distribution_stats(init_p)["mean"],
        "initial_avg_recall_at_k": compute_distribution_stats(init_r)["mean"],
        "initial_mrr": compute_distribution_stats(init_mrr)["mean"],
        "initial_hit_rate_at_k": compute_distribution_stats(init_hit)["mean"],
        "initial_evidence_coverage": compute_distribution_stats(init_cov)["mean"],
        "avg_precision_at_k": compute_distribution_stats(fin_p)["mean"],
        "avg_recall_at_k": compute_distribution_stats(fin_r)["mean"],
        "mrr": compute_distribution_stats(fin_mrr)["mean"],
        "hit_rate_at_k": compute_distribution_stats(fin_hit)["mean"],
        "evidence_coverage": compute_distribution_stats(fin_cov)["mean"],
        "retrieval_improvement_recall": compute_distribution_stats(delta_r)["mean"],
        "retrieval_improvement_mrr": compute_distribution_stats(delta_mrr)["mean"],
        "retrieval_improvement_coverage": compute_distribution_stats(delta_cov)["mean"],
        "repair_triggered_count": sum(1 for r in results if r.repair_triggered),
        "repair_success_numerator": repair_success_num,
        "repair_success_denominator": len(repair_labeled),
        "repair_success_rate": repair_success_rate,
        "answer_correctness": compute_distribution_stats(ans_corr)["mean"],
        "answer_correctness_n": len(ans_corr),
        "faithfulness": compute_distribution_stats(faith)["mean"],
        "faithfulness_n": len(faith),
        "citation_correctness": compute_distribution_stats(cit_corr)["mean"],
        "citation_correctness_n": len(cit_corr),
        "answer_completeness": compute_distribution_stats(ans_comp)["mean"],
        "answer_completeness_n": len(ans_comp),
        "appropriate_abstention": compute_distribution_stats(app_abst)["mean"],
        "appropriate_abstention_n": len(app_abst),
    }

    # --- Reliability Metrics ---
    unanswerable_rows = [r for r in results if r.answerability == "unanswerable"]
    abstained_rows = [r for r in results if r.abstained]
    non_abstained_rows = [r for r in results if not r.abstained]

    tp_abstain = sum(1 for r in unanswerable_rows if r.abstained)
    fp_abstain = sum(1 for r in results if r.answerability != "unanswerable" and r.abstained)

    abstention_precision = (
        round(tp_abstain / float(len(abstained_rows)), 4) if abstained_rows else None
    )
    abstention_recall = (
        round(tp_abstain / float(len(unanswerable_rows)), 4) if unanswerable_rows else None
    )

    unsupported_count = sum(
        1
        for r in non_abstained_rows
        if r.answerability == "unanswerable"
        or (r.faithfulness is not None and r.faithfulness < 0.5)
    )
    unsupported_rate = (
        round(unsupported_count / float(len(non_abstained_rows)), 4) if non_abstained_rows else 0.0
    )

    initial_failures = [
        r
        for r in results
        if r.initial_retrieval_metrics.get("hit_at_k") is not None
        and (
            float(r.initial_retrieval_metrics.get("hit_at_k") or 0.0) == 0.0
            or float(r.initial_retrieval_metrics.get("recall_at_k") or 0.0) < 1.0
        )
    ]
    recovered_failures = [
        r
        for r in initial_failures
        if float(r.final_retrieval_metrics.get("recall_at_k") or 0.0)
        > float(r.initial_retrieval_metrics.get("recall_at_k") or 0.0)
        or float(r.final_retrieval_metrics.get("hit_at_k") or 0.0)
        > float(r.initial_retrieval_metrics.get("hit_at_k") or 0.0)
    ]
    failure_recovery_rate = (
        round(len(recovered_failures) / float(len(initial_failures)), 4)
        if initial_failures
        else None
    )

    reliability_metrics: dict[str, Any] = {
        "unsupported_answer_count": unsupported_count,
        "non_abstained_count": len(non_abstained_rows),
        "unsupported_answer_rate": unsupported_rate,
        "abstained_count": len(abstained_rows),
        "unanswerable_count": len(unanswerable_rows),
        "correct_abstention_count": tp_abstain,
        "false_abstention_count": fp_abstain,
        "abstention_precision": abstention_precision,
        "abstention_recall": abstention_recall,
        "correct_abstention_rate": abstention_recall,
        "initial_failure_count": len(initial_failures),
        "recovered_failure_count": len(recovered_failures),
        "failure_recovery_rate": failure_recovery_rate,
    }

    # --- Efficiency Metrics ---
    latencies = [float(r.latency_ms) for r in results]
    lat_stats = compute_distribution_stats(latencies)
    retrieval_calls = [int(r.budget_consumption.get("retrieval_calls", 0)) for r in results]
    rerank_calls = [int(r.budget_consumption.get("reranking_calls", 0)) for r in results]
    llm_calls = [int(r.budget_consumption.get("llm_calls", 0)) for r in results]
    repair_attempts = [int(r.repair_attempts_count) for r in results]
    internal_costs = [
        float(r.budget_consumption.get("estimated_internal_cost", 0.0)) for r in results
    ]

    observed_in_tokens = [
        int(r.budget_consumption["input_tokens"])
        for r in results
        if r.budget_consumption.get("input_tokens") is not None
    ]
    observed_out_tokens = [
        int(r.budget_consumption["output_tokens"])
        for r in results
        if r.budget_consumption.get("output_tokens") is not None
    ]

    stop_reason_counts: dict[str, int] = {}
    for r in results:
        reason_key = r.stop_reason or "none"
        stop_reason_counts[reason_key] = stop_reason_counts.get(reason_key, 0) + 1

    efficiency_metrics: dict[str, Any] = {
        "question_count": total_n,
        "avg_latency_ms": lat_stats["mean"],
        "median_latency_ms": lat_stats["median"],
        "p95_latency_ms": lat_stats["p95"],
        "total_retrieval_calls": sum(retrieval_calls),
        "avg_retrieval_calls": round(sum(retrieval_calls) / float(total_n), 4) if total_n else None,
        "total_reranking_calls": sum(rerank_calls),
        "avg_reranking_calls": round(sum(rerank_calls) / float(total_n), 4) if total_n else None,
        "total_repair_attempts": sum(repair_attempts),
        "avg_repair_attempts": round(sum(repair_attempts) / float(total_n), 4) if total_n else None,
        "total_llm_calls": sum(llm_calls),
        "avg_llm_calls": round(sum(llm_calls) / float(total_n), 4) if total_n else None,
        "tokens_available_count": len(observed_in_tokens),
        "total_input_tokens": sum(observed_in_tokens) if observed_in_tokens else None,
        "total_output_tokens": sum(observed_out_tokens) if observed_out_tokens else None,
        "total_estimated_internal_cost": round(sum(internal_costs), 4),
        "avg_estimated_internal_cost": (
            round(sum(internal_costs) / float(total_n), 4) if total_n else None
        ),
        "cost_note": (
            "Normalized internal cost score from configured weights; not real monetary spend."
        ),
        "stop_reason_counts": stop_reason_counts,
    }

    # --- Statistical Summary ---
    statistical_summary: dict[str, Any] = {
        "precision_at_k": compute_distribution_stats(fin_p),
        "recall_at_k": compute_distribution_stats(fin_r),
        "mrr": compute_distribution_stats(fin_mrr),
        "hit_rate_at_k": compute_distribution_stats(fin_hit),
        "evidence_coverage": compute_distribution_stats(fin_cov),
        "answer_correctness": compute_distribution_stats(ans_corr),
        "faithfulness": compute_distribution_stats(faith),
        "citation_correctness": compute_distribution_stats(cit_corr),
        "appropriate_abstention": compute_distribution_stats(app_abst),
        "latency_ms": lat_stats,
        "estimated_internal_cost": compute_distribution_stats(internal_costs),
    }

    return aggregate_metrics, reliability_metrics, efficiency_metrics, statistical_summary


def compute_paired_comparison(
    baseline_results: Sequence[AgenticQuestionEvalResult],
    candidate_results: Sequence[AgenticQuestionEvalResult],
) -> tuple[int, list[PairedComparisonMetric]]:
    """Compute paired differences, win/tie/loss counts, and bootstrap 95% CIs."""
    base_by_q = {r.question_id: r for r in baseline_results}
    cand_by_q = {r.question_id: r for r in candidate_results}
    shared_qids = [qid for qid in base_by_q if qid in cand_by_q]

    metric_extractors: list[tuple[str, Any, bool]] = [
        ("recall_at_k", lambda r: r.final_retrieval_metrics.get("recall_at_k"), True),
        ("mrr", lambda r: r.final_retrieval_metrics.get("reciprocal_rank"), True),
        ("evidence_coverage", lambda r: r.final_retrieval_metrics.get("evidence_coverage"), True),
        ("answer_correctness", lambda r: r.answer_correctness, True),
        ("faithfulness", lambda r: r.faithfulness, True),
        ("appropriate_abstention", lambda r: r.appropriate_abstention, True),
        ("latency_ms", lambda r: r.latency_ms, False),
        (
            "estimated_internal_cost",
            lambda r: r.budget_consumption.get("estimated_internal_cost"),
            False,
        ),
    ]

    metrics_out: list[PairedComparisonMetric] = []
    rng = random.Random(42)

    for metric_name, extractor, higher_is_better in metric_extractors:
        pairs: list[tuple[float, float]] = []
        for qid in shared_qids:
            b_val = extractor(base_by_q[qid])
            c_val = extractor(cand_by_q[qid])
            if b_val is not None and c_val is not None:
                pairs.append((float(b_val), float(c_val)))

        n = len(pairs)
        if n == 0:
            metrics_out.append(
                PairedComparisonMetric(
                    metric_name=metric_name,
                    n=0,
                    power_note="No paired non-null observations.",
                )
            )
            continue

        b_vals = [p[0] for p in pairs]
        c_vals = [p[1] for p in pairs]
        diffs = [p[1] - p[0] for p in pairs]

        b_mean = sum(b_vals) / float(n)
        c_mean = sum(c_vals) / float(n)
        mean_diff = sum(diffs) / float(n)
        sd_diff = (
            math.sqrt(sum((d - mean_diff) ** 2 for d in diffs) / float(n - 1)) if n >= 2 else 0.0
        )

        wins = 0
        ties = 0
        losses = 0
        for d in diffs:
            if abs(d) < 1e-9:
                ties += 1
            elif (d > 0 and higher_is_better) or (d < 0 and not higher_is_better):
                wins += 1
            else:
                losses += 1

        ci_low: float | None = None
        ci_high: float | None = None
        power_note = ""
        if n >= 10:
            boot_means = []
            for _ in range(500):
                sample = [diffs[rng.randrange(n)] for _ in range(n)]
                boot_means.append(sum(sample) / float(n))
            boot_means.sort()
            ci_low = round(boot_means[int(0.025 * len(boot_means))], 4)
            ci_high = round(boot_means[int(0.975 * len(boot_means))], 4)
            if n < 20:
                power_note = (
                    f"Small paired sample (n={n} < 20); interpret confidence intervals cautiously."
                )
        else:
            power_note = (
                f"Sample size n={n} is too small for reliable confidence intervals; "
                "reporting descriptive paired differences only."
            )

        metrics_out.append(
            PairedComparisonMetric(
                metric_name=metric_name,
                n=n,
                baseline_mean=round(b_mean, 4),
                candidate_mean=round(c_mean, 4),
                mean_diff=round(mean_diff, 4),
                sd_diff=round(sd_diff, 4),
                ci_95_low=ci_low,
                ci_95_high=ci_high,
                wins=wins,
                ties=ties,
                losses=losses,
                power_note=power_note,
            )
        )

    return len(shared_qids), metrics_out
