"""Altair chart builders backed strictly by genuine backend experiment/retrieval data."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd


def strategy_display_name(exp: dict[str, Any]) -> str:
    """Return a readable cohort label covering all 5 Update 3 comparison modes."""
    strategy = str(exp.get("retrieval_strategy", "")).lower()
    reranked = bool(exp.get("reranking_enabled"))
    if strategy == "vector":
        return "Vector RAG + Rerank" if reranked else "Vector RAG"
    if strategy == "bm25":
        return "BM25 RAG + Rerank" if reranked else "BM25 RAG"
    if strategy == "hybrid":
        return "Hybrid RAG + Reranking" if reranked else "Weighted Hybrid RAG"
    if strategy == "rrf":
        return "Hybrid RAG + Reranking (RRF)" if reranked else "RRF Hybrid RAG"
    return f"{strategy} (+Rerank)" if reranked else strategy


def experiment_label(exp: dict[str, Any]) -> str:
    """Format a concise, unique label for an experiment across charts and tables."""
    exp_id = str(exp.get("experiment_id", ""))
    short_id = exp_id[-6:] if len(exp_id) > 6 else exp_id
    strategy = str(exp.get("retrieval_strategy", "?"))
    top_k = exp.get("top_k", "?")
    rerank_tag = "+rerank" if exp.get("reranking_enabled") else ""
    if strategy == "rrf" and exp.get("rrf_constant") is not None:
        return f"rrf(c={exp['rrf_constant']}){rerank_tag} (k={top_k}, {short_id})"
    return f"{strategy}{rerank_tag} (k={top_k}, {short_id})"


def build_metric_comparison_chart(experiments: list[dict[str, Any]]) -> alt.Chart | None:
    """Build a grouped bar chart comparing Precision@K, Recall@K, MRR, and Hit Rate@K."""
    if not experiments:
        return None

    rows: list[dict[str, Any]] = []
    metric_keys = [
        ("avg_precision_at_k", "Precision@K"),
        ("avg_recall_at_k", "Recall@K"),
        ("mrr", "MRR"),
        ("hit_rate_at_k", "Hit Rate@K"),
    ]
    for exp in experiments:
        label = experiment_label(exp)
        for key, display_name in metric_keys:
            value = exp.get(key)
            if value is not None:
                rows.append(
                    {
                        "Experiment": label,
                        "Metric": display_name,
                        "Value": float(value),
                    }
                )

    if not rows:
        return None

    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Metric:N", title="Metric", sort=[m[1] for m in metric_keys]),
            y=alt.Y("Value:Q", title="Score", scale=alt.Scale(domain=[0.0, 1.0])),
            xOffset="Experiment:N",
            color=alt.Color("Experiment:N", title="Experiment"),
            tooltip=["Experiment:N", "Metric:N", alt.Tooltip("Value:Q", format=".4f")],
        )
        .properties(height=340)
    )


def build_latency_comparison_chart(experiments: list[dict[str, Any]]) -> alt.Chart | None:
    """Build a bar chart comparing average retrieval latency (ms) across experiments."""
    if not experiments:
        return None

    rows = [
        {
            "Experiment": experiment_label(exp),
            "Avg Latency (ms)": float(exp["avg_latency_ms"]),
            "Strategy": str(exp.get("retrieval_strategy", "")),
        }
        for exp in experiments
        if exp.get("avg_latency_ms") is not None
    ]
    if not rows:
        return None

    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Experiment:N", title="Experiment", sort=None),
            y=alt.Y("Avg Latency (ms):Q", title="Avg Latency (ms)"),
            color=alt.Color("Experiment:N", legend=None),
            tooltip=[
                "Experiment:N",
                "Strategy:N",
                alt.Tooltip("Avg Latency (ms):Q", format=".2f"),
            ],
        )
        .properties(height=320)
    )


def build_rerank_shift_chart(results: list[dict[str, Any]]) -> alt.Chart | None:
    """Compare original retrieval rank vs. final reranked rank for reranked passages."""
    reranked_rows: list[dict[str, Any]] = []
    for item in results:
        if not item.get("reranked") or item.get("original_rank") is None:
            continue
        label = f"{item.get('document_name', 'doc')} ({str(item.get('chunk_id', ''))[-6:]})"
        reranked_rows.append(
            {"Passage": label, "Stage": "Initial Rank", "Rank": int(item["original_rank"])}
        )
        reranked_rows.append(
            {"Passage": label, "Stage": "Reranked Rank", "Rank": int(item["rank"])}
        )

    if not reranked_rows:
        return None

    df = pd.DataFrame(reranked_rows)
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Passage:N", title="Passage", sort=None),
            y=alt.Y("Rank:Q", title="Rank (lower is better)"),
            xOffset="Stage:N",
            color=alt.Color("Stage:N", title="Ranking Stage"),
            tooltip=["Passage:N", "Stage:N", "Rank:Q"],
        )
        .properties(height=280)
    )


def build_rank_vs_relevance_chart(
    retrieved_chunks: list[dict[str, Any]],
    relevant_chunk_ids: list[str],
) -> alt.Chart | None:
    """Visualize retrieved chunk rank and score colored by ground-truth relevance."""
    if not retrieved_chunks:
        return None

    relevant_set = set(relevant_chunk_ids)
    rows = [
        {
            "Rank": f"#{item.get('rank', idx)}",
            "RankOrder": int(item.get("rank", idx)),
            "Chunk": f"{item.get('document_name', 'doc')} ({str(item.get('chunk_id', ''))[-6:]})",
            "Score": float(item.get("score", 0.0)),
            "Score Type": str(item.get("score_type", "score")),
            "Relevance": (
                "Relevant" if str(item.get("chunk_id")) in relevant_set else "Not Relevant"
            ),
        }
        for idx, item in enumerate(retrieved_chunks, start=1)
    ]
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Rank:N", title="Retrieved Rank", sort=list(df["Rank"])),
            y=alt.Y("Score:Q", title="Retrieval Score"),
            color=alt.Color(
                "Relevance:N",
                scale=alt.Scale(
                    domain=["Relevant", "Not Relevant"],
                    range=["#2e7d32", "#9e9e9e"],
                ),
            ),
            tooltip=[
                "Rank:N",
                "Chunk:N",
                "Relevance:N",
                "Score Type:N",
                alt.Tooltip("Score:Q", format=".4f"),
            ],
        )
        .properties(height=260)
    )


def build_agentic_system_comparison_chart(
    experiments: list[dict[str, Any]],
) -> alt.Chart | None:
    """Compare retrieval, answer-quality, and abstention metrics across Phase 15 runs."""
    if not experiments:
        return None

    rows: list[dict[str, Any]] = []
    metric_specs = [
        ("avg_recall_at_k", "Recall@K", "aggregate_metrics"),
        ("mrr", "MRR", "aggregate_metrics"),
        ("evidence_coverage", "Evidence Coverage", "aggregate_metrics"),
        ("answer_correctness", "Answer Correctness", "aggregate_metrics"),
        ("faithfulness", "Faithfulness", "aggregate_metrics"),
        ("appropriate_abstention", "Appropriate Abstention", "aggregate_metrics"),
        ("failure_recovery_rate", "Failure Recovery", "reliability_metrics"),
    ]
    for exp in experiments:
        label = f"{exp.get('system_type', '?')} ({str(exp.get('experiment_id', ''))[-6:]})"
        for key, display_name, bucket in metric_specs:
            val = (exp.get(bucket) or {}).get(key)
            if val is not None:
                rows.append(
                    {
                        "System": label,
                        "Metric": display_name,
                        "Score": float(val),
                    }
                )
    if not rows:
        return None

    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Metric:N", title="Metric", sort=[m[1] for m in metric_specs]),
            y=alt.Y("Score:Q", title="Score", scale=alt.Scale(domain=[0.0, 1.0])),
            xOffset="System:N",
            color=alt.Color("System:N", title="System"),
            tooltip=["System:N", "Metric:N", alt.Tooltip("Score:Q", format=".4f")],
        )
        .properties(height=360)
    )


def build_ablation_delta_chart(
    full_exp: dict[str, Any] | None,
    ablations: list[dict[str, Any]],
) -> alt.Chart | None:
    """Visualize metric deltas relative to Full Evidence-Repair RAG for Ablations 1-5."""
    if full_exp is None or not ablations:
        return None

    full_agg = full_exp.get("aggregate_metrics") or {}
    full_rel = full_exp.get("reliability_metrics") or {}
    metric_specs = [
        ("avg_recall_at_k", "Recall@K", "agg"),
        ("evidence_coverage", "Coverage", "agg"),
        ("answer_correctness", "Correctness", "agg"),
        ("appropriate_abstention", "Abstention", "agg"),
        ("failure_recovery_rate", "Recovery", "rel"),
    ]
    rows: list[dict[str, Any]] = []
    for ab in ablations:
        label = ab.get("ablation_component") or ab.get("system_type", "ablation")
        ab_agg = ab.get("aggregate_metrics") or {}
        ab_rel = ab.get("reliability_metrics") or {}
        for key, display_name, source in metric_specs:
            base_val = full_agg.get(key) if source == "agg" else full_rel.get(key)
            ab_val = ab_agg.get(key) if source == "agg" else ab_rel.get(key)
            if base_val is not None and ab_val is not None:
                rows.append(
                    {
                        "Ablation": str(label),
                        "Metric": display_name,
                        "Delta vs Full": round(float(ab_val) - float(base_val), 4),
                    }
                )
    if not rows:
        return None

    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Ablation:N", title="Removed Component"),
            y=alt.Y("Delta vs Full:Q", title="Delta vs Full Evidence-Repair RAG"),
            xOffset="Metric:N",
            color=alt.Color("Metric:N", title="Metric"),
            tooltip=["Ablation:N", "Metric:N", alt.Tooltip("Delta vs Full:Q", format="+.4f")],
        )
        .properties(height=340)
    )


def build_budget_efficiency_chart(experiments: list[dict[str, Any]]) -> alt.Chart | None:
    """Visualize average estimated internal cost and average latency across experiments."""
    if not experiments:
        return None
    rows = []
    for exp in experiments:
        eff = exp.get("efficiency_metrics") or {}
        short_id = str(exp.get("experiment_id", ""))[-6:]
        rows.append(
            {
                "System": f"{exp.get('system_type', '?')} ({short_id})",
                "Avg Internal Cost": float(eff.get("avg_estimated_internal_cost") or 0.0),
                "Avg Latency (ms)": float(eff.get("avg_latency_ms") or 0.0),
                "Avg LLM Calls": float(eff.get("avg_llm_calls") or 0.0),
                "Avg Retrieval Calls": float(eff.get("avg_retrieval_calls") or 0.0),
            }
        )
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("System:N", title="System", sort=None),
            y=alt.Y("Avg Internal Cost:Q", title="Avg Estimated Internal Cost Score"),
            color=alt.Color("System:N", legend=None),
            tooltip=[
                "System:N",
                alt.Tooltip("Avg Internal Cost:Q", format=".3f"),
                alt.Tooltip("Avg Latency (ms):Q", format=".1f"),
                alt.Tooltip("Avg LLM Calls:Q", format=".2f"),
                alt.Tooltip("Avg Retrieval Calls:Q", format=".2f"),
            ],
        )
        .properties(height=320)
    )
