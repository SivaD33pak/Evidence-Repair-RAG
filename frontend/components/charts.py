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
