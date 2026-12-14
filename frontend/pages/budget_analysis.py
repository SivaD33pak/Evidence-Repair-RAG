"""Page 9 — Budget Analysis: resource usage, latency percentiles, tokens & internal cost."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from frontend.components.api_client import BackendAPIError
from frontend.components.charts import build_budget_efficiency_chart
from frontend.components.ui_helpers import (
    cached_list_agentic_experiments,
    current_backend_url,
    format_optional,
    render_api_error,
)


def render() -> None:
    """Render the Budget Analysis page."""
    st.title("Budget & Efficiency Analysis")
    st.caption(
        "Inspect repair attempts, retrieval/reranking/LLM calls, latency percentiles "
        "(avg/median/P95), observed token usage, and normalized internal cost scores."
    )

    base_url = current_backend_url()
    try:
        exp_payload = cached_list_agentic_experiments(base_url)
    except BackendAPIError as exc:
        render_api_error(exc)
        return

    experiments = exp_payload.get("experiments", [])
    if not experiments:
        st.info("No agentic experiments saved yet. Run an experiment first.")
        return

    exp_by_id = {e["experiment_id"]: e for e in experiments}
    selected_ids = st.multiselect(
        "Select Experiments",
        options=list(exp_by_id.keys()),
        default=list(exp_by_id.keys())[: min(8, len(exp_by_id))],
        format_func=lambda eid: f"{eid} | {exp_by_id[eid]['system_type']}",
    )
    if not selected_ids:
        return

    selected = [exp_by_id[eid] for eid in selected_ids]

    chart = build_budget_efficiency_chart(selected)
    if chart is not None:
        st.altair_chart(chart, use_container_width=True)

    rows: list[dict[str, Any]] = []
    for exp in selected:
        eff = exp.get("efficiency_metrics") or {}
        rows.append(
            {
                "experiment_id": exp["experiment_id"],
                "system_type": exp["system_type"],
                "n": eff.get("question_count", 0),
                "Avg Latency (ms)": format_optional(eff.get("avg_latency_ms"), precision=1),
                "Median Latency (ms)": format_optional(eff.get("median_latency_ms"), precision=1),
                "P95 Latency (ms)": format_optional(eff.get("p95_latency_ms"), precision=1),
                "Total Retrievals": eff.get("total_retrieval_calls", 0),
                "Total Reranks": eff.get("total_reranking_calls", 0),
                "Total Repairs": eff.get("total_repair_attempts", 0),
                "Total LLM Calls": eff.get("total_llm_calls", 0),
                "Tokens Observed (n)": eff.get("tokens_available_count", 0),
                "Input Tokens": format_optional(eff.get("total_input_tokens")),
                "Output Tokens": format_optional(eff.get("total_output_tokens")),
                "Avg Internal Cost": format_optional(
                    eff.get("avg_estimated_internal_cost"), precision=3
                ),
                "Total Internal Cost": format_optional(
                    eff.get("total_estimated_internal_cost"), precision=3
                ),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(
        "Note: `estimated_internal_cost` is a normalized internal score derived from configured "
        "resource weights, never real monetary spend. Token counts show `—` when Ollama is offline."
    )


render()
