"""Page 5 — Agentic Search: Evidence Inspection, Failure Diagnosis, Repair History & Answer."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.components.api_client import BackendAPIError
from frontend.components.ui_helpers import (
    clear_frontend_caches,
    format_optional,
    get_api_client,
    render_api_error,
    render_citations,
    render_retrieval_passage_card,
)


def _render_inspection_panel(insp: dict[str, Any] | None) -> None:
    """Render Evidence Inspection metrics, missing aspects, and contradictions."""
    if not insp:
        st.info("No evidence inspection record available.")
        return
    cols = st.columns(4)
    cols[0].metric("Sufficient", "Yes" if insp.get("is_sufficient") else "No")
    cols[1].metric("Relevance", format_optional(insp.get("relevance_score"), precision=3))
    cols[2].metric("Coverage", format_optional(insp.get("coverage_score"), precision=3))
    cols[3].metric("Completeness", format_optional(insp.get("completeness_score"), precision=3))
    st.caption(
        f"Method: `{insp.get('inspection_method', '—')}` | "
        f"Supporting Chunks: `{len(insp.get('supporting_chunk_ids', []))}` | "
        f"Contradictions: `{insp.get('has_contradictions', False)}`"
    )
    if insp.get("missing_aspects"):
        st.warning("Missing aspects: " + ", ".join(insp["missing_aspects"]))
    if insp.get("explanation"):
        st.write(insp["explanation"])


def _render_repair_history(attempts: list[dict[str, Any]]) -> None:
    """Render chronological repair attempts with diagnosis, action, and verification."""
    if not attempts:
        st.info(
            "No repair attempts were needed (initial evidence was sufficient or repair disabled)."
        )
        return

    for att in attempts:
        plan = att.get("repair_plan") or {}
        diag = att.get("diagnosis") or {}
        exec_res = att.get("execution_result") or {}
        ver = att.get("verification_result") or {}
        action_name = plan.get("selected_action", "?")
        decision = ver.get("decision", "?")
        accepted_tag = "ACCEPTED" if att.get("accepted") else "REJECTED"
        title = (
            f"Attempt #{att.get('attempt_number', '?')} — "
            f"`{action_name}` -> {decision} [{accepted_tag}] "
            f"({format_optional(att.get('duration_ms'), precision=1)} ms)"
        )
        with st.expander(title, expanded=True):
            st.caption(
                f"Diagnosis: `{diag.get('primary_failure', '—')}` | "
                f"Method: `{diag.get('diagnosis_method', '—')}` | "
                f"Estimated Cost: `{format_optional(plan.get('estimated_cost'), precision=3)}`"
            )
            if plan.get("reason"):
                st.write(f"**Plan Reason:** {plan['reason']}")
            if exec_res.get("query_used"):
                st.caption(f"Query Used: `{exec_res['query_used']}`")
            if ver.get("explanation"):
                st.write(f"**Verification:** {ver['explanation']}")


def render() -> None:
    """Render the Agentic Search page."""
    st.title("Agentic Search (Mode B: Evidence-Repair RAG)")
    st.caption(
        "Execute the bounded Evidence-Repair workflow: initial retrieval, sufficiency inspection, "
        "failure diagnosis, targeted repair, 7-dimension verification, and budget-aware generation."
    )

    client = get_api_client()
    query = st.text_input(
        "Question",
        placeholder="e.g., What is the minimum CGPA and what is the campus bus schedule?",
        key="agentic_search_query",
    )

    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    with col1:
        strategy = st.selectbox(
            "Retrieval Strategy",
            options=["hybrid", "rrf", "vector", "bm25"],
            index=0,
        )
    with col2:
        top_k = int(st.number_input("top_k", min_value=1, max_value=30, value=5, step=1))
    with col3:
        enable_reranking = st.checkbox("Rerank", value=False)
    with col4:
        enable_repair = st.checkbox("Enable Repair", value=True)

    dense_weight: float | None = None
    bm25_weight: float | None = None
    rrf_constant: int | None = None
    if strategy == "hybrid":
        w1, w2 = st.columns(2)
        dense_weight = float(w1.number_input("dense_weight", min_value=0.0, value=0.5, step=0.1))
        bm25_weight = float(w2.number_input("bm25_weight", min_value=0.0, value=0.5, step=0.1))
    elif strategy == "rrf":
        rrf_constant = int(st.number_input("rrf_constant", min_value=1, value=60, step=1))

    with st.expander("Agentic Mode Overrides (Optional)", expanded=False):
        m1, m2, m3 = st.columns(3)
        insp_mode = m1.selectbox("inspection_mode", ["(default)", "heuristic", "llm", "combined"])
        diag_mode = m2.selectbox(
            "diagnosis_mode", ["(default)", "rule_based", "llm_assisted", "combined"]
        )
        plan_mode = m3.selectbox(
            "planner_mode", ["(default)", "rule_based", "llm_assisted", "combined"]
        )
        use_fallback = st.checkbox("Use extractive fallback if Ollama is unavailable", value=True)

    if st.button("Run Agentic Evidence-Repair", type="primary", use_container_width=True):
        try:
            resp = client.run_agentic_answer(
                query=query,
                retrieval_strategy=strategy,
                top_k=top_k,
                enable_reranking=enable_reranking,
                enable_repair=enable_repair,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                rrf_constant=rrf_constant,
                inspection_mode=None if insp_mode == "(default)" else insp_mode,
                diagnosis_mode=None if diag_mode == "(default)" else diag_mode,
                planner_mode=None if plan_mode == "(default)" else plan_mode,
                use_extractive_fallback=use_fallback,
            )
            clear_frontend_caches()
            st.session_state["agentic_last_response"] = resp
            st.session_state["selected_workflow_id"] = resp.get("workflow_id")
        except BackendAPIError as exc:
            render_api_error(exc)

    data = st.session_state.get("agentic_last_response")
    if not data:
        return

    st.divider()
    status_val = data.get("workflow_status", "unknown")
    st.subheader(f"Workflow `{data.get('workflow_id')}` — Status: `{status_val}`")
    st.caption(
        f"Original Query: `{data.get('query')}` | Current Query: `{data.get('current_query')}` | "
        f"Stop Reason: `{format_optional(data.get('stop_reason'))}` | "
        f"Duration: `{format_optional(data.get('total_duration_ms'), precision=1)} ms`"
    )

    if data.get("abstention_reason"):
        st.warning(f"Abstained (`{data['abstention_reason']}`)")
    if data.get("fallback_used"):
        st.info("Extractive fallback was used (Ollama unavailable or LLM budget reached).")

    st.markdown("### Final Answer")
    st.markdown(data.get("final_answer") or "_No answer text returned._")
    render_citations(
        sources=data.get("citations", []),
        retrieval_results=data.get("accepted_evidence", []),
    )

    tab_insp, tab_diag, tab_rep, tab_ev, tab_bud = st.tabs(
        [
            "Evidence Inspection",
            "Failure Diagnosis",
            "Repair History",
            "Initial vs. Accepted Evidence",
            "Budget Consumption",
        ]
    )

    with tab_insp:
        _render_inspection_panel(data.get("inspection_result"))

    with tab_diag:
        diag = data.get("diagnosis")
        if not diag:
            st.info("No failure diagnosis was required.")
        else:
            st.write(
                f"**Primary Failure:** `{diag.get('primary_failure')}` | "
                f"**Method:** `{diag.get('diagnosis_method')}`"
            )
            if diag.get("secondary_failures"):
                st.caption("Secondary failures: " + ", ".join(diag["secondary_failures"]))
            st.write(diag.get("explanation", ""))
            st.json(diag.get("diagnostic_signals", {}))

    with tab_rep:
        _render_repair_history(data.get("repair_attempts", []))

    with tab_ev:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Initial Retrieval (Preserved)**")
            for item in data.get("initial_evidence", []):
                render_retrieval_passage_card(item, expanded=False)
        with c2:
            st.markdown("**Final Accepted Evidence**")
            for item in data.get("accepted_evidence", []):
                render_retrieval_passage_card(item, expanded=False)

    with tab_bud:
        budget = data.get("budget_summary") or {}
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Repair Attempts", budget.get("repair_attempts", 0))
        b2.metric("Retrieval Calls", budget.get("retrieval_calls", 0))
        b3.metric("LLM Calls", budget.get("llm_calls", 0))
        b4.metric(
            "Internal Cost Score",
            format_optional(budget.get("estimated_internal_cost"), precision=3),
        )
        st.caption(
            f"Tokens Available: `{budget.get('tokens_available')}` "
            f"(in={format_optional(budget.get('input_tokens'))}, "
            f"out={format_optional(budget.get('output_tokens'))}) — "
            f"{budget.get('cost_note', '')}"
        )
        st.json(budget)


render()
