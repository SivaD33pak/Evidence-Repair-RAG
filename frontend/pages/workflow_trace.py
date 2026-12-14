"""Page 6 — Workflow Trace: chronological step and repair attempt viewer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components.api_client import BackendAPIError
from frontend.components.ui_helpers import (
    cached_get_workflow_trace,
    cached_list_workflows,
    current_backend_url,
    format_optional,
    render_api_error,
)


def render() -> None:
    """Render the Workflow Trace page."""
    st.title("Workflow Trace")
    st.caption(
        "Inspect chronological workflow steps, inputs, outputs, durations, and errors "
        "for any persisted Evidence-Repair workflow."
    )

    base_url = current_backend_url()
    try:
        wf_list = cached_list_workflows(base_url)
    except BackendAPIError as exc:
        render_api_error(exc)
        return

    workflows = wf_list.get("workflows", [])
    if not workflows:
        st.info("No persisted workflows found yet. Run a query on Agentic Search first.")
        return

    by_id = {wf["workflow_id"]: wf for wf in workflows}
    options = list(by_id.keys())
    preselected = st.session_state.get("selected_workflow_id")
    default_idx = options.index(preselected) if preselected in options else 0

    selected_id = st.selectbox(
        "Select Workflow",
        options=options,
        index=default_idx,
        format_func=lambda wid: (
            f"{wid} | {by_id[wid]['workflow_status']} | "
            f"repairs={by_id[wid].get('repair_attempt_count', 0)} | "
            f"{by_id[wid]['original_query'][:70]}"
        ),
    )

    try:
        trace = cached_get_workflow_trace(base_url, selected_id)
    except BackendAPIError as exc:
        render_api_error(exc)
        return

    st.subheader(f"Trace for `{trace['workflow_id']}` (`{trace['workflow_status']}`)")
    st.caption(f"Query: {trace['original_query']}")
    if trace.get("error_message"):
        st.error(trace["error_message"])

    steps = trace.get("steps", [])
    if not steps:
        st.info("No steps recorded for this workflow.")
        return

    summary_rows = [
        {
            "step_index": s["step_index"],
            "step_name": s["step_name"],
            "status": s["status"],
            "duration_ms": round(float(s.get("duration_ms", 0.0)), 2),
            "error": format_optional(s.get("error_message")),
        }
        for s in steps
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.markdown("**Step Payloads**")
    for s in steps:
        header = (
            f"#{s['step_index']} `{s['step_name']}` — `{s['status']}` "
            f"({round(float(s.get('duration_ms', 0.0)), 2)} ms)"
        )
        with st.expander(header, expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Input**")
                st.json(s.get("input_payload", {}))
            with c2:
                st.markdown("**Output**")
                st.json(s.get("output_payload", {}))
            if s.get("error_message"):
                st.error(s["error_message"])


render()
