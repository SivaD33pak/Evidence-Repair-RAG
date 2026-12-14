"""Persistent SQLite workflow trace logger and query helpers (Phase 12)."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.app.models.repair_attempt import RepairAttempt
from backend.app.models.workflow import Workflow
from backend.app.models.workflow_step import WorkflowStep
from backend.app.schemas.agentic import (
    RepairAttemptRecord,
    WorkflowDetailResponse,
    WorkflowState,
    WorkflowStepResponse,
    WorkflowSummary,
    WorkflowTraceResponse,
)


class WorkflowNotFoundError(Exception):
    """Raised when a requested workflow_id does not exist in SQLite."""


def _utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class WorkflowLogger:
    """Persists Workflow, WorkflowStep, and RepairAttempt records to SQLite."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create_workflow(
        self,
        *,
        state: WorkflowState,
        configuration: dict[str, Any],
        started_at: datetime | None = None,
    ) -> Workflow:
        """Insert the initial Workflow record in SQLite."""
        row = Workflow(
            workflow_id=state.workflow_id,
            original_query=state.original_query,
            current_query=state.current_query,
            workflow_status=state.workflow_status.value,
            document_collection=state.document_collection,
            started_at=started_at or _utc_now(),
            configuration=configuration,
            initial_retrieval=[],
            accepted_evidence=[],
            inspection_result=None,
            inspection_history=[],
            diagnosis=None,
            diagnosis_history=[],
            verification_results=[],
            final_answer=None,
            citations=[],
            final_source_chunk_ids=[],
            budget_summary=state.budget_state.model_dump(mode="json"),
            abstention_reason=None,
            error_message=None,
        )
        self.db.add(row)
        self.db.commit()
        self.db.refresh(row)
        return row

    def log_step(
        self,
        *,
        workflow_id: str,
        step_index: int,
        step_name: str,
        status: str,
        input_payload: dict[str, Any],
        output_payload: dict[str, Any],
        duration_ms: float,
        error_message: str | None = None,
    ) -> WorkflowStep:
        """Append one chronological WorkflowStep record and commit."""
        step = WorkflowStep(
            workflow_id=workflow_id,
            step_index=step_index,
            step_name=step_name,
            status=status,
            input_payload=input_payload,
            output_payload=output_payload,
            duration_ms=round(max(0.0, duration_ms), 2),
            error_message=error_message,
            created_at=_utc_now(),
        )
        self.db.add(step)
        self.db.commit()
        self.db.refresh(step)
        return step

    def log_repair_attempt(
        self,
        *,
        workflow_id: str,
        attempt: RepairAttemptRecord,
    ) -> RepairAttempt:
        """Append one RepairAttempt record and commit."""
        row = RepairAttempt(
            workflow_id=workflow_id,
            attempt_number=attempt.attempt_number,
            diagnosis=attempt.diagnosis.model_dump(mode="json"),
            repair_plan=attempt.repair_plan.model_dump(mode="json"),
            execution_result=attempt.execution_result.model_dump(mode="json"),
            verification_result=attempt.verification_result.model_dump(mode="json"),
            accepted=attempt.accepted,
            duration_ms=round(max(0.0, attempt.duration_ms), 2),
            created_at=_utc_now(),
        )
        self.db.add(row)
        self.db.commit()
        self.db.refresh(row)
        return row

    def finalize_workflow(
        self,
        *,
        workflow_id: str,
        state: WorkflowState,
        final_answer: str | None,
        citations: list[dict[str, Any]],
        final_source_chunk_ids: list[str],
        budget_summary: dict[str, Any],
        abstention_reason: str | None = None,
        error_message: str | None = None,
        ended_at: datetime | None = None,
    ) -> Workflow:
        """Persist final workflow state, evidence, answer, citations, and budget summary."""
        row = self.db.get(Workflow, workflow_id)
        if row is None:
            raise WorkflowNotFoundError(f"Workflow '{workflow_id}' not found.")

        row.current_query = state.current_query
        row.workflow_status = state.workflow_status.value
        row.ended_at = ended_at or _utc_now()
        row.initial_retrieval = [c.model_dump(mode="json") for c in state.initial_results]
        row.accepted_evidence = [c.model_dump(mode="json") for c in state.current_results]
        row.inspection_history = [i.model_dump(mode="json") for i in state.inspection_history]
        row.inspection_result = (
            row.inspection_history[-1] if row.inspection_history else None
        )
        row.diagnosis_history = [d.model_dump(mode="json") for d in state.diagnosis_history]
        row.diagnosis = row.diagnosis_history[-1] if row.diagnosis_history else None
        row.verification_results = [
            v.model_dump(mode="json") for v in state.verification_history
        ]
        row.final_answer = final_answer
        row.citations = citations
        row.final_source_chunk_ids = final_source_chunk_ids
        row.budget_summary = budget_summary
        row.abstention_reason = abstention_reason
        row.error_message = error_message

        self.db.commit()
        self.db.refresh(row)
        return row


def list_workflows(
    db: Session,
    *,
    limit: int = 50,
    offset: int = 0,
    workflow_status: str | None = None,
) -> tuple[list[Workflow], int]:
    """Return paginated stored workflows ordered newest-first alongside total count."""
    base_stmt = select(Workflow).options(selectinload(Workflow.repair_attempts))
    count_stmt = select(func.count()).select_from(Workflow)

    if workflow_status:
        cleaned_status = workflow_status.strip().lower()
        base_stmt = base_stmt.where(Workflow.workflow_status == cleaned_status)
        count_stmt = count_stmt.where(Workflow.workflow_status == cleaned_status)

    total = int(db.scalar(count_stmt) or 0)
    rows = list(
        db.scalars(
            base_stmt.order_by(Workflow.started_at.desc(), Workflow.workflow_id.desc())
            .offset(offset)
            .limit(limit)
        ).all()
    )
    return rows, total


def get_workflow(db: Session, workflow_id: str) -> Workflow:
    """Fetch a stored Workflow with its steps and repair attempts."""
    row = db.scalar(
        select(Workflow)
        .options(
            selectinload(Workflow.steps),
            selectinload(Workflow.repair_attempts),
        )
        .where(Workflow.workflow_id == workflow_id)
    )
    if row is None:
        raise WorkflowNotFoundError(f"Workflow '{workflow_id}' was not found.")
    return row


def to_workflow_summary(row: Workflow) -> WorkflowSummary:
    """Convert a Workflow ORM row into a WorkflowSummary schema."""
    return WorkflowSummary(
        workflow_id=row.workflow_id,
        original_query=row.original_query,
        workflow_status=row.workflow_status,
        document_collection=row.document_collection,
        started_at=row.started_at,
        ended_at=row.ended_at,
        repair_attempt_count=len(row.repair_attempts),
        abstention_reason=row.abstention_reason,
        error_message=row.error_message,
    )


def _serialize_attempt_row(attempt: RepairAttempt) -> dict[str, Any]:
    """Serialize a RepairAttempt ORM row into a JSON-friendly dict."""
    return {
        "attempt_number": attempt.attempt_number,
        "diagnosis": attempt.diagnosis,
        "repair_plan": attempt.repair_plan,
        "execution_result": attempt.execution_result,
        "verification_result": attempt.verification_result,
        "accepted": attempt.accepted,
        "duration_ms": attempt.duration_ms,
        "created_at": attempt.created_at.isoformat(),
    }


def to_workflow_detail(row: Workflow) -> WorkflowDetailResponse:
    """Convert a Workflow ORM row into a full reloadable WorkflowDetailResponse."""
    return WorkflowDetailResponse(
        workflow_id=row.workflow_id,
        original_query=row.original_query,
        current_query=row.current_query,
        workflow_status=row.workflow_status,
        document_collection=row.document_collection,
        started_at=row.started_at,
        ended_at=row.ended_at,
        configuration=row.configuration,
        initial_retrieval=row.initial_retrieval,
        accepted_evidence=row.accepted_evidence,
        inspection_result=row.inspection_result,
        inspection_history=row.inspection_history,
        diagnosis=row.diagnosis,
        diagnosis_history=row.diagnosis_history,
        verification_results=row.verification_results,
        repair_attempts=[_serialize_attempt_row(a) for a in row.repair_attempts],
        final_answer=row.final_answer,
        citations=row.citations,
        final_source_chunk_ids=row.final_source_chunk_ids,
        budget_summary=row.budget_summary,
        abstention_reason=row.abstention_reason,
        error_message=row.error_message,
    )


def to_workflow_trace(row: Workflow) -> WorkflowTraceResponse:
    """Convert a Workflow ORM row into chronological WorkflowTraceResponse."""
    steps = [
        WorkflowStepResponse(
            step_index=step.step_index,
            step_name=step.step_name,
            status=step.status,
            input_payload=step.input_payload,
            output_payload=step.output_payload,
            duration_ms=step.duration_ms,
            error_message=step.error_message,
            created_at=step.created_at,
        )
        for step in row.steps
    ]
    return WorkflowTraceResponse(
        workflow_id=row.workflow_id,
        original_query=row.original_query,
        workflow_status=row.workflow_status,
        started_at=row.started_at,
        ended_at=row.ended_at,
        steps=steps,
        repair_attempts=[_serialize_attempt_row(a) for a in row.repair_attempts],
        budget_summary=row.budget_summary,
        error_message=row.error_message,
    )
