"""SQLAlchemy ORM model for persisted Phase 12 agentic workflows."""

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import JSON, DateTime, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base

if TYPE_CHECKING:
    from backend.app.models.repair_attempt import RepairAttempt
    from backend.app.models.workflow_step import WorkflowStep


def _utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Workflow(Base):
    """Represents a complete persisted Evidence-Repair RAG workflow execution."""

    __tablename__ = "workflows"

    workflow_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    original_query: Mapped[str] = mapped_column(Text, nullable=False)
    current_query: Mapped[str] = mapped_column(Text, nullable=False)
    workflow_status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    document_collection: Mapped[str | None] = mapped_column(String(128), nullable=True)

    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, index=True
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    configuration: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    initial_retrieval: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    accepted_evidence: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    inspection_result: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    inspection_history: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    diagnosis: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    diagnosis_history: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    verification_results: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )

    final_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    final_source_chunk_ids: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list
    )
    budget_summary: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    abstention_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    steps: Mapped[list["WorkflowStep"]] = relationship(
        "WorkflowStep",
        back_populates="workflow",
        cascade="all, delete-orphan",
        order_by="WorkflowStep.step_index",
    )
    repair_attempts: Mapped[list["RepairAttempt"]] = relationship(
        "RepairAttempt",
        back_populates="workflow",
        cascade="all, delete-orphan",
        order_by="RepairAttempt.attempt_number",
    )
