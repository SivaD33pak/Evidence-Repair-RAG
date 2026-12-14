"""SQLAlchemy ORM model for individual targeted repair attempts in a workflow."""

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base

if TYPE_CHECKING:
    from backend.app.models.workflow import Workflow


def _utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class RepairAttempt(Base):
    """Represents one diagnosis -> plan -> execution -> verification repair attempt."""

    __tablename__ = "repair_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workflow_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("workflows.workflow_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False)
    diagnosis: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    repair_plan: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    execution_result: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    verification_result: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    accepted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    duration_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    workflow: Mapped["Workflow"] = relationship("Workflow", back_populates="repair_attempts")
