"""SQLAlchemy ORM model for labeled evaluation questions."""

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sqlalchemy import JSON, DateTime, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base

if TYPE_CHECKING:
    from backend.app.models.dataset import Dataset


def _utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Question(Base):
    """Represents a single evaluation question and its relevant chunk IDs."""

    __tablename__ = "questions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    relevant_chunk_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    expected_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    answerability: Mapped[str] = mapped_column(
        String(32), nullable=False, default="answerable"
    )
    failure_category: Mapped[str] = mapped_column(
        String(64), nullable=False, default="none"
    )
    question_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    document_collection_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    benchmark_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    dataset: Mapped["Dataset"] = relationship("Dataset", back_populates="questions")
