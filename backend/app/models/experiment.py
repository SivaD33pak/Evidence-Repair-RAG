"""SQLAlchemy ORM models for retrieval evaluation experiments and question traces."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base


def _utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Experiment(Base):
    """Represents a saved retrieval evaluation experiment configuration and summary."""

    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("datasets.id"),
        nullable=False,
        index=True,
    )
    dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)
    retrieval_strategy: Mapped[str] = mapped_column(String(32), nullable=False)
    embedding_model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    chunk_size: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_overlap: Mapped[int] = mapped_column(Integer, nullable=False)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    initial_top_k: Mapped[int | None] = mapped_column(Integer, nullable=True)
    dense_weight: Mapped[float | None] = mapped_column(Float, nullable=True)
    bm25_weight: Mapped[float | None] = mapped_column(Float, nullable=True)
    rrf_constant: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reranking_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    reranker_model: Mapped[str | None] = mapped_column(String(255), nullable=True)

    question_count: Mapped[int] = mapped_column(Integer, nullable=False)
    labeled_question_count: Mapped[int] = mapped_column(Integer, nullable=False)
    skipped_unlabeled_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    avg_precision_at_k: Mapped[float] = mapped_column(Float, nullable=False)
    avg_recall_at_k: Mapped[float] = mapped_column(Float, nullable=False)
    mrr: Mapped[float] = mapped_column(Float, nullable=False)
    hit_rate_at_k: Mapped[float] = mapped_column(Float, nullable=False)
    avg_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)

    trace_file_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    question_results: Mapped[list["ExperimentQuestionResult"]] = relationship(
        "ExperimentQuestionResult",
        back_populates="experiment",
        cascade="all, delete-orphan",
        order_by="ExperimentQuestionResult.id",
    )


class ExperimentQuestionResult(Base):
    """Represents per-question metrics and retrieval trace for a saved experiment."""

    __tablename__ = "experiment_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("experiments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    question_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    relevant_chunk_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    retrieved_chunks: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="evaluated")

    precision_at_k: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall_at_k: Mapped[float | None] = mapped_column(Float, nullable=True)
    reciprocal_rank: Mapped[float | None] = mapped_column(Float, nullable=True)
    hit_at_k: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)

    expected_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    answerability: Mapped[str | None] = mapped_column(String(32), nullable=True)
    failure_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    question_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    generated_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    answer_correctness: Mapped[float | None] = mapped_column(Float, nullable=True)
    faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    citation_correctness: Mapped[float | None] = mapped_column(Float, nullable=True)
    abstention_result: Mapped[str | None] = mapped_column(String(32), nullable=True)

    experiment: Mapped["Experiment"] = relationship(
        "Experiment",
        back_populates="question_results",
    )
