"""SQLAlchemy ORM models for Phase 15 agentic evaluation experiments and traces."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base


def _utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class AgenticExperiment(Base):
    """Persisted Phase 15 experiment comparing Fixed, Always-On, Evidence-Repair, or Ablations."""

    __tablename__ = "agentic_experiments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    system_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    ablation_component: Mapped[str | None] = mapped_column(String(64), nullable=True)
    dataset_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("datasets.id"),
        nullable=False,
        index=True,
    )
    dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)
    split_name: Mapped[str] = mapped_column(String(32), nullable=False, default="unspecified")

    model_configuration: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    retrieval_configuration: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    inspection_configuration: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    repair_configuration: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    budget_configuration: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    aggregate_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    reliability_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    efficiency_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    statistical_summary: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    trace_file_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, index=True
    )

    question_results: Mapped[list["AgenticExperimentQuestionResult"]] = relationship(
        "AgenticExperimentQuestionResult",
        back_populates="experiment",
        cascade="all, delete-orphan",
        order_by="AgenticExperimentQuestionResult.id",
    )


class AgenticExperimentQuestionResult(Base):
    """Per-question evaluation metrics, answer quality, reliability, and workflow trace link."""

    __tablename__ = "agentic_experiment_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("agentic_experiments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    question_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    benchmark_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    answerability: Mapped[str] = mapped_column(String(32), nullable=False, default="answerable")
    failure_category: Mapped[str] = mapped_column(String(64), nullable=False, default="none")
    question_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    workflow_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    relevant_chunk_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    initial_retrieved_chunks: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    final_retrieved_chunks: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    initial_retrieval_metrics: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    final_retrieval_metrics: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    retrieval_delta: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    repair_triggered: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    repair_succeeded: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    repair_attempts_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    stop_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)

    expected_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    generated_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    generation_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    abstention_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    abstention_result: Mapped[str | None] = mapped_column(String(64), nullable=True)

    answer_correctness: Mapped[float | None] = mapped_column(Float, nullable=True)
    faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    citation_correctness: Mapped[float | None] = mapped_column(Float, nullable=True)
    answer_completeness: Mapped[float | None] = mapped_column(Float, nullable=True)
    appropriate_abstention: Mapped[float | None] = mapped_column(Float, nullable=True)

    human_grades: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    llm_judge_scores: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    budget_consumption: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    experiment: Mapped["AgenticExperiment"] = relationship(
        "AgenticExperiment",
        back_populates="question_results",
    )
