"""Unit tests for Update 2 extended dataset and question validation rules."""

from collections.abc import Generator
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.database import Base
from backend.app.models.chunk import Chunk
from backend.app.models.document import Document
from backend.app.services import dataset_service
from backend.app.services.dataset_service import (
    InvalidChunkReferenceError,
)


@pytest.fixture()
def seeded_db(tmp_path: Path) -> Generator[Session, None, None]:
    """Create an isolated SQLite DB seeded with two documents and three chunks."""
    db_path = tmp_path / "dataset_unit.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    with SessionLocal() as db:
        db.add_all(
            [
                Document(
                    id="doc_a",
                    document_name="a.txt",
                    file_type="txt",
                    file_path=str(tmp_path / "a.txt"),
                    file_size_bytes=100,
                    page_count=None,
                    chunk_count=2,
                    ingestion_status="completed",
                ),
                Document(
                    id="doc_b",
                    document_name="b.txt",
                    file_type="txt",
                    file_path=str(tmp_path / "b.txt"),
                    file_size_bytes=50,
                    page_count=None,
                    chunk_count=1,
                    ingestion_status="completed",
                ),
                Chunk(
                    id="doc_a_chunk_0000",
                    document_id="doc_a",
                    document_name="a.txt",
                    chunk_index=0,
                    page_number=None,
                    text="Minimum 7.0 CGPA required.",
                ),
                Chunk(
                    id="doc_a_chunk_0001",
                    document_id="doc_a",
                    document_name="a.txt",
                    chunk_index=1,
                    page_number=None,
                    text="Attendance must be 85 percent.",
                ),
                Chunk(
                    id="doc_b_chunk_0000",
                    document_id="doc_b",
                    document_name="b.txt",
                    chunk_index=0,
                    page_number=None,
                    text="Library allows five books.",
                ),
            ]
        )
        db.commit()
        yield db

    engine.dispose()


def test_extended_dataset_and_question_validation_rules(seeded_db: Session) -> None:
    """Dataset service must validate enums, chunk existence, scope, and unanswerable rules."""
    ds = dataset_service.create_dataset(
        seeded_db,
        dataset_name="  Extended Unit Eval  ",
        description="  Testing Update 2 rules  ",
        document_collection_id="doc_a",
    )
    assert ds.dataset_name == "Extended Unit Eval"
    assert ds.description == "Testing Update 2 rules"
    assert ds.document_collection_id == "doc_a"

    # Multi-chunk answerable question inside doc_a
    q1 = dataset_service.add_question(
        seeded_db,
        ds.id,
        "What CGPA and attendance are required?",
        ["doc_a_chunk_0000", "doc_a_chunk_0001", "doc_a_chunk_0000"],
        expected_answer="7.0 CGPA and 85 percent attendance.",
        answerability="partially_answerable",
        failure_category="multi_part_question",
        question_type="multi_part",
    )
    assert q1.relevant_chunk_ids == ["doc_a_chunk_0000", "doc_a_chunk_0001"]
    assert q1.document_collection_id == "doc_a"

    # Unanswerable question permits empty relevant_chunk_ids
    q2 = dataset_service.add_question(
        seeded_db,
        ds.id,
        "What is the shuttle bus fare?",
        [],
        answerability="unanswerable",
        failure_category="potentially_unavailable",
        question_type="unanswerable",
    )
    assert q2.relevant_chunk_ids == []

    # Answerable with empty chunks fails
    with pytest.raises(InvalidChunkReferenceError):
        dataset_service.add_question(
            seeded_db,
            ds.id,
            "Missing labels?",
            [],
            answerability="answerable",
        )

    # Non-existent chunk fails
    with pytest.raises(InvalidChunkReferenceError, match="missing_id"):
        dataset_service.add_question(
            seeded_db,
            ds.id,
            "Unknown chunk?",
            ["missing_id"],
        )

    # Chunk outside dataset's document_collection_id scope fails
    with pytest.raises(InvalidChunkReferenceError, match="doc_a"):
        dataset_service.add_question(
            seeded_db,
            ds.id,
            "Wrong doc scope?",
            ["doc_b_chunk_0000"],
        )

    # Invalid vocabulary values fail
    with pytest.raises(ValueError, match="Invalid answerability"):
        dataset_service.add_question(
            seeded_db, ds.id, "Q?", ["doc_a_chunk_0000"], answerability="maybe"
        )
    with pytest.raises(ValueError, match="Invalid failure_category"):
        dataset_service.add_question(
            seeded_db, ds.id, "Q?", ["doc_a_chunk_0000"], failure_category="bad_cat"
        )
    with pytest.raises(ValueError, match="Invalid question_type"):
        dataset_service.add_question(
            seeded_db, ds.id, "Q?", ["doc_a_chunk_0000"], question_type="essay"
        )


def test_update_question_preserves_omitted_and_clears_explicit_nulls(seeded_db: Session) -> None:
    """Updating selected fields must preserve omitted ones and allow clearing nullable fields."""
    ds = dataset_service.create_dataset(seeded_db, dataset_name="Update Test")
    q = dataset_service.add_question(
        seeded_db,
        ds.id,
        "Original question?",
        ["doc_a_chunk_0000"],
        expected_answer="7.0 CGPA",
        answerability="answerable",
        failure_category="none",
        question_type="factual",
    )

    updated = dataset_service.update_question(
        seeded_db,
        ds.id,
        q.id,
        expected_answer=None,
        question_type=None,
        failure_category="keyword_mismatch",
        provided_fields={"expected_answer", "question_type", "failure_category"},
    )
    assert updated.question_text == "Original question?"
    assert updated.expected_answer is None
    assert updated.question_type is None
    assert updated.failure_category == "keyword_mismatch"
    assert updated.answerability == "answerable"
