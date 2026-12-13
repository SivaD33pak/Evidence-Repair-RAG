"""Seed a deterministic demo corpus and labeled evaluation dataset.

Usage (from project root):
    python scripts/create_demo_dataset.py
    python scripts/create_demo_dataset.py --reset
    python scripts/create_demo_dataset.py --api-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx  # noqa: E402
from sqlalchemy import select  # noqa: E402

from backend.app.config import get_settings  # noqa: E402
from backend.app.database import SessionLocal, init_db  # noqa: E402
from backend.app.models.dataset import Dataset  # noqa: E402
from backend.app.models.document import Document  # noqa: E402
from backend.app.models.experiment import Experiment  # noqa: E402
from backend.app.services import dataset_service, document_service  # noqa: E402
from backend.app.services.embedding_service import EmbeddingService  # noqa: E402
from backend.app.services.vector_store import VectorStore  # noqa: E402

DEMO_DATASET_NAME = "Campus Policies Demo Dataset"
DEMO_DATASET_DESCRIPTION = (
    "Deterministic sample evaluation dataset covering placement eligibility, "
    "library borrowing, merit scholarships, and hostel regulations."
)

DEMO_DOCUMENTS: dict[str, str] = {
    "demo_placement_policy.txt": (
        "Campus Placement Eligibility Policy (Policy Code: PLC-2026).\n"
        "Final-year undergraduate students must hold a minimum cumulative CGPA of 7.0 "
        "with zero active backlogs to register for Tier-1 campus recruitment drives.\n"
        "Mandatory pre-placement attendance is 85 percent across technical workshops "
        "and mock interview sessions.\n\n"
        "Internship Conversion and Offer Rules:\n"
        "Students who accept a Pre-Placement Offer (PPO) through a summer internship "
        "must submit the signed offer letter to the Training and Placement Cell within "
        "seven working days. Once a Tier-1 offer is accepted, the student is marked "
        "placed and may apply only to one Dream-tier company whose package is at least "
        "1.5 times the accepted offer."
    ),
    "demo_library_rules.txt": (
        "Central Library Circulation Guidelines (Ref: LIB-CIRC-04).\n"
        "Undergraduate students may borrow up to 5 physical books for a loan period of "
        "14 calendar days, while postgraduate researchers may borrow up to 8 books for "
        "30 calendar days.\n"
        "Overdue fines are 5 INR per book per day after the due date, and borrowing "
        "privileges are paused when unpaid fines exceed 100 INR.\n\n"
        "Reference Section and Digital Access:\n"
        "Reference textbooks, thesis archives, and IEEE journal volumes are strictly "
        "for in-library reading and cannot be checked out overnight. Remote VPN access "
        "to digital databases requires an active campus single sign-on credential."
    ),
    "demo_scholarship_guide.txt": (
        "Merit-Cum-Means Scholarship Program (Grant ID: MCM-884).\n"
        "The application window for the Merit-Cum-Means scholarship closes on October 15 "
        "each academic year. Applicants must maintain an annual SGPA of 8.2 or higher "
        "and submit verified family income certificates below 800,000 INR.\n\n"
        "Renewal and Disbursement:\n"
        "Scholarship stipends are disbursed directly to the student's registered bank "
        "account in two equal semester installments. Renewal in subsequent years "
        "requires 80 percent classroom attendance and no disciplinary warnings."
    ),
    "demo_hostel_rules.txt": (
        "Student Hostel Residency Manual (Code: HST-102).\n"
        "Main hostel entry gates close at 10:00 PM on weekdays and 11:00 PM on weekends. "
        "Late entry passes must be requested through the warden portal at least four "
        "hours in advance.\n\n"
        "Quiet Hours and Visitor Policy:\n"
        "Quiet study hours are enforced from 10:30 PM to 6:00 AM daily across all blocks. "
        "External visitors are permitted only in designated common lounges between "
        "9:00 AM and 7:00 PM after registering at the security desk."
    ),
}

# Each question maps to deterministic text markers that identify its relevant chunk(s).
DEMO_QUESTIONS: list[dict[str, object]] = [
    {
        "question_text": (
            "What minimum CGPA and workshop attendance are required for Tier-1 placement?"
        ),
        "evidence_markers": ["minimum cumulative CGPA of 7.0"],
        "expected_answer": (
            "A minimum cumulative CGPA of 7.0 with zero active backlogs and 85% attendance "
            "across technical workshops and mock interview sessions."
        ),
        "answerability": "answerable",
        "failure_category": "none",
        "question_type": "factual",
    },
    {
        "question_text": (
            "What is the policy code for Campus Placement Eligibility and the PPO rule?"
        ),
        "evidence_markers": ["Policy Code: PLC-2026", "Pre-Placement Offer (PPO)"],
        "expected_answer": (
            "The policy code is PLC-2026. Students accepting a PPO must submit the signed offer "
            "letter to the Training and Placement Cell within seven working days."
        ),
        "answerability": "answerable",
        "failure_category": "none",
        "question_type": "multi_part",
    },
    {
        "question_text": (
            "How many books can undergraduate students borrow and what is the overdue fine?"
        ),
        "evidence_markers": ["up to 5 physical books", "Overdue fines are 5 INR"],
        "expected_answer": (
            "Undergraduate students may borrow up to 5 physical books for 14 calendar days, and "
            "the overdue fine is 5 INR per book per day."
        ),
        "answerability": "answerable",
        "failure_category": "none",
        "question_type": "multi_part",
    },
    {
        "question_text": "What is the deadline and grant ID for the Merit-Cum-Means scholarship?",
        "evidence_markers": ["Grant ID: MCM-884"],
        "expected_answer": (
            "The application deadline is October 15 each academic year and the grant ID is MCM-884."
        ),
        "answerability": "answerable",
        "failure_category": "none",
        "question_type": "factual",
    },
    {
        "question_text": "How are scholarship stipends disbursed and what is required for renewal?",
        "evidence_markers": ["two equal semester installments"],
        "expected_answer": (
            "Stipends are disbursed directly to the registered bank account in two equal semester "
            "installments; renewal requires 80% classroom attendance and no disciplinary warnings."
        ),
        "answerability": "answerable",
        "failure_category": "none",
        "question_type": "multi_part",
    },
    {
        "question_text": (
            "When do hostel gates close on weekdays and what are the quiet study hours?"
        ),
        "evidence_markers": ["10:00 PM on weekdays", "Quiet study hours are enforced"],
        "expected_answer": (
            "Main hostel gates close at 10:00 PM on weekdays, and quiet study hours are enforced "
            "from 10:30 PM to 6:00 AM daily."
        ),
        "answerability": "answerable",
        "failure_category": "none",
        "question_type": "multi_part",
    },
    {
        "question_text": "What is the campus shuttle bus fare to the city airport?",
        "evidence_markers": [],
        "expected_answer": None,
        "answerability": "unanswerable",
        "failure_category": "potentially_unavailable",
        "question_type": "unanswerable",
    },
]


def _write_demo_corpus_files(corpus_dir: Path) -> list[tuple[str, bytes]]:
    """Write deterministic demo source files under data/datasets/demo_corpus/."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    files: list[tuple[str, bytes]] = []
    for filename, content in DEMO_DOCUMENTS.items():
        target = corpus_dir / filename
        target.write_text(content, encoding="utf-8")
        files.append((filename, content.encode("utf-8")))
    return files


def _resolve_relevant_chunk_ids(
    chunks_by_text: list[tuple[str, str]],
    markers: list[str],
) -> list[str]:
    """Match deterministic evidence markers to ingested chunk IDs."""
    matched: list[str] = []
    for marker in markers:
        found = [chunk_id for chunk_id, text in chunks_by_text if marker in text]
        if not found:
            raise RuntimeError(
                f"Could not match evidence marker {marker!r} to any ingested chunk."
            )
        for chunk_id in found:
            if chunk_id not in matched:
                matched.append(chunk_id)
    return matched


def _export_dataset_snapshot(
    datasets_dir: Path,
    dataset_id: str,
    dataset_name: str,
    description: str | None,
    questions: list[dict[str, object]],
) -> Path:
    """Persist a readable JSON snapshot of the demo dataset in data/datasets/."""
    datasets_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = datasets_dir / f"{dataset_id}.json"
    payload = {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "description": description,
        "questions": questions,
    }
    snapshot_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return snapshot_path


def seed_standalone(reset: bool = False) -> None:
    """Seed demo documents and evaluation dataset directly via backend services."""
    settings = get_settings()
    settings.ensure_directories()
    init_db()

    corpus_dir = Path(settings.datasets_directory) / "demo_corpus"
    demo_files = _write_demo_corpus_files(corpus_dir)

    embedder = EmbeddingService(model_name=settings.embedding_model)
    vector_store = VectorStore(
        persist_directory=settings.vector_database_path,
        collection_name=settings.chroma_collection_name,
    )

    with SessionLocal() as db:
        existing_ds = db.scalars(
            select(Dataset).where(Dataset.dataset_name == DEMO_DATASET_NAME)
        ).first()
        if existing_ds is not None:
            if not reset:
                print(
                    f"Demo dataset already exists: {existing_ds.id} ({existing_ds.dataset_name}). "
                    "Pass --reset to recreate it."
                )
                return
            linked_experiments = list(
                db.scalars(
                    select(Experiment).where(Experiment.dataset_id == existing_ds.id)
                ).all()
            )
            for exp in linked_experiments:
                db.delete(exp)
            db.flush()
            db.delete(existing_ds)
            db.commit()

        if reset:
            existing_docs = list(
                db.scalars(
                    select(Document).where(Document.document_name.in_(list(DEMO_DOCUMENTS.keys())))
                ).all()
            )
            for doc in existing_docs:
                document_service.delete_document(
                    db=db,
                    document_id=doc.id,
                    settings=settings,
                    vector_store=vector_store,
                )

        all_chunk_pairs: list[tuple[str, str]] = []
        for filename, file_bytes in demo_files:
            doc = document_service.ingest_document(
                db=db,
                filename=filename,
                file_bytes=file_bytes,
                settings=settings,
                embedding_service=embedder,
                vector_store=vector_store,
            )
            _, doc_chunks = document_service.get_document_chunks(db, doc.id)
            all_chunk_pairs.extend((chunk.id, chunk.text) for chunk in doc_chunks)

        dataset = dataset_service.create_dataset(
            db=db,
            dataset_name=DEMO_DATASET_NAME,
            description=DEMO_DATASET_DESCRIPTION,
        )

        snapshot_questions: list[dict[str, object]] = []
        for item in DEMO_QUESTIONS:
            question_text = str(item["question_text"])
            markers = [str(m) for m in item["evidence_markers"]]  # type: ignore[attr-defined]
            answerability = str(item.get("answerability", "answerable"))
            failure_category = str(item.get("failure_category", "none"))
            raw_expected = item.get("expected_answer")
            expected_answer = str(raw_expected) if raw_expected is not None else None
            raw_qtype = item.get("question_type")
            question_type = str(raw_qtype) if raw_qtype is not None else None

            relevant_ids = (
                _resolve_relevant_chunk_ids(all_chunk_pairs, markers) if markers else []
            )
            question = dataset_service.add_question(
                db=db,
                dataset_id=dataset.id,
                question_text=question_text,
                relevant_chunk_ids=relevant_ids,
                expected_answer=expected_answer,
                answerability=answerability,
                failure_category=failure_category,
                question_type=question_type,
            )
            snapshot_questions.append(
                {
                    "question_id": question.id,
                    "question_text": question.question_text,
                    "relevant_chunk_ids": list(question.relevant_chunk_ids),
                    "expected_answer": question.expected_answer,
                    "answerability": question.answerability,
                    "failure_category": question.failure_category,
                    "question_type": question.question_type,
                }
            )

        snapshot_path = _export_dataset_snapshot(
            datasets_dir=Path(settings.datasets_directory),
            dataset_id=dataset.id,
            dataset_name=dataset.dataset_name,
            description=dataset.description,
            questions=snapshot_questions,
        )

        print(
            f"Seeded {len(demo_files)} demo documents ({len(all_chunk_pairs)} chunks) and "
            f"dataset '{dataset.dataset_name}' ({dataset.id}) with "
            f"{len(snapshot_questions)} labeled questions."
        )
        print(f"Dataset snapshot written to: {snapshot_path}")
        print(
            "Note: If the FastAPI backend was already running, restart it so its "
            "in-memory BM25 index hydrates the newly seeded chunks."
        )


def seed_via_api(api_url: str) -> None:
    """Seed demo documents and evaluation dataset through a running FastAPI server."""
    settings = get_settings()
    base_url = api_url.rstrip("/")
    corpus_dir = Path(settings.datasets_directory) / "demo_corpus"
    demo_files = _write_demo_corpus_files(corpus_dir)

    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        health = client.get("/health")
        health.raise_for_status()

        existing = client.get("/datasets").json()
        for ds in existing.get("datasets", []):
            if ds.get("dataset_name") == DEMO_DATASET_NAME:
                print(
                    f"Demo dataset already exists on server: {ds['dataset_id']} "
                    f"({ds['dataset_name']})."
                )
                return

        all_chunk_pairs: list[tuple[str, str]] = []
        for filename, file_bytes in demo_files:
            upload_resp = client.post(
                "/documents/upload",
                files={"file": (filename, file_bytes, "text/plain")},
            )
            upload_resp.raise_for_status()
            doc_id = upload_resp.json()["document_id"]
            chunks_resp = client.get(f"/documents/{doc_id}/chunks")
            chunks_resp.raise_for_status()
            for chunk in chunks_resp.json()["chunks"]:
                all_chunk_pairs.append((chunk["chunk_id"], chunk["text"]))

        ds_resp = client.post(
            "/datasets",
            json={
                "dataset_name": DEMO_DATASET_NAME,
                "description": DEMO_DATASET_DESCRIPTION,
            },
        )
        ds_resp.raise_for_status()
        dataset = ds_resp.json()

        snapshot_questions: list[dict[str, object]] = []
        for item in DEMO_QUESTIONS:
            question_text = str(item["question_text"])
            markers = [str(m) for m in item["evidence_markers"]]  # type: ignore[attr-defined]
            answerability = str(item.get("answerability", "answerable"))
            failure_category = str(item.get("failure_category", "none"))
            raw_expected = item.get("expected_answer")
            expected_answer = str(raw_expected) if raw_expected is not None else None
            raw_qtype = item.get("question_type")
            question_type = str(raw_qtype) if raw_qtype is not None else None

            relevant_ids = (
                _resolve_relevant_chunk_ids(all_chunk_pairs, markers) if markers else []
            )
            q_resp = client.post(
                f"/datasets/{dataset['dataset_id']}/questions",
                json={
                    "question_text": question_text,
                    "relevant_chunk_ids": relevant_ids,
                    "expected_answer": expected_answer,
                    "answerability": answerability,
                    "failure_category": failure_category,
                    "question_type": question_type,
                },
            )
            q_resp.raise_for_status()
            q_body = q_resp.json()
            snapshot_questions.append(
                {
                    "question_id": q_body["question_id"],
                    "question_text": q_body["question_text"],
                    "relevant_chunk_ids": q_body["relevant_chunk_ids"],
                    "expected_answer": q_body.get("expected_answer"),
                    "answerability": q_body.get("answerability"),
                    "failure_category": q_body.get("failure_category"),
                    "question_type": q_body.get("question_type"),
                }
            )

        snapshot_path = _export_dataset_snapshot(
            datasets_dir=Path(settings.datasets_directory),
            dataset_id=dataset["dataset_id"],
            dataset_name=dataset["dataset_name"],
            description=dataset.get("description"),
            questions=snapshot_questions,
        )
        print(
            f"Seeded {len(demo_files)} demo documents ({len(all_chunk_pairs)} chunks) and "
            f"dataset '{dataset['dataset_name']}' ({dataset['dataset_id']}) via {base_url}."
        )
        print(f"Dataset snapshot written to: {snapshot_path}")


def main() -> None:
    """CLI entry point for seeding the demo evaluation dataset."""
    parser = argparse.ArgumentParser(description="Seed demo corpus and evaluation dataset.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing demo dataset and demo documents before re-seeding (standalone mode).",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=None,
        help="Optional running FastAPI base URL (e.g. http://127.0.0.1:8000).",
    )
    args = parser.parse_args()

    if args.api_url:
        seed_via_api(args.api_url)
    else:
        seed_standalone(reset=args.reset)


if __name__ == "__main__":
    main()
