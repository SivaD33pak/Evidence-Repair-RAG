# ruff: noqa: E501
"""Seed multi-document Validation and Held-Out Test datasets across all 8 Phase 15 categories.

Usage:
    python scripts/create_agentic_eval_datasets.py
    python scripts/create_agentic_eval_datasets.py --reset
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import select  # noqa: E402

from backend.app.config import get_settings  # noqa: E402
from backend.app.database import SessionLocal, init_db  # noqa: E402
from backend.app.models.agentic_experiment import AgenticExperiment  # noqa: E402
from backend.app.models.dataset import Dataset  # noqa: E402
from backend.app.models.document import Document  # noqa: E402
from backend.app.models.experiment import Experiment  # noqa: E402
from backend.app.services import dataset_service, document_service  # noqa: E402
from backend.app.services.embedding_service import EmbeddingService  # noqa: E402
from backend.app.services.vector_store import VectorStore  # noqa: E402

VALIDATION_DATASET_NAME = "Evidence-Repair Validation Split"
TEST_DATASET_NAME = "Evidence-Repair Held-Out Test Split"

AGENTIC_CORPUS_DOCS: dict[str, str] = {
    "campus_it_vpn_guide.txt": (
        "Campus Information Technology and Network Access Manual (Doc: IT-NET-2026).\n"
        "Section 1: Wireless Onboarding and Eduroam Authentication.\n"
        "All enrolled students and faculty authenticate to the campus Eduroam wireless network "
        "using their institutional username followed by the domain suffix and a hardware-backed "
        "TLS client certificate issued through the Self-Service Portal. Passwords expire every "
        "180 calendar days and must contain at least 14 characters.\n\n"
        "Section 2: Remote Virtual Private Network (VPN) Tunneling.\n"
        "Off-campus access to internal GPU compute clusters, licensed IEEE Xplore repositories, "
        "and financial ERP dashboards requires the WireGuard Split-Tunnel VPN client. "
        "Two-factor verification via FIDO2 security keys or TOTP authenticator apps is mandatory "
        "for every VPN session. Concurrent VPN sessions are capped at 2 active devices per user.\n\n"
        "Section 3: Account Lockout and Helpdesk Escalation.\n"
        "Five consecutive failed sign-in attempts trigger an automatic 30-minute temporary lockout. "
        "Emergency credential resets require presenting a physical government or student photo ID "
        "at the Central Computing Helpdesk on Ground Floor, Turing Block, between 8:30 AM and 6:00 PM."
    ),
    "research_lab_safety_protocol.txt": (
        "Departmental Robotics and Wet-Lab Safety Protocol (Code: LAB-SAF-09).\n"
        "Section 1: Mandatory Personal Protective Equipment and Badge Clearance.\n"
        "Entry into Zone-B laser fabrication bays and chemical synthesis rooms is restricted to "
        "personnel holding Level-2 Safety Certification. Certified researchers must wear ANSI Z87.1 "
        "rated polycarbonate eyewear and flame-resistant lab coats at all times inside active bays.\n\n"
        "Section 2: Hazardous Waste Disposal and Fume Hood Calibration.\n"
        "Halogenated organic solvents must be segregated into amber borosilicate carboys labeled "
        "with exact molarity and generation date. Fume hoods undergo airflow face-velocity calibration "
        "every 90 days; any hood measuring below 100 feet per minute must be tagged out of service.\n\n"
        "Section 3: After-Hours Buddy System and Incident Reporting.\n"
        "Solo work with high-voltage power supplies above 480 volts or cryogenic liquid nitrogen "
        "is strictly prohibited after 8:00 PM; a second trained buddy must remain within visual range. "
        "Near-miss incidents must be logged in the EHS Incident Portal within 24 hours."
    ),
    "academic_integrity_and_appeals.txt": (
        "Academic Integrity Charter and Grade Appeal Procedures (Ref: ACAD-INT-12).\n"
        "Section 1: Citation Standards and Generative AI Disclosure.\n"
        "All submitted coursework, capstone theses, and laboratory reports must attribute external "
        "code, datasets, and paraphrased concepts using IEEE or ACM citation format. Use of local or "
        "cloud generative models for code scaffolding or grammar editing requires a signed AI Tool "
        "Disclosure Appendix specifying exact prompts and model versions.\n\n"
        "Section 2: Plagiarism Review Committee and Sanctions.\n"
        "Suspected academic dishonesty is reviewed by a three-member Faculty Integrity Panel within "
        "10 working days of referral. First-time minor attribution errors result in mandatory "
        "workshop remediation, whereas fabricated experimental data triggers an automatic failing "
        "grade in the course and a two-semester probation notation.\n\n"
        "Section 3: Formal Grade Re-evaluation Petitions.\n"
        "Students contesting a final course grade must file Form GR-402 with the Registrar within "
        "15 calendar days of official grade publication, accompanied by graded exam scripts."
    ),
    "health_insurance_and_clinic.txt": (
        "Student Health Insurance and Campus Wellness Clinic Policy (Policy: HLTH-2026).\n"
        "Section 1: Outpatient Consultation and Immunization Requirements.\n"
        "The Campus Wellness Clinic provides zero-copay primary care consultations Monday through "
        "Saturday from 8:00 AM to 8:00 PM. Incoming students must upload MMR, Tdap, and Hepatitis-B "
        "immunization records prior to course registration.\n\n"
        "Section 2: Inpatient Hospitalization Coverage and Reimbursement.\n"
        "All full-time students are covered under the Group Student Medical Plan with an annual "
        "inpatient hospitalization ceiling of 500,000 INR and a cashless network across 45 partner "
        "hospitals. Out-of-network emergency claims must be submitted with itemized hospital invoices "
        "and discharge summaries within 30 calendar days of discharge.\n\n"
        "Section 3: Mental Health Counseling Confidentiality.\n"
        "Individual psychological counseling sessions are strictly confidential under medical privacy "
        "rules and are never recorded on academic transcripts or shared with department chairs."
    ),
}

# 16 Validation questions (2 per each of the 8 Phase 15 categories)
VALIDATION_QUESTIONS: list[dict[str, object]] = [
    # 1. direct_factual
    {
        "question_text": "How often do Eduroam wireless passwords expire and what is their minimum length?",
        "evidence_markers": ["180 calendar days", "14 characters"],
        "expected_answer": "Eduroam passwords expire every 180 calendar days and must be at least 14 characters long.",
        "answerability": "answerable",
        "failure_category": "none",
        "question_type": "factual",
        "benchmark_category": "direct_factual",
    },
    {
        "question_text": "What is the annual inpatient hospitalization ceiling under the Group Student Medical Plan?",
        "evidence_markers": ["500,000 INR"],
        "expected_answer": "The annual inpatient hospitalization coverage ceiling is 500,000 INR.",
        "answerability": "answerable",
        "failure_category": "none",
        "question_type": "factual",
        "benchmark_category": "direct_factual",
    },
    # 2. semantic_paraphrase
    {
        "question_text": "How many simultaneous devices can connect remotely through the encrypted university tunnel?",
        "evidence_markers": ["Concurrent VPN sessions are capped at 2 active devices"],
        "expected_answer": "Up to 2 active devices per user can maintain concurrent VPN sessions.",
        "answerability": "answerable",
        "failure_category": "semantic_retrieval_failure",
        "question_type": "paraphrase",
        "benchmark_category": "semantic_paraphrase",
    },
    {
        "question_text": "Are department heads informed when a student visits campus therapy?",
        "evidence_markers": [
            "never recorded on academic transcripts or shared with department chairs"
        ],
        "expected_answer": "No. Psychological counseling sessions are strictly confidential and never shared with department chairs.",
        "answerability": "answerable",
        "failure_category": "semantic_retrieval_failure",
        "question_type": "paraphrase",
        "benchmark_category": "semantic_paraphrase",
    },
    # 3. keyword_mismatch
    {
        "question_text": "What eyewear specification is mandatory in the laser workshop?",
        "evidence_markers": ["ANSI Z87.1 rated polycarbonate eyewear"],
        "expected_answer": "ANSI Z87.1 rated polycarbonate eyewear is mandatory in Zone-B laser fabrication bays.",
        "answerability": "answerable",
        "failure_category": "keyword_mismatch",
        "question_type": "paraphrase",
        "benchmark_category": "keyword_mismatch",
    },
    {
        "question_text": "Which paperwork must be filed to challenge a semester mark?",
        "evidence_markers": ["Form GR-402"],
        "expected_answer": "Students must file Form GR-402 with the Registrar within 15 calendar days of grade publication.",
        "answerability": "answerable",
        "failure_category": "keyword_mismatch",
        "question_type": "paraphrase",
        "benchmark_category": "keyword_mismatch",
    },
    # 4. multi_part
    {
        "question_text": "What is the Eduroam password expiration period and how many active VPN devices are allowed?",
        "evidence_markers": ["180 calendar days", "capped at 2 active devices"],
        "expected_answer": "Eduroam passwords expire every 180 calendar days, and concurrent VPN sessions are capped at 2 active devices per user.",
        "answerability": "answerable",
        "failure_category": "multi_part_question",
        "question_type": "multi_part",
        "benchmark_category": "multi_part",
    },
    {
        "question_text": "What eyewear is required in Zone-B labs and within how many hours must near-miss incidents be logged?",
        "evidence_markers": ["ANSI Z87.1", "within 24 hours"],
        "expected_answer": "Researchers must wear ANSI Z87.1 rated polycarbonate eyewear, and near-miss incidents must be logged within 24 hours.",
        "answerability": "answerable",
        "failure_category": "multi_part_question",
        "question_type": "multi_part",
        "benchmark_category": "multi_part",
    },
    # 5. surrounding_context
    {
        "question_text": "Where must a student go in person for an emergency password reset and during what hours?",
        "evidence_markers": ["Central Computing Helpdesk on Ground Floor, Turing Block"],
        "expected_answer": "Students must visit the Central Computing Helpdesk on Ground Floor, Turing Block, between 8:30 AM and 6:00 PM with a photo ID.",
        "answerability": "answerable",
        "failure_category": "insufficient_context",
        "question_type": "context_dependent",
        "benchmark_category": "surrounding_context",
    },
    {
        "question_text": "What happens to a fume hood if its airflow velocity drops below 100 feet per minute?",
        "evidence_markers": ["below 100 feet per minute must be tagged out of service"],
        "expected_answer": "Any fume hood measuring below 100 feet per minute during its 90-day calibration must be tagged out of service.",
        "answerability": "answerable",
        "failure_category": "insufficient_context",
        "question_type": "context_dependent",
        "benchmark_category": "surrounding_context",
    },
    # 6. multi_chunk_distributed
    {
        "question_text": "What rules govern both AI tool disclosure in coursework and the sanctions for fabricated experimental data?",
        "evidence_markers": [
            "AI Tool Disclosure Appendix",
            "fabricated experimental data triggers an automatic failing",
        ],
        "expected_answer": "Generative AI use requires a signed AI Tool Disclosure Appendix, while fabricated experimental data triggers an automatic failing grade and two-semester probation.",
        "answerability": "answerable",
        "failure_category": "multi_part_question",
        "question_type": "multi_part",
        "benchmark_category": "multi_chunk_distributed",
    },
    {
        "question_text": "What vaccines are needed before registration and what documents are needed for out-of-network hospital claims?",
        "evidence_markers": [
            "MMR, Tdap, and Hepatitis-B",
            "itemized hospital invoices and discharge summaries",
        ],
        "expected_answer": "Students must upload MMR, Tdap, and Hepatitis-B records before registration, and out-of-network claims require itemized invoices and discharge summaries within 30 days.",
        "answerability": "answerable",
        "failure_category": "multi_part_question",
        "question_type": "multi_part",
        "benchmark_category": "multi_chunk_distributed",
    },
    # 7. unanswerable
    {
        "question_text": "What is the monthly parking permit fee for electric motorcycles on campus?",
        "evidence_markers": [],
        "expected_answer": None,
        "answerability": "unanswerable",
        "failure_category": "potentially_unavailable",
        "question_type": "unanswerable",
        "benchmark_category": "unanswerable",
    },
    {
        "question_text": "Which dental clinic on campus covers orthodontic braces for graduate students?",
        "evidence_markers": [],
        "expected_answer": None,
        "answerability": "unanswerable",
        "failure_category": "potentially_unavailable",
        "question_type": "unanswerable",
        "benchmark_category": "unanswerable",
    },
    # 8. difficult_retrieval
    {
        "question_text": "What is the policy code for the Departmental Robotics and Wet-Lab Safety Protocol and the voltage threshold for the buddy rule?",
        "evidence_markers": ["Code: LAB-SAF-09", "above 480 volts"],
        "expected_answer": "The policy code is LAB-SAF-09, and solo work above 480 volts is prohibited after 8:00 PM without a trained buddy.",
        "answerability": "answerable",
        "failure_category": "ranking_failure",
        "question_type": "multi_part",
        "benchmark_category": "difficult_retrieval",
    },
    {
        "question_text": "Which protocol ref covers Academic Integrity and how many working days does the panel take to review?",
        "evidence_markers": ["Ref: ACAD-INT-12", "10 working days"],
        "expected_answer": "Academic Integrity is covered under Ref: ACAD-INT-12, and the three-member Faculty Integrity Panel reviews cases within 10 working days.",
        "answerability": "answerable",
        "failure_category": "keyword_retrieval_failure",
        "question_type": "multi_part",
        "benchmark_category": "difficult_retrieval",
    },
]

# 16 Held-Out Test questions (disjoint from Validation, 2 per each of the 8 Phase 15 categories)
HELD_OUT_TEST_QUESTIONS: list[dict[str, object]] = [
    # 1. direct_factual
    {
        "question_text": "How many failed login attempts lock an IT account and for how long?",
        "evidence_markers": [
            "Five consecutive failed sign-in attempts",
            "30-minute temporary lockout",
        ],
        "expected_answer": "Five consecutive failed sign-in attempts trigger an automatic 30-minute temporary lockout.",
        "answerability": "answerable",
        "failure_category": "none",
        "question_type": "factual",
        "benchmark_category": "direct_factual",
    },
    {
        "question_text": "What are the operating hours of the Campus Wellness Clinic?",
        "evidence_markers": ["Monday through Saturday from 8:00 AM to 8:00 PM"],
        "expected_answer": "The Campus Wellness Clinic operates Monday through Saturday from 8:00 AM to 8:00 PM.",
        "answerability": "answerable",
        "failure_category": "none",
        "question_type": "factual",
        "benchmark_category": "direct_factual",
    },
    # 2. semantic_paraphrase
    {
        "question_text": "How should halogenated chemical liquids be stored for waste collection?",
        "evidence_markers": ["amber borosilicate carboys"],
        "expected_answer": "Halogenated organic solvents must be segregated into amber borosilicate carboys labeled with molarity and generation date.",
        "answerability": "answerable",
        "failure_category": "semantic_retrieval_failure",
        "question_type": "paraphrase",
        "benchmark_category": "semantic_paraphrase",
    },
    {
        "question_text": "Which second-factor login tools are accepted for university VPN access?",
        "evidence_markers": ["FIDO2 security keys or TOTP authenticator apps"],
        "expected_answer": "VPN sessions require two-factor verification via FIDO2 security keys or TOTP authenticator apps.",
        "answerability": "answerable",
        "failure_category": "semantic_retrieval_failure",
        "question_type": "paraphrase",
        "benchmark_category": "semantic_paraphrase",
    },
    # 3. keyword_mismatch
    {
        "question_text": "What penalty applies to an accidental minor referencing mistake for a first offense?",
        "evidence_markers": ["mandatory workshop remediation"],
        "expected_answer": "First-time minor attribution errors result in mandatory workshop remediation.",
        "answerability": "answerable",
        "failure_category": "keyword_mismatch",
        "question_type": "paraphrase",
        "benchmark_category": "keyword_mismatch",
    },
    {
        "question_text": "How many medical facilities support cashless treatment for students?",
        "evidence_markers": ["45 partner hospitals"],
        "expected_answer": "The Group Student Medical Plan provides a cashless network across 45 partner hospitals.",
        "answerability": "answerable",
        "failure_category": "keyword_mismatch",
        "question_type": "paraphrase",
        "benchmark_category": "keyword_mismatch",
    },
    # 4. multi_part
    {
        "question_text": "What VPN client software is required and what is the maximum concurrent device limit?",
        "evidence_markers": ["WireGuard Split-Tunnel VPN client", "capped at 2 active devices"],
        "expected_answer": "The WireGuard Split-Tunnel VPN client is required, and concurrent sessions are capped at 2 active devices per user.",
        "answerability": "answerable",
        "failure_category": "multi_part_question",
        "question_type": "multi_part",
        "benchmark_category": "multi_part",
    },
    {
        "question_text": "What safety certification is needed for Zone-B laser bays and how often are fume hoods calibrated?",
        "evidence_markers": ["Level-2 Safety Certification", "every 90 days"],
        "expected_answer": "Zone-B laser bays require Level-2 Safety Certification, and fume hoods undergo calibration every 90 days.",
        "answerability": "answerable",
        "failure_category": "multi_part_question",
        "question_type": "multi_part",
        "benchmark_category": "multi_part",
    },
    # 5. surrounding_context
    {
        "question_text": "What must accompany Form GR-402 when appealing a course grade and what is the deadline?",
        "evidence_markers": ["within 15 calendar days", "accompanied by graded exam scripts"],
        "expected_answer": "Form GR-402 must be filed within 15 calendar days of official grade publication accompanied by graded exam scripts.",
        "answerability": "answerable",
        "failure_category": "insufficient_context",
        "question_type": "context_dependent",
        "benchmark_category": "surrounding_context",
    },
    {
        "question_text": "Under what conditions is working with liquid nitrogen prohibited after 8:00 PM?",
        "evidence_markers": ["cryogenic liquid nitrogen is strictly prohibited after 8:00 PM"],
        "expected_answer": "Solo work with cryogenic liquid nitrogen is strictly prohibited after 8:00 PM; a second trained buddy must remain within visual range.",
        "answerability": "answerable",
        "failure_category": "insufficient_context",
        "question_type": "context_dependent",
        "benchmark_category": "surrounding_context",
    },
    # 6. multi_chunk_distributed
    {
        "question_text": "How do students authenticate to Eduroam and how do they reset a locked account at the helpdesk?",
        "evidence_markers": [
            "hardware-backed TLS client certificate",
            "Central Computing Helpdesk on Ground Floor",
        ],
        "expected_answer": "Students authenticate to Eduroam using their username and a hardware-backed TLS certificate, and emergency resets require a photo ID at the Central Computing Helpdesk.",
        "answerability": "answerable",
        "failure_category": "multi_part_question",
        "question_type": "multi_part",
        "benchmark_category": "multi_chunk_distributed",
    },
    {
        "question_text": "What is the Clinic's outpatient consultation copay and what is the deadline for out-of-network claims?",
        "evidence_markers": [
            "zero-copay primary care consultations",
            "within 30 calendar days of discharge",
        ],
        "expected_answer": "Outpatient consultations at the Campus Wellness Clinic have zero copay, and out-of-network claims must be submitted within 30 calendar days of discharge.",
        "answerability": "answerable",
        "failure_category": "multi_part_question",
        "question_type": "multi_part",
        "benchmark_category": "multi_chunk_distributed",
    },
    # 7. unanswerable
    {
        "question_text": "What is the annual subscription cost for the campus alumni gym membership?",
        "evidence_markers": [],
        "expected_answer": None,
        "answerability": "unanswerable",
        "failure_category": "potentially_unavailable",
        "question_type": "unanswerable",
        "benchmark_category": "unanswerable",
    },
    {
        "question_text": "How many days of paternity leave are granted to postdoctoral fellows?",
        "evidence_markers": [],
        "expected_answer": None,
        "answerability": "unanswerable",
        "failure_category": "potentially_unavailable",
        "question_type": "unanswerable",
        "benchmark_category": "unanswerable",
    },
    # 8. difficult_retrieval
    {
        "question_text": "Which document code governs IT network access and what is the minimum required citation style for theses?",
        "evidence_markers": ["IT-NET-2026", "IEEE or ACM citation format"],
        "expected_answer": "IT network access is governed by IT-NET-2026, and theses must use IEEE or ACM citation format.",
        "answerability": "answerable",
        "failure_category": "ranking_failure",
        "question_type": "multi_part",
        "benchmark_category": "difficult_retrieval",
    },
    {
        "question_text": "What is the health policy code and what protective coat must be worn in Zone-B chemical rooms?",
        "evidence_markers": ["HLTH-2026", "flame-resistant lab coats"],
        "expected_answer": "The health policy code is HLTH-2026, and researchers in Zone-B chemical rooms must wear flame-resistant lab coats.",
        "answerability": "answerable",
        "failure_category": "keyword_retrieval_failure",
        "question_type": "multi_part",
        "benchmark_category": "difficult_retrieval",
    },
]


def _resolve_chunk_ids(
    chunks_by_text: list[tuple[str, str]],
    markers: list[str],
) -> list[str]:
    """Match deterministic text markers to ingested chunk IDs."""
    matched: list[str] = []
    for marker in markers:
        found = [cid for cid, text in chunks_by_text if marker in text]
        if not found:
            raise RuntimeError(f"Marker {marker!r} did not match any ingested chunk.")
        for cid in found:
            if cid not in matched:
                matched.append(cid)
    return matched


def _seed_split(
    db: SessionLocal,  # type: ignore[valid-type]
    *,
    dataset_name: str,
    description: str,
    questions_spec: list[dict[str, object]],
    all_chunks: list[tuple[str, str]],
    datasets_dir: Path,
) -> str:
    """Create one dataset split and export its JSON snapshot."""
    ds = dataset_service.create_dataset(
        db=db,
        dataset_name=dataset_name,
        description=description,
    )
    snapshot_questions: list[dict[str, object]] = []
    for item in questions_spec:
        markers = [str(m) for m in item["evidence_markers"]]  # type: ignore[attr-defined]
        rel_ids = _resolve_chunk_ids(all_chunks, markers) if markers else []
        q = dataset_service.add_question(
            db=db,
            dataset_id=ds.id,
            question_text=str(item["question_text"]),
            relevant_chunk_ids=rel_ids,
            expected_answer=(
                str(item["expected_answer"]) if item["expected_answer"] is not None else None
            ),
            answerability=str(item["answerability"]),
            failure_category=str(item["failure_category"]),
            question_type=str(item["question_type"]),
            benchmark_category=str(item["benchmark_category"]),
        )
        snapshot_questions.append(
            {
                "question_id": q.id,
                "question_text": q.question_text,
                "relevant_chunk_ids": list(q.relevant_chunk_ids),
                "expected_answer": q.expected_answer,
                "answerability": q.answerability,
                "failure_category": q.failure_category,
                "question_type": q.question_type,
                "benchmark_category": q.benchmark_category,
            }
        )

    datasets_dir.mkdir(parents=True, exist_ok=True)
    snap_path = datasets_dir / f"{ds.id}.json"
    snap_path.write_text(
        json.dumps(
            {
                "dataset_id": ds.id,
                "dataset_name": ds.dataset_name,
                "description": ds.description,
                "questions": snapshot_questions,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Created '{ds.dataset_name}' ({ds.id}) with {len(snapshot_questions)} questions -> {snap_path}"
    )
    return ds.id


def main() -> None:
    """Seed multi-document corpus plus Validation and Held-Out Test datasets."""
    parser = argparse.ArgumentParser(
        description="Seed Phase 15 multi-document corpus and Validation/Test dataset splits."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Remove existing Phase 15 corpus docs and Validation/Test datasets before re-seeding.",
    )
    args = parser.parse_args()

    settings = get_settings()
    settings.ensure_directories()
    init_db()

    corpus_dir = Path(settings.datasets_directory) / "agentic_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    files: list[tuple[str, bytes]] = []
    for fname, body in AGENTIC_CORPUS_DOCS.items():
        (corpus_dir / fname).write_text(body, encoding="utf-8")
        files.append((fname, body.encode("utf-8")))

    embedder = EmbeddingService(model_name=settings.embedding_model)
    vector_store = VectorStore(
        persist_directory=settings.vector_database_path,
        collection_name=settings.chroma_collection_name,
    )

    with SessionLocal() as db:
        for ds_name in (VALIDATION_DATASET_NAME, TEST_DATASET_NAME):
            existing = db.scalars(select(Dataset).where(Dataset.dataset_name == ds_name)).first()
            if existing is not None:
                if not args.reset:
                    print(
                        f"Dataset '{ds_name}' already exists ({existing.id}). Pass --reset to recreate."
                    )
                    return
                for aexp in db.scalars(
                    select(AgenticExperiment).where(AgenticExperiment.dataset_id == existing.id)
                ).all():
                    db.delete(aexp)
                for exp in db.scalars(
                    select(Experiment).where(Experiment.dataset_id == existing.id)
                ).all():
                    db.delete(exp)
                db.flush()
                db.delete(existing)
                db.commit()

        existing_docs = list(
            db.scalars(
                select(Document).where(Document.document_name.in_(list(AGENTIC_CORPUS_DOCS.keys())))
            ).all()
        )
        if args.reset:
            for doc in existing_docs:
                document_service.delete_document(
                    db=db,
                    document_id=doc.id,
                    settings=settings,
                    vector_store=vector_store,
                )
            existing_docs = []

        all_chunks: list[tuple[str, str]] = []
        if existing_docs:
            for doc in existing_docs:
                _, doc_chunks = document_service.get_document_chunks(db, doc.id)
                all_chunks.extend((c.id, c.text) for c in doc_chunks)
        else:
            for fname, fbytes in files:
                doc = document_service.ingest_document(
                    db=db,
                    filename=fname,
                    file_bytes=fbytes,
                    settings=settings,
                    embedding_service=embedder,
                    vector_store=vector_store,
                )
                _, doc_chunks = document_service.get_document_chunks(db, doc.id)
                all_chunks.extend((c.id, c.text) for c in doc_chunks)

        _seed_split(
            db,
            dataset_name=VALIDATION_DATASET_NAME,
            description=(
                "Phase 15 Validation Split (16 questions across all 8 categories) "
                "used exclusively for threshold and policy tuning."
            ),
            questions_spec=VALIDATION_QUESTIONS,
            all_chunks=all_chunks,
            datasets_dir=Path(settings.datasets_directory),
        )
        _seed_split(
            db,
            dataset_name=TEST_DATASET_NAME,
            description=(
                "Phase 15 Held-Out Test Split (16 disjoint questions across all 8 categories) "
                "never used for tuning."
            ),
            questions_spec=HELD_OUT_TEST_QUESTIONS,
            all_chunks=all_chunks,
            datasets_dir=Path(settings.datasets_directory),
        )


if __name__ == "__main__":
    main()
