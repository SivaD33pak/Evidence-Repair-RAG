"""Phase 15 unit and API tests for agentic metrics, ablations 1-5, and experiment routes."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.api.dependencies import (
    get_bm25_service,
    get_embedding_service,
    get_reranking_service,
    get_vector_store,
)
from backend.app.config import Settings, get_settings
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models.workflow import Workflow
from backend.app.schemas.agentic import AgenticAnswerRequest
from backend.app.schemas.generation import SourceCitation
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.agentic_metrics import (
    classify_benchmark_category,
    compute_answer_completeness,
    compute_answer_correctness,
    compute_appropriate_abstention,
    compute_citation_correctness,
    compute_distribution_stats,
    compute_faithfulness,
    compute_retrieval_snapshot,
)
from backend.app.services.agentic_orchestrator import AgenticOrchestrator
from backend.app.services.bm25_service import BM25Service
from backend.app.services.budget_controller import BudgetController
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.evidence_inspector import EvidenceInspector
from backend.app.services.evidence_verifier import EvidenceVerifier
from backend.app.services.failure_diagnoser import FailureDiagnoser
from backend.app.services.generation_service import GenerationService
from backend.app.services.repair_executor import RepairExecutor
from backend.app.services.repair_planner import RepairPlanner
from backend.app.services.reranking_service import RerankingService
from backend.app.services.retrieval_service import (
    BM25Retriever,
    HybridRetriever,
    RetrievalService,
    RRFHybridRetriever,
    VectorRetriever,
)
from backend.app.services.vector_store import VectorStore


def _chunk(cid: str, text: str, rank: int = 1) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=cid,
        document_id="doc_1",
        document_name="policy.txt",
        chunk_index=rank - 1,
        page_number=1,
        text=text,
        rank=rank,
        score=0.9 / rank,
        score_type="cosine_similarity",
    )


def test_agentic_metrics_manual_calculations_and_edge_cases() -> None:
    """Verify answer correctness, faithfulness, citations, abstention, and distribution stats."""
    c1 = _chunk("c1", "Minimum cumulative CGPA is 7.0 and attendance is 85 percent.", rank=1)
    c2 = _chunk("c2", "Overdue library fine is 5 INR per day.", rank=2)

    snap = compute_retrieval_snapshot([c1, c2], ["c1", "c3"], k=2)
    assert snap["precision_at_k"] == pytest.approx(0.5)
    assert snap["recall_at_k"] == pytest.approx(0.5)
    assert snap["reciprocal_rank"] == pytest.approx(1.0)
    assert snap["hit_at_k"] == pytest.approx(1.0)
    assert snap["evidence_coverage"] == pytest.approx(0.5)

    unlabeled = compute_retrieval_snapshot([c1], [], k=2)
    assert unlabeled["recall_at_k"] is None
    assert unlabeled["evidence_coverage"] is None

    corr = compute_answer_correctness(
        "Minimum CGPA is 7.0 with 85 percent attendance.",
        "A minimum cumulative CGPA of 7.0 and 85 percent attendance.",
        abstained=False,
    )
    assert corr is not None and corr > 0.7
    assert compute_answer_correctness("anything", "expected", abstained=True) is None

    comp = compute_answer_completeness(
        "Minimum CGPA is 7.0.",
        "Minimum CGPA is 7.0 and 85 percent attendance.",
        abstained=False,
    )
    assert comp is not None and 0.0 < comp < 1.0

    faith = compute_faithfulness(
        "Minimum cumulative CGPA is 7.0 and attendance is 85 percent.",
        [c1],
        abstained=False,
    )
    assert faith == pytest.approx(1.0)

    cit = SourceCitation(
        chunk_id="c1",
        document_id="doc_1",
        document_name="policy.txt",
        page_number=1,
        chunk_index=0,
        citation_text="Source: policy.txt, page 1, chunk c1",
    )
    assert compute_citation_correctness(
        [cit], [c1], "Minimum CGPA is 7.0.", abstained=False
    ) == pytest.approx(1.0)

    assert compute_appropriate_abstention(answerability="unanswerable", abstained=True) == (
        1.0,
        "correct_abstention",
    )
    assert compute_appropriate_abstention(answerability="unanswerable", abstained=False) == (
        0.0,
        "false_answer_on_unanswerable",
    )

    stats = compute_distribution_stats([10.0, 20.0, 30.0, 40.0])
    assert stats["n"] == 4
    assert stats["mean"] == pytest.approx(25.0)
    assert stats["median"] == pytest.approx(25.0)

    assert (
        classify_benchmark_category(
            benchmark_category=None,
            question_type="paraphrase",
            failure_category="keyword_mismatch",
            answerability="answerable",
            relevant_chunk_count=1,
        )
        == "keyword_mismatch"
    )


class _DummyEmbedder:
    def get_sentence_embedding_dimension(self) -> int:
        return 4

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            vecs.append(
                [
                    1.0 if "cgpa" in low or "placement" in low else 0.05,
                    1.0 if "library" in low or "books" in low else 0.05,
                    1.0 if "hostel" in low else 0.05,
                    0.1,
                ]
            )
        return vecs


class _DummyReranker:
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [2.0 if "cgpa" in p.lower() else -2.0 for _q, p in pairs]


@pytest.fixture()
def phase15_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Isolated TestClient with temp SQLite, ChromaDB, and deterministic models."""
    cfg = Settings(
        database_url=f"sqlite:///{tmp_path / 'p15.db'}",
        upload_directory=str(tmp_path / "uploads"),
        datasets_directory=str(tmp_path / "datasets"),
        experiments_directory=str(tmp_path / "experiments"),
        vector_database_path=str(tmp_path / "chroma"),
        chroma_collection_name="test_p15_col",
        chunk_size=180,
        chunk_overlap=20,
        default_top_k=2,
    )
    cfg.ensure_directories()
    engine = create_engine(cfg.database_url, connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    embedder = EmbeddingService(model_name="test-emb", model=_DummyEmbedder())
    vstore = VectorStore(
        persist_directory=tmp_path / "chroma",
        collection_name=cfg.chroma_collection_name,
    )
    reranker = RerankingService(
        model_name="test-rerank",
        model=_DummyReranker(),
        default_top_k=cfg.final_top_k,
        max_candidates=cfg.rerank_candidates,
    )
    bm25 = BM25Service()

    def _get_db() -> Generator[Session, None, None]:
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _get_db
    app.dependency_overrides[get_settings] = lambda: cfg
    app.dependency_overrides[get_embedding_service] = lambda: embedder
    app.dependency_overrides[get_vector_store] = lambda: vstore
    app.dependency_overrides[get_bm25_service] = lambda: bm25
    app.dependency_overrides[get_reranking_service] = lambda: reranker

    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _seed_test_corpus_and_dataset(client: TestClient) -> str:
    doc1 = (
        b"Campus Placement Eligibility Policy.\n"
        b"Students must hold a minimum cumulative CGPA of 7.0 with zero backlogs "
        b"and 85 percent workshop attendance."
    )
    doc2 = (
        b"Central Library Guidelines.\n"
        b"Undergraduate students may borrow up to 5 physical books for 14 days."
    )
    r1 = client.post("/documents/upload", files={"file": ("placement.txt", doc1, "text/plain")})
    r2 = client.post("/documents/upload", files={"file": ("library.txt", doc2, "text/plain")})
    assert r1.status_code == 201 and r2.status_code == 201
    c1 = client.get(f"/documents/{r1.json()['document_id']}/chunks").json()["chunks"][0]["chunk_id"]
    c2 = client.get(f"/documents/{r2.json()['document_id']}/chunks").json()["chunks"][0]["chunk_id"]

    ds = client.post("/datasets", json={"dataset_name": "P15 API Eval"}).json()
    ds_id = ds["dataset_id"]

    q1 = client.post(
        f"/datasets/{ds_id}/questions",
        json={
            "question_text": "What is the minimum CGPA and workshop attendance?",
            "relevant_chunk_ids": [c1],
            "expected_answer": "Minimum CGPA is 7.0 and 85 percent workshop attendance.",
            "answerability": "answerable",
            "failure_category": "none",
            "question_type": "factual",
            "benchmark_category": "direct_factual",
        },
    )
    q2 = client.post(
        f"/datasets/{ds_id}/questions",
        json={
            "question_text": "How many books can undergraduates borrow and what is the CGPA rule?",
            "relevant_chunk_ids": [c1, c2],
            "expected_answer": "Up to 5 physical books and minimum CGPA of 7.0.",
            "answerability": "answerable",
            "failure_category": "multi_part_question",
            "question_type": "multi_part",
            "benchmark_category": "multi_chunk_distributed",
        },
    )
    q3 = client.post(
        f"/datasets/{ds_id}/questions",
        json={
            "question_text": "What is the campus airport shuttle fare?",
            "relevant_chunk_ids": [],
            "expected_answer": None,
            "answerability": "unanswerable",
            "failure_category": "potentially_unavailable",
            "question_type": "unanswerable",
            "benchmark_category": "unanswerable",
        },
    )
    assert q1.status_code == 201 and q2.status_code == 201 and q3.status_code == 201
    return str(ds_id)


def test_agentic_experiments_systems_ablations_compare_and_grades(
    phase15_client: TestClient,
) -> None:
    """Verify Fixed, Always-On, Evidence-Repair, Ablation 1, compare, and human grading."""
    ds_id = _seed_test_corpus_and_dataset(phase15_client)

    run_ids: list[str] = []
    for sys_type in (
        "fixed_rag",
        "always_on_iterative",
        "evidence_repair",
        "ablation_no_inspector",
    ):
        resp = phase15_client.post(
            "/experiments/agentic/run",
            json={
                "dataset_id": ds_id,
                "system_type": sys_type,
                "split_name": "held_out_test",
                "retrieval_strategy": "hybrid",
                "top_k": 2,
            },
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        run_ids.append(body["experiment_id"])
        assert body["system_type"] == sys_type
        assert body["aggregate_metrics"]["question_count"] == 3
        assert len(body["question_results"]) == 3

    listed = phase15_client.get("/experiments/agentic")
    assert listed.status_code == 200
    assert listed.json()["total"] == 4

    detail = phase15_client.get(f"/experiments/agentic/{run_ids[2]}")
    assert detail.status_code == 200
    d_body = detail.json()
    assert d_body["question_results"][0]["workflow_id"] is not None

    # Submit human grades
    target_qid = d_body["question_results"][0]["question_id"]
    graded = phase15_client.post(
        f"/experiments/agentic/{run_ids[2]}/grades",
        json={
            "reviewer": "test_reviewer",
            "grades": [
                {
                    "question_id": target_qid,
                    "correctness": 0.9,
                    "faithfulness": 1.0,
                    "completeness": 0.85,
                    "notes": "Accurate and grounded.",
                }
            ],
        },
    )
    assert graded.status_code == 200
    assert graded.json()["question_results"][0]["human_grades"]["correctness"] == 0.9

    # Paired comparison
    comp = phase15_client.get(
        "/experiments/agentic/compare",
        params=[("ids", run_ids[0]), ("ids", run_ids[2]), ("baseline_id", run_ids[0])],
    )
    assert comp.status_code == 200
    c_body = comp.json()
    assert len(c_body["paired_comparisons"]) == 1
    assert c_body["paired_comparisons"][0]["shared_question_count"] == 3

    # Mode A /experiments untouched
    mode_a = phase15_client.get("/experiments")
    assert mode_a.status_code == 200
    assert mode_a.json()["total"] == 0


def test_ablation_modes_genuinely_bypass_target_components(tmp_path: Path) -> None:
    """Verify Ablations 1-5 genuinely skip their target component without silent fallback."""
    cfg = Settings(
        database_url=f"sqlite:///{tmp_path / 'ab.db'}",
        upload_directory=str(tmp_path / "uploads"),
        datasets_directory=str(tmp_path / "datasets"),
        experiments_directory=str(tmp_path / "experiments"),
        vector_database_path=str(tmp_path / "chroma"),
        chroma_collection_name="test_ab_col",
        max_repair_attempts=1,
    )
    cfg.ensure_directories()
    engine = create_engine(cfg.database_url, connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    embedder = EmbeddingService(model_name="test-emb", model=_DummyEmbedder())
    vstore = VectorStore(
        persist_directory=tmp_path / "chroma", collection_name=cfg.chroma_collection_name
    )
    bm25 = BM25Service()
    vec_ret = VectorRetriever(embedding_service=embedder, vector_store=vstore)
    bm25_ret = BM25Retriever(bm25_service=bm25)
    ret_svc = RetrievalService(
        retrievers={
            "vector": vec_ret,
            "bm25": bm25_ret,
            "hybrid": HybridRetriever(vector_retriever=vec_ret, bm25_retriever=bm25_ret),
            "rrf": RRFHybridRetriever(vector_retriever=vec_ret, bm25_retriever=bm25_ret),
        }
    )
    gen_svc = GenerationService(retrieval_service=ret_svc)

    with SessionLocal() as db:
        inspector = EvidenceInspector(inspection_mode="heuristic")
        diagnoser = FailureDiagnoser(diagnosis_mode="rule_based")
        planner = RepairPlanner(planner_mode="rule_based")
        executor = RepairExecutor(retrieval_service=ret_svc, db=db, settings=cfg)
        verifier = EvidenceVerifier(settings=cfg, evidence_inspector=inspector)

        for ab_mode, expected_step, expected_status in (
            ("no_inspector", "inspect_evidence", "skipped_ablation"),
            ("no_diagnoser", "diagnose_failure", "skipped_ablation"),
            ("no_planner", "plan_repair", "skipped_ablation"),
        ):
            orch = AgenticOrchestrator(
                retrieval_service=ret_svc,
                generation_service=gen_svc,
                evidence_inspector=inspector,
                failure_diagnoser=diagnoser,
                repair_planner=planner,
                repair_executor=executor,
                evidence_verifier=verifier,
                db=db,
                settings=cfg,
                ablation_mode=ab_mode,  # type: ignore[arg-type]
            )
            resp = orch.run_workflow(
                AgenticAnswerRequest(
                    query="What is the minimum CGPA?",
                    retrieval_strategy="hybrid",
                    top_k=2,
                )
            )
            trace = db.get(Workflow, resp.workflow_id)
            assert trace is not None
            step_statuses = {s.step_name: s.status for s in trace.steps}
            assert step_statuses.get(expected_step) == expected_status

        # Ablation 4: no_verifier uses blind passthrough
        orch_no_ver = AgenticOrchestrator(
            retrieval_service=ret_svc,
            generation_service=gen_svc,
            evidence_inspector=inspector,
            failure_diagnoser=diagnoser,
            repair_planner=planner,
            repair_executor=executor,
            evidence_verifier=verifier,
            db=db,
            settings=cfg,
            ablation_mode="no_verifier",
        )
        r_ver = orch_no_ver.run_workflow(
            AgenticAnswerRequest(
                query="What is the minimum CGPA?", retrieval_strategy="hybrid", top_k=2
            )
        )
        assert r_ver.verification_results
        assert r_ver.verification_results[0].dimension_breakdown == {"ablation": "no_verifier"}

        # Ablation 5: no_budget allows > max_repair_attempts (1) without budget_exhausted
        orch_no_bud = AgenticOrchestrator(
            retrieval_service=ret_svc,
            generation_service=gen_svc,
            evidence_inspector=inspector,
            failure_diagnoser=diagnoser,
            repair_planner=RepairPlanner(
                planner_mode="rule_based",
                budget_controller=BudgetController(settings=cfg, enabled=False),
            ),
            repair_executor=executor,
            evidence_verifier=verifier,
            budget_controller=BudgetController(settings=cfg, enabled=False),
            db=db,
            settings=cfg,
            ablation_mode="no_budget",
        )
        r_bud = orch_no_bud.run_workflow(
            AgenticAnswerRequest(
                query="What is the minimum CGPA?", retrieval_strategy="hybrid", top_k=2
            )
        )
        assert r_bud.stop_reason != "budget_exhausted"
        assert r_bud.stop_reason != "max_repair_attempts_reached"

    engine.dispose()
