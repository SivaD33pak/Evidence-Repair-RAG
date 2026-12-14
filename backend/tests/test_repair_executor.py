"""Unit tests for Phase 11 Targeted Repair Executor (all 7 actions + broader_retrieval)."""

import json
from pathlib import Path

import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.config import Settings
from backend.app.database import Base
from backend.app.models.chunk import Chunk
from backend.app.models.document import Document
from backend.app.schemas.diagnosis import RepairActionType
from backend.app.schemas.repair import RepairPlan
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.bm25_service import BM25Service
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.repair_executor import RepairExecutor
from backend.app.services.reranking_service import RerankingService
from backend.app.services.retrieval_service import (
    BM25Retriever,
    HybridRetriever,
    RetrievalService,
    RRFHybridRetriever,
    VectorRetriever,
)
from backend.app.services.vector_store import VectorStore


class _StubEmbedder:
    """Deterministic lightweight embedding model for executor unit tests."""

    def get_sentence_embedding_dimension(self) -> int:
        return 4

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vectors.append(
                [
                    1.0 if ("stipend" in lowered or "scholarship" in lowered) else 0.05,
                    1.0 if ("attendance" in lowered or "cgpa" in lowered) else 0.05,
                    1.0 if "library" in lowered else 0.05,
                    0.1,
                ]
            )
        return vectors


class _StubReranker:
    """Deterministic CrossEncoder stand-in boosting CGPA/stipend chunks."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for _q, passage in pairs:
            lowered = passage.lower()
            if "stipend" in lowered or "cgpa" in lowered:
                scores.append(5.0)
            elif "attendance" in lowered:
                scores.append(2.5)
            else:
                scores.append(-2.0)
        return scores


def _build_test_retrieval(tmp_path: Path) -> tuple[RetrievalService, Session]:
    """Create isolated SQLite + Chroma + BM25 + Reranker environment with 2 documents."""
    db_path = tmp_path / "executor_test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = session_factory()

    doc1 = Document(
        id="doc_1",
        document_name="policy.txt",
        file_type="txt",
        file_path=str(tmp_path / "policy.txt"),
        file_size_bytes=500,
        chunk_count=4,
    )
    doc2 = Document(
        id="doc_2",
        document_name="other.txt",
        file_type="txt",
        file_path=str(tmp_path / "other.txt"),
        file_size_bytes=200,
        chunk_count=2,
    )
    chunks = [
        Chunk(
            id="doc_1_chunk_0",
            document_id="doc_1",
            document_name="policy.txt",
            chunk_index=0,
            page_number=1,
            text="General campus rules apply to all enrolled students.",
        ),
        Chunk(
            id="doc_1_chunk_1",
            document_id="doc_1",
            document_name="policy.txt",
            chunk_index=1,
            page_number=2,
            text="Scholarship stipend is disbursed in two equal semester installments.",
        ),
        Chunk(
            id="doc_1_chunk_2",
            document_id="doc_1",
            document_name="policy.txt",
            chunk_index=2,
            page_number=2,
            text="To retain the stipend, students must maintain 7.5 CGPA and 80% attendance.",
        ),
        Chunk(
            id="doc_1_chunk_3",
            document_id="doc_1",
            document_name="policy.txt",
            chunk_index=3,
            page_number=3,
            text="Library borrowing allows up to five textbooks for fourteen days.",
        ),
        Chunk(
            id="doc_2_chunk_0",
            document_id="doc_2",
            document_name="other.txt",
            chunk_index=0,
            page_number=1,
            text="Unrelated cafeteria menu schedule for Friday.",
        ),
        Chunk(
            id="doc_2_chunk_1",
            document_id="doc_2",
            document_name="other.txt",
            chunk_index=1,
            page_number=1,
            text="Unrelated parking permit renewal form.",
        ),
    ]
    db.add_all([doc1, doc2, *chunks])
    db.commit()

    embedder = EmbeddingService(model_name="stub-embedder", model=_StubEmbedder())  # type: ignore[arg-type]
    vector_store = VectorStore(
        persist_directory=tmp_path / "chroma",
        collection_name="test_repair_executor",
    )

    class _ChunkAdapter:
        def __init__(self, row: Chunk) -> None:
            self.chunk_id = row.id
            self.document_id = row.document_id
            self.document_name = row.document_name
            self.chunk_index = row.chunk_index
            self.page_number = row.page_number
            self.text = row.text

    adapted = [_ChunkAdapter(c) for c in chunks]
    embeddings = embedder.embed_documents([c.text for c in chunks])
    vector_store.add_chunks(adapted, embeddings)

    bm25 = BM25Service()
    bm25.build_bm25_index(chunks)

    vector_ret = VectorRetriever(embedding_service=embedder, vector_store=vector_store)
    bm25_ret = BM25Retriever(bm25_service=bm25)
    hybrid_ret = HybridRetriever(vector_retriever=vector_ret, bm25_retriever=bm25_ret)
    rrf_ret = RRFHybridRetriever(vector_retriever=vector_ret, bm25_retriever=bm25_ret)
    reranker = RerankingService(
        model_name="stub-reranker",
        model=_StubReranker(),
        default_top_k=3,
        max_candidates=10,
    )
    service = RetrievalService(
        retrievers={
            "vector": vector_ret,
            "bm25": bm25_ret,
            "hybrid": hybrid_ret,
            "rrf": rrf_ret,
        },
        reranking_service=reranker,
    )
    return service, db


def _plan(action: RepairActionType, **params: object) -> RepairPlan:
    return RepairPlan(
        selected_action=action,
        action_parameters=dict(params),
        reason=f"Test {action.value}",
        expected_improvement="Test improvement",
        estimated_cost=1.0,
    )


def test_execute_query_rewriting_mocked_and_failure(tmp_path: Path) -> None:
    """Query rewriting enforces bounds, preserves original query, and fails cleanly offline."""
    retrieval_service, db = _build_test_retrieval(tmp_path)
    try:
        def _rewrite_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "primary_rewrite": "scholarship stipend semester disbursement",
                                "alternatives": ["student stipend payment", "extra ignored alt"],
                                "rationale": "Match corpus term stipend.",
                            }
                        )
                    }
                },
            )

        settings = Settings(repair_max_query_chars=45, repair_max_rewrite_alternatives=1)
        executor = RepairExecutor(
            retrieval_service=retrieval_service,
            db=db,
            settings=settings,
            http_client=httpx.Client(transport=httpx.MockTransport(_rewrite_handler)),
        )
        res = executor.execute_repair(
            query="How is financial remuneration paid?",
            repair_plan=_plan(RepairActionType.QUERY_REWRITING),
            workflow_state={"strategy": "bm25", "top_k": 3},
        )
        assert res.success is True
        assert len(res.query_used) <= 45
        assert len(res.subqueries) <= 1
        assert res.ranking_and_score_info["original_query"] == "How is financial remuneration paid?"
        assert any(c.chunk_id == "doc_1_chunk_1" for c in res.retrieved_chunks)

        # Offline / connection failure returns success=False without fabricating rewrites.
        offline_exec = RepairExecutor(
            retrieval_service=retrieval_service,
            db=db,
            settings=settings,
            http_client=httpx.Client(
                transport=httpx.MockTransport(
                    lambda _r: (_ for _ in ()).throw(httpx.ConnectError("down"))
                )
            ),
        )
        fail_res = offline_exec.execute_repair(
            query="How is financial remuneration paid?",
            repair_plan=_plan(RepairActionType.QUERY_REWRITING),
        )
        assert fail_res.success is False
        assert fail_res.error_message is not None
    finally:
        db.close()


def test_execute_query_expansion_preserves_original_and_bounds_terms(tmp_path: Path) -> None:
    """Query expansion keeps original query intact and appends bounded non-duplicate terms."""
    retrieval_service, db = _build_test_retrieval(tmp_path)
    try:
        settings = Settings(repair_max_expansion_terms=2, repair_max_query_chars=120)
        executor = RepairExecutor(retrieval_service=retrieval_service, db=db, settings=settings)
        res = executor.execute_repair(
            query="What is the scholarship rule?",
            repair_plan=_plan(
                RepairActionType.QUERY_EXPANSION,
                expansion_terms=["stipend", "rule", "cgpa", "attendance"],
            ),
            workflow_state={"strategy": "bm25", "top_k": 3},
        )
        assert res.success is True
        assert res.query_used.startswith("What is the scholarship rule?")
        assert res.expanded_terms == ["stipend", "cgpa"]
        assert len(res.query_used) <= 120
        assert any(c.chunk_id == "doc_1_chunk_1" for c in res.retrieved_chunks)
    finally:
        db.close()


def test_execute_strategy_switch_reuses_rrf_and_preserves_comparison(tmp_path: Path) -> None:
    """Strategy switch reuses RetrievalService(rrf) and preserves hybrid + RRF fields."""
    retrieval_service, db = _build_test_retrieval(tmp_path)
    try:
        executor = RepairExecutor(retrieval_service=retrieval_service, db=db)
        hybrid_chunks = retrieval_service.search(
            query="stipend attendance", strategy="hybrid", top_k=3
        )

        res = executor.execute_repair(
            query="stipend attendance",
            repair_plan=_plan(
                RepairActionType.STRATEGY_SWITCH,
                previous_strategy="hybrid",
                target_strategy="rrf",
            ),
            workflow_state={"previous_chunks": hybrid_chunks, "strategy": "hybrid", "top_k": 3},
        )
        assert res.success is True
        assert res.ranking_and_score_info["target_strategy"] == "rrf"
        assert "fusion_comparison" in res.ranking_and_score_info
        top = res.retrieved_chunks[0]
        assert top.score_type == "rrf"
        assert top.rrf_score is not None
        assert top.vector_rank is not None or top.bm25_rank is not None
        assert top.weighted_hybrid_score is not None
    finally:
        db.close()


def test_execute_candidate_pool_expansion_and_reranking(tmp_path: Path) -> None:
    """Candidate pool expansion caps top_k; reranking preserves original_rank and scores."""
    retrieval_service, db = _build_test_retrieval(tmp_path)
    try:
        settings = Settings(repair_max_expanded_top_k=5)
        executor = RepairExecutor(retrieval_service=retrieval_service, db=db, settings=settings)

        exp_res = executor.execute_repair(
            query="stipend",
            repair_plan=_plan(RepairActionType.CANDIDATE_POOL_EXPANSION, expanded_top_k=20),
            workflow_state={"strategy": "hybrid", "top_k": 2},
        )
        assert exp_res.success is True
        assert exp_res.ranking_and_score_info["expanded_top_k"] == 5
        assert len(exp_res.retrieved_chunks) <= 5
        assert len({c.chunk_id for c in exp_res.retrieved_chunks}) == len(exp_res.retrieved_chunks)

        candidates = retrieval_service.search(query="stipend cgpa", strategy="vector", top_k=4)
        rerank_res = executor.execute_repair(
            query="stipend cgpa",
            repair_plan=_plan(RepairActionType.RERANKING),
            workflow_state={"previous_chunks": candidates, "top_k": 3},
        )
        assert rerank_res.success is True
        assert all(c.reranked is True for c in rerank_res.retrieved_chunks)
        assert all(c.original_rank is not None for c in rerank_res.retrieved_chunks)
        assert all(c.reranker_score is not None for c in rerank_res.retrieved_chunks)
    finally:
        db.close()


def test_execute_adjacent_chunk_retrieval_same_document_only(tmp_path: Path) -> None:
    """Adjacent chunk retrieval pulls same-document neighbors only and preserves page_number."""
    retrieval_service, db = _build_test_retrieval(tmp_path)
    try:
        settings = Settings(repair_adjacent_window=1, repair_max_adjacent_chunks=5)
        executor = RepairExecutor(retrieval_service=retrieval_service, db=db, settings=settings)
        anchor = RetrievalResult(
            chunk_id="doc_1_chunk_1",
            document_id="doc_1",
            document_name="policy.txt",
            chunk_index=1,
            page_number=2,
            text="Scholarship stipend is disbursed in two equal semester installments.",
            rank=1,
            score=0.88,
            score_type="cosine_similarity",
        )
        res = executor.execute_repair(
            query="What are the stipend rules?",
            repair_plan=_plan(RepairActionType.ADJACENT_CHUNK_RETRIEVAL, window=1),
            workflow_state={"previous_chunks": [anchor]},
        )
        assert res.success is True
        assert set(res.added_chunk_ids) == {"doc_1_chunk_0", "doc_1_chunk_2"}
        # Must NEVER pull chunks from doc_2 even though doc_2 has chunk_index=0 and 1.
        assert all(c.document_id == "doc_1" for c in res.retrieved_chunks)
        page_by_id = {c.chunk_id: c.page_number for c in res.retrieved_chunks}
        assert page_by_id["doc_1_chunk_0"] == 1
        assert page_by_id["doc_1_chunk_2"] == 2
    finally:
        db.close()


def test_execute_query_decomposition_llm_and_deterministic_fallback(tmp_path: Path) -> None:
    """Query decomposition bounds subquestions, maps chunks, and falls back deterministically."""
    retrieval_service, db = _build_test_retrieval(tmp_path)
    try:
        settings = Settings(max_subquestions=2, repair_max_subquestion_chars=80)

        def _decomp_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "subquestions": [
                                    "What is the scholarship stipend?",
                                    "What is the scholarship stipend?",
                                    "Completely unrelated banana recipe?",
                                    "What are the library borrowing rules?",
                                    "Third valid subquestion over cap?",
                                ]
                            }
                        )
                    }
                },
            )

        executor = RepairExecutor(
            retrieval_service=retrieval_service,
            db=db,
            settings=settings,
            http_client=httpx.Client(transport=httpx.MockTransport(_decomp_handler)),
        )
        res = executor.execute_repair(
            query="What is the scholarship stipend and what are the library borrowing rules?",
            repair_plan=_plan(RepairActionType.QUERY_DECOMPOSITION),
            workflow_state={"strategy": "bm25", "top_k": 2},
        )
        assert res.success is True
        assert len(res.subqueries) == 2
        assert all(len(sq) <= 80 for sq in res.subqueries)
        assert set(res.subquery_chunk_map.keys()) == set(res.subqueries)
        assert res.fallback_used is False

        # Fallback when Ollama fails
        fb_executor = RepairExecutor(
            retrieval_service=retrieval_service,
            db=db,
            settings=settings,
            http_client=httpx.Client(
                transport=httpx.MockTransport(
                    lambda _r: (_ for _ in ()).throw(httpx.ConnectError("down"))
                )
            ),
        )
        fb_res = fb_executor.execute_repair(
            query="What is the scholarship stipend and what are the library borrowing rules?",
            repair_plan=_plan(RepairActionType.QUERY_DECOMPOSITION),
            workflow_state={"strategy": "bm25", "top_k": 2},
        )
        assert fb_res.success is True
        assert fb_res.fallback_used is True
        assert len(fb_res.subqueries) == 2
    finally:
        db.close()


def test_execute_broader_retrieval(tmp_path: Path) -> None:
    """Broader retrieval expands top_k and widens single-modality queries to RRF."""
    retrieval_service, db = _build_test_retrieval(tmp_path)
    try:
        executor = RepairExecutor(retrieval_service=retrieval_service, db=db)
        res = executor.execute_repair(
            query="stipend library",
            repair_plan=_plan(RepairActionType.BROADER_RETRIEVAL, expanded_top_k=6),
            workflow_state={"strategy": "vector", "top_k": 2},
        )
        assert res.success is True
        assert res.ranking_and_score_info["target_strategy"] == "rrf"
        assert len(res.retrieved_chunks) >= 2
    finally:
        db.close()


def test_execute_repair_honors_workflow_reranked_and_records_tokens(tmp_path: Path) -> None:
    """RepairExecutor honors WorkflowState.reranked=True, counts reranks, and extracts tokens."""
    retrieval_service, db = _build_test_retrieval(tmp_path)
    try:
        def _rewrite_with_tokens(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "llama3.2",
                    "prompt_eval_count": 88,
                    "eval_count": 19,
                    "message": {
                        "content": json.dumps(
                            {
                                "primary_rewrite": "scholarship stipend CGPA",
                                "alternatives": [],
                                "rationale": "Match indexed terms.",
                            }
                        )
                    },
                },
            )

        executor = RepairExecutor(
            retrieval_service=retrieval_service,
            db=db,
            http_client=httpx.Client(transport=httpx.MockTransport(_rewrite_with_tokens)),
        )
        res = executor.execute_repair(
            query="financial allowance",
            repair_plan=_plan(RepairActionType.QUERY_REWRITING),
            workflow_state={"current_strategy": "hybrid", "top_k": 2, "reranked": True},
        )
        assert res.success is True
        assert res.retrieved_chunks[0].reranked is True
        assert res.usage_counts["reranking_calls"] == 1
        assert res.usage_counts["retrieval_calls"] == 1
        assert res.usage_counts["llm_calls"] == 1
        assert res.input_tokens == 88
        assert res.output_tokens == 19
    finally:
        db.close()
