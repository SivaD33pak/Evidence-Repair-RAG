"""Tune Evidence-Repair thresholds strictly on the Validation Split (never on Held-Out Test).

Usage:
    python scripts/tune_validation_thresholds.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import select  # noqa: E402

from backend.app.config import get_settings  # noqa: E402
from backend.app.database import SessionLocal, init_db  # noqa: E402
from backend.app.models.dataset import Dataset  # noqa: E402
from backend.app.schemas.agentic_experiment import AgenticExperimentRunRequest  # noqa: E402
from backend.app.services import agentic_evaluation_service  # noqa: E402
from backend.app.services.bm25_service import BM25Service  # noqa: E402
from backend.app.services.document_service import rebuild_bm25_index  # noqa: E402
from backend.app.services.embedding_service import EmbeddingService  # noqa: E402
from backend.app.services.generation_service import GenerationService  # noqa: E402
from backend.app.services.reranking_service import RerankingService  # noqa: E402
from backend.app.services.retrieval_service import (  # noqa: E402
    BM25Retriever,
    HybridRetriever,
    RetrievalService,
    RRFHybridRetriever,
    VectorRetriever,
)
from backend.app.services.vector_store import VectorStore  # noqa: E402

VALIDATION_DATASET_NAME = "Evidence-Repair Validation Split"


def main() -> None:
    """Evaluate candidate threshold presets on the Validation Split only."""
    settings = get_settings()
    settings.ensure_directories()
    init_db()

    embedder = EmbeddingService(model_name=settings.embedding_model)
    vector_store = VectorStore(
        persist_directory=settings.vector_database_path,
        collection_name=settings.chroma_collection_name,
    )
    bm25 = BM25Service()
    reranker = RerankingService(
        model_name=settings.reranker_model,
        default_top_k=settings.final_top_k,
        max_candidates=settings.rerank_candidates,
    )

    with SessionLocal() as db:
        rebuild_bm25_index(db, bm25)
        ds = db.scalars(
            select(Dataset).where(Dataset.dataset_name == VALIDATION_DATASET_NAME)
        ).first()
        if ds is None:
            raise RuntimeError(
                f"Dataset '{VALIDATION_DATASET_NAME}' not found. "
                "Run `python scripts/create_agentic_eval_datasets.py` first."
            )

        vec_ret = VectorRetriever(embedding_service=embedder, vector_store=vector_store)
        bm25_ret = BM25Retriever(bm25_service=bm25)
        retrieval_service = RetrievalService(
            retrievers={
                "vector": vec_ret,
                "bm25": bm25_ret,
                "hybrid": HybridRetriever(vector_retriever=vec_ret, bm25_retriever=bm25_ret),
                "rrf": RRFHybridRetriever(vector_retriever=vec_ret, bm25_retriever=bm25_ret),
            },
            reranking_service=reranker,
        )
        generation_service = GenerationService(
            retrieval_service=retrieval_service,
            ollama_base_url=settings.ollama_base_url,
            ollama_model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
        )

        candidates = [
            {
                "label": "conservative (0.35/0.45/0.45, k_rep=2)",
                "rel": 0.35,
                "cov": 0.45,
                "comp": 0.45,
                "rep": 2,
            },
            {
                "label": "default      (0.40/0.50/0.50, k_rep=3)",
                "rel": 0.40,
                "cov": 0.50,
                "comp": 0.50,
                "rep": 3,
            },
            {
                "label": "strict       (0.45/0.60/0.60, k_rep=3)",
                "rel": 0.45,
                "cov": 0.60,
                "comp": 0.60,
                "rep": 3,
            },
        ]

        print(f"Tuning on Validation Split: {ds.dataset_name} ({ds.id})\n")
        for cfg in candidates:
            exp = agentic_evaluation_service.run_agentic_experiment(
                db=db,
                retrieval_service=retrieval_service,
                generation_service=generation_service,
                base_settings=settings,
                payload=AgenticExperimentRunRequest(
                    dataset_id=ds.id,
                    system_type="evidence_repair",
                    split_name="validation",
                    retrieval_strategy="hybrid",
                    top_k=3,
                    evidence_min_relevance=float(cfg["rel"]),
                    evidence_min_coverage=float(cfg["cov"]),
                    evidence_min_completeness=float(cfg["comp"]),
                    max_repair_attempts=int(cfg["rep"]),
                ),
            )
            agg = exp.aggregate_metrics
            rel = exp.reliability_metrics
            eff = exp.efficiency_metrics
            print(
                f"{cfg['label']} | exp={exp.id} | "
                f"R@3={agg.get('avg_recall_at_k')} | MRR={agg.get('mrr')} | "
                f"Cov={agg.get('evidence_coverage')} | AnsCorr={agg.get('answer_correctness')} | "
                f"Abst={agg.get('appropriate_abstention')} | "
                f"Recov={rel.get('failure_recovery_rate')} | "
                f"AvgLat={eff.get('avg_latency_ms')}ms | "
                f"Cost={eff.get('avg_estimated_internal_cost')}"
            )


if __name__ == "__main__":
    main()
