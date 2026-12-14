"""Run Phase 15 controlled comparison (Fixed vs Always-On vs Evidence-Repair + Ablations 1-5).

Usage:
    python scripts/run_phase15_evaluation.py
    python scripts/run_phase15_evaluation.py --top-k 3 --strategy hybrid
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import select  # noqa: E402

from backend.app.config import get_settings  # noqa: E402
from backend.app.database import SessionLocal, init_db  # noqa: E402
from backend.app.models.dataset import Dataset  # noqa: E402
from backend.app.schemas.agentic_experiment import (  # noqa: E402
    AgenticExperimentRunRequest,
    SystemType,
)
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

TEST_DATASET_NAME = "Evidence-Repair Held-Out Test Split"

SYSTEM_ORDER: tuple[SystemType, ...] = (
    "fixed_rag",
    "always_on_iterative",
    "evidence_repair",
    "ablation_no_inspector",
    "ablation_no_diagnoser",
    "ablation_no_planner",
    "ablation_no_verifier",
    "ablation_no_budget",
)


def main() -> None:
    """Execute all 3 systems and 5 ablations on the Held-Out Test Split."""
    parser = argparse.ArgumentParser(description="Run Phase 15 evaluation suite.")
    parser.add_argument("--dataset-name", default=TEST_DATASET_NAME)
    parser.add_argument("--strategy", default="hybrid")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()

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
        ds = db.scalars(select(Dataset).where(Dataset.dataset_name == args.dataset_name)).first()
        if ds is None:
            raise RuntimeError(
                f"Dataset '{args.dataset_name}' not found. "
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

        print(
            f"Running Phase 15 Evaluation on '{ds.dataset_name}' ({ds.id}) "
            f"[strategy={args.strategy}, top_k={args.top_k}, rerank={args.rerank}]\n"
        )
        exp_ids: list[str] = []
        for sys_type in SYSTEM_ORDER:
            exp = agentic_evaluation_service.run_agentic_experiment(
                db=db,
                retrieval_service=retrieval_service,
                generation_service=generation_service,
                base_settings=settings,
                payload=AgenticExperimentRunRequest(
                    dataset_id=ds.id,
                    system_type=sys_type,
                    split_name="held_out_test",
                    retrieval_strategy=args.strategy,
                    top_k=args.top_k,
                    reranking_enabled=args.rerank,
                ),
            )
            exp_ids.append(exp.id)
            agg = exp.aggregate_metrics
            rel = exp.reliability_metrics
            eff = exp.efficiency_metrics
            print(
                f"{sys_type:23s} | {exp.id} | "
                f"R@K={agg.get('avg_recall_at_k')} | MRR={agg.get('mrr')} | "
                f"Cov={agg.get('evidence_coverage')} | AnsCorr={agg.get('answer_correctness')} | "
                f"Faith={agg.get('faithfulness')} | Abst={agg.get('appropriate_abstention')} | "
                f"Recov={rel.get('failure_recovery_rate')} | "
                f"Lat={eff.get('avg_latency_ms')}ms | Cost={eff.get('avg_estimated_internal_cost')}"
            )

        comparison = agentic_evaluation_service.compare_agentic_experiments(
            db=db,
            experiment_ids=exp_ids,
            baseline_id=exp_ids[0],
        )
        print("\nPaired Comparisons vs Fixed RAG:")
        for pc in comparison.paired_comparisons:
            summary_bits = [
                f"{m.metric_name}: diff={m.mean_diff} (W/T/L={m.wins}/{m.ties}/{m.losses}, n={m.n})"
                for m in pc.metrics
                if m.metric_name
                in (
                    "recall_at_k",
                    "evidence_coverage",
                    "answer_correctness",
                    "appropriate_abstention",
                    "estimated_internal_cost",
                )
            ]
            print(f"  {pc.candidate_system_type:23s} -> " + " | ".join(summary_bits))


if __name__ == "__main__":
    main()
