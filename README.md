# Evidence-Repair RAG

> A local-first, dual-mode **Retrieval-Augmented Generation (RAG) & Experimental Evaluation Workbench** built with **FastAPI**, **Sentence-Transformers**, **ChromaDB**, **`rank-bm25`**, **Ollama**, **SQLite**, and **Streamlit**.

Unlike traditional one-shot RAG pipelines that blindly pass weak or incomplete context to an LLM, **Evidence-Repair RAG** runs two comparable operating modes over the same indexed corpus:
- **Mode A — Standard RAG:** Single-pass retrieval (`vector`, `bm25`, `hybrid`, or `rrf`), optional cross-encoder reranking, grounded answer generation with citations, and baseline retrieval evaluation.
- **Mode B — Agentic Evidence-Repair RAG:** Inspects retrieved evidence before generation, diagnoses *why* retrieval failed when evidence is insufficient, executes targeted retrieval repairs within strict resource budgets, verifies whether repairs genuinely improved evidence across 7 dimensions, abstains honestly when evidence remains insufficient, and benchmarks itself against Fixed RAG, Always-On Iterative RAG, and 5 component ablations.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Dual-Mode System Architecture](#2-dual-mode-system-architecture)
3. [Core Capabilities (Mode A & Mode B)](#3-core-capabilities-mode-a--mode-b)
4. [Technology Stack](#4-technology-stack)
5. [Project Structure](#5-project-structure)
6. [Installation & Configuration](#6-installation--configuration)
7. [Running Locally](#7-running-locally)
8. [Streamlit Dashboard (9 Pages)](#8-streamlit-dashboard-9-pages)
9. [API Reference](#9-api-reference)
10. [Evaluation Methodology & Metrics](#10-evaluation-methodology--metrics)
11. [Testing & Code Quality](#11-testing--code-quality)
12. [Known Limitations](#12-known-limitations)

---

## 1. Problem Statement

Standard RAG systems fail silently when initial retrieval returns off-topic, fragmented, or poorly ranked passages:
- **Dense-only vector search** can miss exact policy codes, IDs, or rare technical keywords.
- **Keyword-only search (BM25)** struggles with semantic paraphrases and vocabulary mismatch.
- **Always-on iterative loops** waste latency and compute on queries that already had sufficient evidence after the first pass.
- **Unverified generation** forces an LLM to guess or hallucinate when retrieved context is incomplete, contradictory, or absent from the corpus.

**Evidence-Repair RAG** makes retrieval sufficiency, failure diagnosis, targeted repair, evidence verification, and computational budgets explicit, inspectable, and experimentally measurable.

---

## 2. Dual-Mode System Architecture

All retrieval, inspection, diagnosis, repair, verification, budgeting, generation, and evaluation logic lives inside decoupled backend services (`backend/app/services/`). The Streamlit frontend (`frontend/`) has zero imports from `backend/` and communicates strictly over HTTP JSON.

```mermaid
flowchart TB
    UI["Streamlit Dashboard (9 Pages)<br/>Mode A: Documents, Search, Evaluation, Experiments<br/>Mode B: Agentic Search, Workflow Trace, Agentic Experiments, Ablation Analysis, Budget Analysis"]
    UI -->|"HTTP JSON (RagApiClient)"| API["FastAPI REST API<br/>/documents | /retrieval | /generation | /datasets | /experiments | /agentic | /repair"]

    subgraph ModeA["Mode A — Standard RAG"]
        Ingest["Ingestion & Chunking<br/>PyMuPDF + Sliding Window"]
        Ret["RetrievalService (BaseRetriever)<br/>Vector | BM25 | Weighted Hybrid | RRF"]
        Rerank["RerankingService<br/>Cross-Encoder"]
        Gen["GenerationService<br/>Ollama / Extractive Fallback"]
        EvalA["Baseline EvaluationService<br/>P@K, R@K, MRR, Hit@K, Latency"]
    end

    subgraph ModeB["Mode B — Agentic Evidence-Repair RAG"]
        direction LR
        Orch["AgenticOrchestrator<br/>11-Step State Machine"]
        Insp["EvidenceInspector<br/>Sufficiency & Contradictions"]
        Diag["FailureDiagnoser<br/>7-Category Taxonomy"]
        Plan["RepairPlanner & Executor<br/>7+1 Targeted Actions"]
        Ver["EvidenceVerifier<br/>7-Dimension Check & Abstention"]
        Bud["BudgetController<br/>Limits & Internal Cost Score"]
        EvalB["AgenticEvaluationService<br/>Fixed vs Always-On vs Repair + Ablations 1–5"]
    end

    API --> ModeA
    API --> ModeB
    Ret --> Rerank
    Orch --> Ret
    Orch --> Insp
    Orch --> Diag
    Orch --> Plan
    Orch --> Ver
    Orch --> Bud
    Orch --> Gen
    EvalB --> Orch

    subgraph Storage["Local Persistence"]
        SQLite[("SQLite (data/app.db)<br/>Docs, Chunks, Datasets, Workflows, Experiments")]
        Chroma[("ChromaDB (data/chroma)<br/>Persistent Dense Vectors")]
        BM25Mem["In-Memory BM25Okapi<br/>Hydrated from SQLite"]
        Disk["Local Disk<br/>uploads/, datasets/, experiments/"]
    end

    Ingest --> SQLite
    Ingest --> Chroma
    Ingest --> BM25Mem
    Ingest --> Disk
    Orch --> SQLite
    EvalA --> SQLite
    EvalB --> SQLite
    EvalB --> Disk
```

### Mode B Execution Flow (11-Step Bounded Loop)

```text
START -> Create Workflow ID -> Initial Retrieval (preserved separately) -> Evidence Inspector
                                                                                  |
                                                                Sufficient? ------+------ Insufficient
                                                                    |                           |
                                                                    |                    Failure Diagnoser
                                                                    |                           |
                                                                    |                     Repair Planner
                                                                    |                           |
                                                                    |                      Budget Check
                                                                    |                     /           \
                                                                    |                 ALLOW           DENY -> Stop
                                                                    |                   |
                                                                    |            Repair Executor
                                                                    |                   |
                                                                    |           Evidence Verifier
                                                                    |          /        |        \
                                                                    |     Improved  Unchanged   Worse
                                                                    |        |          |         |
                                                                    |     Accept   Try Next     Reject
                                                                    |        |      Action        |
                                                                    |        +----------+---------+
                                                                    |                   |
                                                                    v                   v
                                                            Generate Cited Answer   Abstain Honestly
                                                                    \               /
                                                                     v             v
                                                                 Save Trace -> END
```

---

## 3. Core Capabilities (Mode A & Mode B)

### Document Ingestion & Storage
- **Multi-Format Ingestion:** Upload text-based `.pdf` files (via PyMuPDF preserving 1-based `page_number`) and UTF-8 `.txt` files (`page_number = null`).
- **Source Provenance:** Every chunk retains `document_id`, `document_name`, `chunk_id`, `chunk_index`, and `page_number` across retrieval, reranking, repair, and citation generation.
- **Clean Lifecycle Management:** Deleting a document removes its file on disk, SQLite rows, ChromaDB vectors, and rebuilds the in-memory BM25 index.

### Mode A — Standard RAG
- **Four Unified Retrieval Strategies (`BaseRetriever`):**
  - `vector`: Dense semantic search using `sentence-transformers/all-MiniLM-L6-v2` and persistent ChromaDB (`cosine_similarity`).
  - `bm25`: Lexical keyword search using `rank-bm25` (`BM25Okapi`).
  - `hybrid`: Weighted min-max normalized score fusion (`dense_weight`, `bm25_weight`) with inspectable component scores.
  - `rrf`: Reciprocal Rank Fusion (`1 / (rrf_constant + rank)`) preserving `vector_rank`, `bm25_rank`, and `rrf_score`.
- **Cross-Encoder Reranking:** Optional two-stage reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) preserving `original_rank`, `original_score`, `reranker_score`, and `final_rank`.
- **Grounded Generation & Honest Fallback:** Prompted local **Ollama** (`llama3.2`) generation with explicit chunk citations (`Source: <document_name>, page <page_number>, chunk <chunk_id>`). When Ollama is offline or times out, transparently returns an `extractive_fallback` response (or `unavailable` if disabled).

### Mode B — Agentic Evidence-Repair RAG
- **Evidence Inspector (`evidence_inspector.py`):** Evaluates relevance (score-type-aware across cosine similarity, distance, BM25, hybrid, RRF, and reranker logits), multi-aspect coverage, completeness, duplicates, and numeric/polarity contradictions across `heuristic`, `llm`, and `combined` modes.
- **Failure Diagnoser (`failure_diagnoser.py`):** Two-stage diagnoser (deterministic signals + optional read-only cross-strategy/expanded-K/adjacent-chunk probes + optional Ollama structured JSON) classifying failures into 7 strict categories:
  - `keyword_mismatch`, `semantic_retrieval_failure`, `keyword_retrieval_failure`, `ranking_failure`, `multi_part_question`, `insufficient_context`, `potentially_unavailable`.
- **Targeted Repair Planner & Executor (`repair_planner.py`, `repair_executor.py`):** Selects non-repeated repairs matched to diagnosis and executes them by reusing `RetrievalService`, `RerankingService`, and SQLite `Chunk` lookups:
  - `query_rewriting`, `query_expansion`, `strategy_switch` (including `hybrid` <-> `rrf`), `candidate_pool_expansion`, `reranking`, `adjacent_chunk_retrieval` (strictly same-document), `query_decomposition`, and `broader_retrieval`.
- **Evidence Verifier (`evidence_verifier.py`):** Deterministically compares before vs. after evidence across 7 dimensions (relevance, coverage, completeness, diversity, duplicates, supporting chunk gains/losses, contradictions), rejects degraded or unchanged repairs while preserving prior valid evidence, and enforces 6 stopping conditions and 5 honest abstention reasons (`evidence_not_found`, `evidence_incomplete`, `evidence_contradictory`, `budget_exhausted`, `repair_attempts_unsuccessful`).
- **Budget Controller (`budget_controller.py`):** Enforces configurable caps (`MAX_REPAIR_ATTEMPTS`, `MAX_LLM_CALLS`, `MAX_QUERY_REWRITES`, `MAX_DECOMPOSITION_CALLS`, `MAX_CANDIDATE_CHUNKS`, `MAX_WORKFLOW_DURATION_SECONDS`, `MAX_CONTEXT_TOKENS`, `MAX_GENERATION_TOKENS`) and strictly separates directly observed usage (and real Ollama `prompt_eval_count`/`eval_count` when available) from normalized `estimated_internal_cost` scores.
- **Persistent Workflow Traces (`workflow_logger.py`):** Persists every workflow, chronological step (`WorkflowStep`), and `RepairAttempt` in SQLite for post-hoc auditability.

---

## 4. Technology Stack

| Layer | Technology |
|---|---|
| **Backend API** | Python 3.11+, FastAPI, Pydantic v2, pydantic-settings, SQLAlchemy 2.0, SQLite |
| **Document Processing** | PyMuPDF (`pymupdf`), Python stdlib (`utf-8`), configurable sliding-window chunking |
| **Embeddings & Vector DB** | `sentence-transformers` (`all-MiniLM-L6-v2`), ChromaDB (`PersistentClient`) |
| **Lexical & Fusion** | `rank-bm25` (`BM25Okapi`), min-max weighted fusion, Reciprocal Rank Fusion (RRF) |
| **Reranking** | `sentence-transformers` `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`) |
| **Local LLM** | Ollama (`/api/chat`, default `llama3.2`) + deterministic extractive fallback (no paid APIs) |
| **Frontend** | Streamlit, Altair, Pandas, `httpx` |
| **Testing & Quality** | `pytest`, `Ruff`, strict Python type hints |

---

## 5. Project Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py                              # FastAPI app, lifespan BM25 hydration, exception handlers
│   │   ├── config.py                            # Central validated Settings (.env)
│   │   ├── database.py                          # SQLite engine, session factory, idempotent migrations
│   │   ├── api/                                 # Route handlers (documents, retrieval, generation, datasets, experiments, agentic, repair)
│   │   ├── models/                              # SQLAlchemy ORM models (documents, chunks, datasets, experiments, workflows)
│   │   ├── schemas/                             # Pydantic request/response & state-machine contracts
│   │   └── services/                            # Decoupled Mode A & Mode B services + metrics
│   └── tests/                                   # Unit & API tests (chunking, embeddings, retrieval, metrics, agentic, ablations)
├── frontend/
│   ├── app.py                                   # 9-page Streamlit navigation shell & health indicator
│   ├── components/                              # HTTP RagApiClient, caching helpers, Altair chart builders
│   ├── pages/                                   # 4 Mode A pages + 5 Mode B pages
│   └── tests/                                   # Frontend AST isolation, client, chart, and AppTest suites
├── scripts/
│   ├── create_demo_dataset.py                   # Seed Mode A campus policy demo corpus & dataset
│   ├── create_agentic_eval_datasets.py          # Seed multi-document Validation & Held-Out Test splits (8 categories)
│   ├── tune_validation_thresholds.py            # Tune thresholds strictly on Validation Split
│   └── run_phase15_evaluation.py                # Benchmark Fixed vs Always-On vs Evidence-Repair + Ablations 1–5
├── data/                                        # Local SQLite DB, ChromaDB, uploads, datasets, experiment traces
├── .env.example                                 # Complete documented configuration template
└── pyproject.toml                               # Project dependencies, pytest, and Ruff configuration
```

---

## 6. Installation & Configuration

### Prerequisites
- **Python 3.11+** (tested on Python 3.13)
- *(Optional)* **Ollama** installed locally for live LLM generation, query rewriting, and token telemetry.

### Setup
```powershell
git clone <your-repo-url>
cd "Evidence Repair RAG"

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
Copy-Item .env.example .env
```
*(On macOS/Linux: `source .venv/bin/activate` and `cp .env.example .env`)*

> **Windows Drive / Model Cache Tip:**  
> `.env.example` sets `HF_HOME="./data/cache/huggingface"`, `SENTENCE_TRANSFORMERS_HOME="./data/cache/huggingface/hub"`, and `TORCH_HOME="./data/cache/torch"` so HuggingFace and PyTorch weights stay inside the repository directory. For Ollama models, set `OLLAMA_MODELS` as a Windows User/System environment variable (Ollama does not read `.env`).

<details>
<summary>Key Environment Variables (<code>.env.example</code>)</summary>

| Group | Variables | Defaults |
|---|---|---|
| **Storage & Chunking** | `DATABASE_URL`, `UPLOAD_DIRECTORY`, `DATASETS_DIRECTORY`, `EXPERIMENTS_DIRECTORY`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | `./data/*`, `500`, `50` |
| **Retrieval & Reranking** | `EMBEDDING_MODEL`, `DEFAULT_TOP_K`, `INITIAL_RETRIEVAL_TOP_K`, `DENSE_WEIGHT`, `BM25_WEIGHT`, `RRF_CONSTANT`, `RERANKING_ENABLED`, `RERANKER_MODEL` | `all-MiniLM-L6-v2`, `5`, `20`, `0.5/0.5`, `60`, `false`, `ms-marco-MiniLM-L-6-v2` |
| **Local LLM** | `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT_SECONDS` | `http://localhost:11434`, `llama3.2`, `120` |
| **Mode B Inspection & Diagnosis** | `EVIDENCE_INSPECTION_MODE`, `EVIDENCE_MIN_RELEVANCE`, `EVIDENCE_MIN_COVERAGE`, `EVIDENCE_MIN_COMPLETENESS`, `DIAGNOSIS_MODE`, `DIAGNOSIS_POLICY` | `heuristic`, `0.40`, `0.50`, `0.50`, `rule_based`, `prefer_llm_when_ambiguous` |
| **Mode B Repair & Verification** | `REPAIR_PLANNER_MODE`, `REPAIR_LLM_ENABLED`, `MAX_SUBQUESTIONS`, `REPAIR_ADJACENT_WINDOW`, `MAX_CONSECUTIVE_NO_IMPROVEMENT`, `VERIFICATION_MIN_IMPROVEMENT_DELTA` | `rule_based`, `true`, `3`, `1`, `2`, `0.02` |
| **Budget & Cost Weights** | `MAX_REPAIR_ATTEMPTS`, `MAX_LLM_CALLS`, `MAX_QUERY_REWRITES`, `MAX_DECOMPOSITION_CALLS`, `MAX_CANDIDATE_CHUNKS`, `MAX_WORKFLOW_DURATION_SECONDS`, `BUDGET_*_WEIGHT` | `3`, `6`, `2`, `1`, `80`, `180.0`, `0.25/0.50/1.00/0.001` |
| **Dashboard** | `BACKEND_URL` | `http://127.0.0.1:8000` |

</details>

---

## 7. Running Locally

Open three terminals in the repository root:

1. **Ollama (optional; enables live `llama3.2` generation, query rewriting, and token counts):**
   ```powershell
   ollama pull llama3.2
   ollama serve
   ```
2. **FastAPI Backend:**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
   ```
   * API Root: `http://127.0.0.1:8000` | Swagger UI: `http://127.0.0.1:8000/docs`
3. **Streamlit Dashboard:**
   ```powershell
   .\.venv\Scripts\streamlit.exe run frontend/app.py
   ```
   * Dashboard URL: `http://localhost:8501`

---

## 8. Streamlit Dashboard (9 Pages)

The navigation sidebar groups the UI cleanly into **Mode A (Standard RAG)** and **Mode B (Agentic Evidence-Repair)**:

### Mode A — Standard RAG
1. **Documents:** Upload `.pdf` / `.txt` files, view page/chunk counts, filter and inspect chunk text, and cleanly delete documents.
2. **Search:** Run `vector`, `bm25`, `hybrid`, or `rrf` retrieval with optional Cross-Encoder reranking, inspect rank/score breakdowns and rerank shifts, and generate cited answers.
3. **Evaluation:** Create datasets, label `relevant_chunk_ids` + `expected_answer` + `answerability` + `failure_category` + `question_type` + `benchmark_category`, run Mode A retrieval experiments, and inspect failed retrievals.
4. **Experiments:** Compare Mode A experiments side by side across configurations, metrics, latency charts, and per-question traces.

### Mode B — Agentic Evidence-Repair
5. **Agentic Search:** Execute the 11-step Evidence-Repair pipeline and inspect 5 dedicated tabs: **Evidence Inspection**, **Failure Diagnosis**, **Repair History**, **Initial vs. Accepted Evidence**, and **Budget Consumption**.
6. **Workflow Trace:** Audit persisted chronological `WorkflowStep` inputs, outputs, statuses, errors, and durations for any `wf_*` run.
7. **Agentic Experiments:** Run and compare **Fixed RAG**, **Always-On Iterative RAG**, and **Evidence-Repair RAG** across retrieval, answer quality, reliability, efficiency, paired comparisons, and submit **Human Grading Rubric** annotations.
8. **Ablation Analysis:** Compare Full Evidence-Repair RAG against **Ablations 1–5** (removing Evidence Inspector, Failure Diagnoser, Repair Planner, Evidence Verifier, or Budget Controller) with delta charts.
9. **Budget Analysis:** Compare average/median/P95 latency, retrieval/rerank/repair/LLM calls, observed token telemetry, stop reasons, and `estimated_internal_cost` across experiments.

---

## 9. API Reference

| Mode | Method | Endpoint | Purpose |
|---|---|---|---|
| **Core** | `GET` | `/health` | Service health check |
| **Core** | `POST` | `/documents/upload` | Upload PDF/TXT, extract, chunk, embed, and index |
| **Core** | `GET` | `/documents` | List ingested documents |
| **Core** | `GET` | `/documents/{document_id}/chunks` | Inspect extracted chunks and page metadata |
| **Core** | `DELETE` | `/documents/{document_id}` | Remove file, SQLite rows, Chroma vectors, and rebuild BM25 |
| **Mode A** | `POST` | `/retrieval/vector`, `/retrieval/search`, `/retrieval/rerank` | Vector, BM25, weighted hybrid, RRF retrieval + reranking |
| **Mode A** | `POST` | `/generation/answer` | Single-pass retrieval + cited answer (or extractive fallback) |
| **Mode A** | `POST` / `GET` / `PUT` / `DELETE` | `/datasets/*` | Manage labeled evaluation datasets and questions |
| **Mode A** | `POST` / `GET` | `/experiments/run`, `/experiments`, `/experiments/{id}` | Run and inspect baseline retrieval experiments |
| **Mode B** | `POST` | `/agentic/inspect` | Retrieve passages and evaluate evidence sufficiency |
| **Mode B** | `POST` | `/agentic/diagnose` | Inspect sufficiency and diagnose retrieval failure |
| **Mode B** | `POST` | `/repair/execute` | Execute one validated targeted repair action |
| **Mode B** | `POST` | `/agentic/answer` | Execute complete bounded 11-step Evidence-Repair workflow |
| **Mode B** | `GET` | `/agentic/workflows`, `/agentic/workflows/{id}`, `/agentic/workflows/{id}/trace` | List and inspect persisted workflows and chronological traces |
| **Mode B** | `POST` / `GET` | `/experiments/agentic/run`, `/experiments/agentic`, `/experiments/agentic/{id}` | Run and retrieve Fixed / Always-On / Evidence-Repair / Ablation experiments |
| **Mode B** | `GET` / `POST` | `/experiments/agentic/compare`, `/experiments/agentic/{id}/grades` | Paired statistical comparisons & human grading annotations |

---

## 10. Evaluation Methodology & Metrics

### Experimental Systems & Ablations
- **System A (`fixed_rag`):** Single retrieval pass + grounded generation (no repair loop or abstention gate).
- **System B (`always_on_iterative`):** Runs a fixed unconditional repair policy (`candidate_pool_expansion` -> complementary `strategy_switch`) on every query without inspection, diagnosis, verification, or abstention.
- **System C (`evidence_repair`):** Full adaptive Mode B pipeline with **5 genuine component ablations** (`ablation_no_inspector`, `ablation_no_diagnoser`, `ablation_no_planner`, `ablation_no_verifier`, `ablation_no_budget`).

### Dataset Splits & 8 Question Categories
Datasets support strict **Validation** (threshold tuning only) and **Held-Out Test** (evaluation only) splits across 8 categories:
`direct_factual`, `semantic_paraphrase`, `keyword_mismatch`, `multi_part`, `surrounding_context`, `multi_chunk_distributed`, `unanswerable`, and `difficult_retrieval`.

### Metrics Suite
- **Retrieval:** `Precision@K`, `Recall@K`, `MRR`, `Hit Rate@K`, `evidence_coverage`, `retrieval_improvement_after_repair`, `repair_success_rate`. *(Unlabeled/unanswerable questions are tracked as `skipped_unlabeled` and excluded from retrieval metric denominators.)*
- **Answer Quality:** Deterministic `answer_correctness`, `faithfulness`, `citation_correctness`, `answer_completeness`, and `appropriate_abstention`, plus human rubric grading and optional supplementary LLM-as-a-judge.
- **Reliability:** `unsupported_answer_rate`, `abstention_precision`, `abstention_recall`, `correct_abstention_rate`, and `failure_recovery_rate` (always reporting exact sample counts `n`).
- **Efficiency & Statistics:** Average/median/P95 latency, retrieval/rerank/repair/LLM calls, observed token counts (`None` when unavailable, never fabricated), `estimated_internal_cost` (normalized internal score, never monetary spend), SD/IQR, and paired win/tie/loss + bootstrap 95% CIs on identical questions.

### Reproducible Evaluation Commands
```powershell
# Optional Mode A demo corpus & dataset
.\.venv\Scripts\python.exe scripts/create_demo_dataset.py --reset

# Mode B multi-document Validation & Held-Out Test splits
.\.venv\Scripts\python.exe scripts/create_agentic_eval_datasets.py --reset

# Tune thresholds strictly on Validation Split
.\.venv\Scripts\python.exe scripts/tune_validation_thresholds.py

# Run Fixed vs Always-On vs Evidence-Repair + Ablations 1-5 on Held-Out Test Split
.\.venv\Scripts\python.exe scripts/run_phase15_evaluation.py --strategy hybrid --top-k 3
```

---

## 11. Testing & Code Quality

```powershell
# Run full backend and frontend test suites
.\.venv\Scripts\python.exe -m pytest backend/tests frontend/tests -v

# Run Ruff linter across the repository
.\.venv\Scripts\ruff.exe check .
```

---

## 12. Known Limitations

- **No OCR for scanned PDFs:** Image-only PDFs without an embedded text layer are rejected (`400 Bad Request`).
- **Character-based chunking:** Uses sliding character windows (`CHUNK_SIZE`, `CHUNK_OVERLAP`) rather than layout/semantic segmentation.
- **In-memory BM25 index:** Hydrated from SQLite `chunks` on startup, upload, and deletion—suited for local/medium corpora rather than distributed sharding.
- **Single-user local SQLite:** Built for local reproducibility and experimentation, not high-concurrency multi-tenant production traffic.
- **Local small-LLM variance:** In `combined` inspection mode, small local models (e.g., `llama3.2` 3B) can occasionally over-flag missing aspects relative to deterministic `heuristic` checks; switching `inspection_mode` to `heuristic` keeps fast deterministic inspection while preserving `llama3.2` for answer synthesis.
