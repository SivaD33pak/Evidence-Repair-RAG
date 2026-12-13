# Evidence-Repair RAG

> A modular, local-first **Retrieval-Augmented Generation (RAG) & Retrieval Evaluation Platform** (Phases 0–8), architected with clean retrieval and evaluation interfaces to support future agentic **Evidence-Repair RAG** modules (Phases 9–15).

---

## 1. Project Overview

**Evidence-Repair RAG** is an end-to-end local RAG experimentation and evaluation workbench built with **FastAPI**, **Sentence-Transformers**, **ChromaDB**, **`rank-bm25`**, **Ollama**, **SQLite**, and **Streamlit**.

It allows developers and researchers to:
- Ingest PDF and TXT documents with page-aware chunking and full source metadata tracking.
- Compare four retrieval strategies behind one common interface: **Vector**, **BM25**, **Weighted Hybrid** (min-max fusion), and **Reciprocal Rank Fusion (RRF)**, plus optional **Cross-Encoder Reranking**.
- Generate grounded answers with explicit chunk citations via local **Ollama** (or transparent **extractive fallback** when Ollama is offline).
- Build labeled evaluation datasets, run reproducible retrieval experiments, inspect per-question retrieval traces, and compare configurations side by side in a 4-page Streamlit dashboard.

> **Current Implementation Scope:** Phases 0–8 (including Foundation Updates 1–4) are implemented and verified. The agentic Evidence-Repair modules (Phases 9–15) are **planned future work** and are **not implemented yet**.

---

## 2. Problem Statement

Standard RAG pipelines often fail silently when retrieval returns off-topic, incomplete, or poorly ranked passages:
- **Dense-only retrieval** can miss exact policy codes, IDs, or rare keywords.
- **Keyword-only retrieval (BM25)** misses paraphrases and semantic matches.
- **Unmonitored generation** makes it hard to separate *retrieval failures* from *LLM synthesis failures*.
- **Unstructured experimentation** makes it difficult to compare strategies (`vector` vs. `bm25` vs. `hybrid` vs. `rrf` + reranking) reproducibly on fixed ground-truth labels.

This platform solves the baseline evaluation and observability problem first—establishing reproducible retrieval, explicit citation provenance, honest fallback behavior, and structured failure/answerability dataset labeling—before adding automated evidence inspection and repair in Phases 9–15.

---

## 3. Architecture Diagram

All retrieval, generation, and evaluation logic lives in decoupled backend services (`backend/app/services/`), completely independent of FastAPI routes and Streamlit (`frontend/` communicates strictly over HTTP).

```mermaid
flowchart TB
    UI["Streamlit Dashboard (4 Pages)<br/>Documents | Search | Evaluation | Experiments"]
    UI -->|"HTTP JSON (RagApiClient)"| API["FastAPI Backend<br/>/documents | /retrieval | /generation | /datasets | /experiments"]

    subgraph Services["Decoupled Core Services"]
        Ingest["Ingestion & Chunking<br/>PyMuPDF + Sliding Window"]
        Ret["RetrievalService (BaseRetriever)<br/>Vector | BM25 | Weighted Hybrid | RRF"]
        Rerank["RerankingService<br/>Cross-Encoder"]
        Gen["GenerationService<br/>Ollama / Extractive Fallback"]
        Eval["Dataset & EvaluationService<br/>P@K, R@K, MRR, Hit@K, Latency"]
    end

    API --> Ingest
    API --> Ret
    API --> Gen
    API --> Eval
    Ret --> Rerank
    Gen --> Ret
    Eval --> Ret

    subgraph Storage["Local Persistence"]
        SQLite[("SQLite (data/app.db)<br/>Docs, Chunks, Datasets, Experiments")]
        Chroma[("ChromaDB (data/chroma)<br/>Persistent Dense Vectors")]
        BM25Mem["In-Memory BM25Okapi<br/>Hydrated from SQLite"]
        Disk["Local Disk<br/>uploads/, datasets/, experiments/"]
    end

    Ingest --> SQLite
    Ingest --> Chroma
    Ingest --> BM25Mem
    Ingest --> Disk
    Eval --> SQLite
    Eval --> Disk

    subgraph Future["Planned Future Extension (Phases 9–15 — Not Implemented Yet)"]
        direction LR
        Inspector["Evidence Inspector"] --> Diagnoser["Failure Diagnoser"]
        Diagnoser --> Planner["Repair Planner & Executor"]
        Planner --> Verifier["Evidence Verifier & Budget Controller"]
    end

    Ret -. "Clean Interface Hook" .-> Future
    Eval -. "Extended Trace Placeholders" .-> Future
```

---

## 4. Features

- **Document Ingestion & Management:** Upload `.pdf` (per-page extraction preserving 1-based `page_number`) and UTF-8 `.txt` (`page_number = null`), inspect extracted chunks, and cleanly delete documents (removing stored files, SQLite rows, ChromaDB vectors, and rebuilding BM25).
- **Four Retrieval Strategies (`BaseRetriever`):**
  - `vector`: Dense semantic search via `sentence-transformers/all-MiniLM-L6-v2` and persistent ChromaDB (`cosine_similarity`).
  - `bm25`: Lexical keyword search via `rank-bm25` (`BM25Okapi`), synchronized on startup/upload/delete.
  - `hybrid`: Weighted score fusion with per-candidate-set min-max normalization (`dense_weight`, `bm25_weight`) and inspectable component scores.
  - `rrf`: Reciprocal Rank Fusion (`1 / (rrf_constant + rank)`) preserving `vector_rank`, `bm25_rank`, and `rrf_score`.
- **Cross-Encoder Reranking:** Optional two-stage reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) after any strategy, preserving `original_rank`, `original_score`, `reranker_score`, and source metadata.
- **Grounded Generation & Honest Fallback:** Prompted local **Ollama** chat completion (`llama3.2`) returning structured `SourceCitation` items (`Source: <document_name>, page <page_number>, chunk <chunk_id>`). When Ollama is unreachable or times out, transparently returns an `extractive_fallback` (or `unavailable` if disabled) without fabricating LLM responses.
- **Evaluation Framework:** Manage datasets and questions with `relevant_chunk_ids` validation plus `expected_answer`, `answerability` (`answerable`, `unanswerable`, `partially_answerable`), `failure_category`, `question_type`, and `document_collection_id`. Run reproducible experiments persisting exact configs and JSON traces (`data/experiments/`).
- **4-Page Streamlit Dashboard:**
  1. **Documents** — Multi-file upload, document list, chunk inspector, and deletion.
  2. **Search** — Strategy selector (`vector`, `bm25`, `hybrid`, `rrf`), reranking toggle, score breakdown, and cited answer generation.
  3. **Evaluation** — Dataset CRUD, chunk-level labeling, experiment runner, and failed-retrieval inspection.
  4. **Experiments** — Side-by-side cohort comparison, metric/latency Altair charts, and per-question trace inspection.

---

## 5. Technology Stack

| Layer | Technology |
|---|---|
| **Backend API** | Python 3.11+, FastAPI, Pydantic v2, pydantic-settings, SQLAlchemy 2.0, SQLite |
| **Document Processing** | PyMuPDF (`pymupdf`), Python stdlib (`utf-8`), configurable character sliding-window chunking |
| **Embeddings & Vector DB** | `sentence-transformers` (`all-MiniLM-L6-v2`), ChromaDB (`PersistentClient`) |
| **Lexical & Fusion** | `rank-bm25` (`BM25Okapi`), min-max weighted fusion, Reciprocal Rank Fusion (RRF) |
| **Reranking** | `sentence-transformers` `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`) |
| **Local LLM** | Ollama (`/api/chat`, default `llama3.2`) + extractive fallback (zero paid APIs required) |
| **Frontend** | Streamlit, Altair, Pandas, `httpx` |
| **Testing & Quality** | `pytest`, `Ruff`, Python type hints |

---

## 6. Installation Instructions

### Prerequisites
- **Python 3.11+** (tested on Python 3.13)
- *(Optional)* **Ollama** installed locally if you want live LLM synthesis instead of extractive fallback.

### 1. Clone and Create Virtual Environment
```powershell
git clone <your-repo-url>
cd "Evidence Repair RAG"

python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(On macOS/Linux: `source .venv/bin/activate`)*

### 2. Install Backend and Frontend Dependencies
```powershell
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
```

### 3. Configure Environment Variables (`.env`)
Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```

> **Windows `D:` Drive / Model Cache Tip:**  
> `.env.example` configures `HF_HOME="./data/cache/huggingface"`, `SENTENCE_TRANSFORMERS_HOME="./data/cache/huggingface/hub"`, and `TORCH_HOME="./data/cache/torch"` so HuggingFace and PyTorch weights stay inside the project folder instead of filling your `C:` user profile.  
> For Ollama models, set `OLLAMA_MODELS` as a Windows User/System environment variable (e.g. `D:\Development\ollama-models`) because Ollama does not read `.env`.

<details>
<summary>All Environment Variables (<code>.env.example</code>)</summary>

| Variable | Default | Purpose |
|---|---|---|
| `APP_NAME` | `"Evidence-Repair RAG"` | FastAPI title and startup banner |
| `LOG_LEVEL` | `"INFO"` | Application logging level |
| `DATABASE_URL` | `"sqlite:///./data/app.db"` | SQLAlchemy SQLite database URL |
| `UPLOAD_DIRECTORY` | `"./data/uploads"` | Stored raw PDF/TXT upload path |
| `DATASETS_DIRECTORY` | `"./data/datasets"` | Exported dataset JSON snapshots |
| `EXPERIMENTS_DIRECTORY` | `"./data/experiments"` | Persisted experiment JSON traces |
| `CHUNK_SIZE` | `500` | Character chunk size (`> 0`) |
| `CHUNK_OVERLAP` | `50` | Character overlap (`>= 0` and `< CHUNK_SIZE`) |
| `EMBEDDING_MODEL` | `"sentence-transformers/all-MiniLM-L6-v2"` | Dense embedding model |
| `VECTOR_DATABASE_PATH` | `"./data/chroma"` | Persistent ChromaDB directory |
| `CHROMA_COLLECTION_NAME` | `"evidence_repair_chunks"` | ChromaDB collection name |
| `DEFAULT_TOP_K` | `5` | Default retrieval result count |
| `INITIAL_RETRIEVAL_TOP_K` | `20` | Candidate pool size for hybrid/RRF/reranking |
| `RERANK_CANDIDATES` | `20` | Max candidates passed to CrossEncoder |
| `FINAL_TOP_K` | `5` | Default final count when reranking is enabled |
| `DENSE_WEIGHT` | `0.5` | Default dense weight for `hybrid` |
| `BM25_WEIGHT` | `0.5` | Default BM25 weight for `hybrid` |
| `RRF_CONSTANT` | `60` | Default `k` for RRF (`> 0`) |
| `RERANKING_ENABLED` | `false` | Default reranking toggle |
| `RERANKER_MODEL` | `"cross-encoder/ms-marco-MiniLM-L-6-v2"` | Cross-Encoder reranker model |
| `OLLAMA_BASE_URL` | `"http://localhost:11434"` | Local Ollama server URL |
| `OLLAMA_MODEL` | `"llama3.2"` | Local Ollama model name |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Ollama HTTP timeout in seconds |
| `BACKEND_URL` | `"http://127.0.0.1:8000"` | FastAPI URL used by Streamlit (`127.0.0.1` avoids Windows IPv6 delay) |
| `HF_HOME` | `"./data/cache/huggingface"` | Local HuggingFace cache path |
| `SENTENCE_TRANSFORMERS_HOME` | `"./data/cache/huggingface/hub"` | Local Sentence-Transformers cache path |
| `TORCH_HOME` | `"./data/cache/torch"` | Local PyTorch cache path |

</details>

---

## 7. Local Execution Instructions

### Terminal 1 — Start the FastAPI Backend
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```
- API root: `http://127.0.0.1:8000`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`
- Health check: `GET http://127.0.0.1:8000/health` → `{"status": "healthy"}`

### Terminal 2 — Start the Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run frontend/app.py
```
- Dashboard URL: `http://localhost:8501`

### Terminal 3 *(Optional)* — Start Local Ollama for LLM Answers
```powershell
ollama pull llama3.2
ollama serve
```
*(If Ollama is not running, `/generation/answer` and the Search page transparently return an `extractive_fallback` answer with full retrieved passages and source citations.)*

---

## 8. API Documentation

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health check |
| `POST` | `/documents/upload` | Upload PDF/TXT, extract, chunk, embed, index |
| `GET` | `/documents` | List ingested documents |
| `GET` | `/documents/{document_id}` | Get document metadata |
| `GET` | `/documents/{document_id}/chunks` | Inspect extracted chunks and page metadata |
| `DELETE` | `/documents/{document_id}` | Delete file, SQLite rows, Chroma vectors, rebuild BM25 |
| `POST` | `/retrieval/vector` | Dense vector search |
| `POST` | `/retrieval/search` | Unified search (`vector`, `bm25`, `hybrid`, `rrf`) + optional rerank |
| `POST` | `/retrieval/rerank` | Retrieve or accept explicit candidates and rerank |
| `POST` | `/generation/answer` | Retrieve context and generate cited answer via Ollama or fallback |
| `POST` | `/datasets` | Create evaluation dataset |
| `GET` | `/datasets` | List datasets |
| `GET` | `/datasets/{dataset_id}` | Get dataset details and labeled questions |
| `POST` | `/datasets/{dataset_id}/questions` | Add labeled question (with Update 2 metadata) |
| `PUT` | `/datasets/{dataset_id}/questions/{question_id}` | Update question text, chunks, or metadata |
| `DELETE` | `/datasets/{dataset_id}/questions/{question_id}` | Delete a question |
| `POST` | `/experiments/run` | Run retrieval experiment and save traces |
| `GET` | `/experiments` | List saved experiments |
| `GET` | `/experiments/{experiment_id}` | Get full experiment config, metrics, and traces |

### Example Payloads

**Unified RRF Search with Reranking (`POST /retrieval/search`):**
```json
{
  "query": "What minimum CGPA and workshop attendance are required for Tier-1 placement?",
  "strategy": "rrf",
  "top_k": 5,
  "rrf_constant": 60,
  "rerank": true
}
```

**Grounded Answer Generation (`POST /generation/answer`):**
```json
{
  "query": "How many books can undergraduate students borrow?",
  "strategy": "hybrid",
  "top_k": 3,
  "dense_weight": 0.5,
  "bm25_weight": 0.5,
  "rerank": false,
  "use_extractive_fallback": true
}
```

**Add Extended Evaluation Question (`POST /datasets/{dataset_id}/questions`):**
```json
{
  "question_text": "What is the campus shuttle bus fare to the city airport?",
  "relevant_chunk_ids": [],
  "expected_answer": null,
  "answerability": "unanswerable",
  "failure_category": "potentially_unavailable",
  "question_type": "unanswerable"
}
```

**Run Evaluation Experiment (`POST /experiments/run`):**
```json
{
  "dataset_id": "ds_7841a7789ec9",
  "retrieval_strategy": "rrf",
  "top_k": 3,
  "rrf_constant": 60,
  "reranking_enabled": true
}
```

---

## 9. Evaluation Instructions & Demo Workflow

### Seed the Sample Corpus and Dataset
Run the deterministic demo seeding script (creates 4 campus policy documents under `data/datasets/demo_corpus/` and 7 questions—6 answerable + 1 unanswerable—with `expected_answer`, `answerability`, `failure_category`, and `question_type`):

```powershell
# Standalone mode (run when backend is stopped, or restart backend afterward to hydrate BM25)
.\.venv\Scripts\python.exe scripts/create_demo_dataset.py --reset

# Or seed live against a running FastAPI server
.\.venv\Scripts\python.exe scripts/create_demo_dataset.py --api-url http://127.0.0.1:8000
```

### Step-by-Step Portfolio Demonstration
1. Start FastAPI (`uvicorn`) and Streamlit (`frontend/app.py`), and confirm **Backend: Healthy** in the sidebar.
2. **Documents page:** Inspect the 4 seeded policy documents (or upload your own `.pdf`/`.txt`) and browse chunk IDs and page numbers.
3. **Search page:** Run `"What minimum CGPA and workshop attendance are required for Tier-1 placement?"` across `vector`, `bm25`, `hybrid`, and `rrf` (with and without reranking) to inspect rank shifts, component scores, citations, and grounded generation / extractive fallback.
4. **Evaluation page:** Select **Campus Policies Demo Dataset**, inspect labeled chunks and `unanswerable` questions, and run experiments for `vector`, `bm25`, `hybrid`, `rrf`, and `hybrid + rerank`.
5. **Experiments page:** Select multiple saved experiments to compare configs, `Precision@K`, `Recall@K`, `MRR`, `Hit Rate@K`, latency charts, and per-question retrieval traces side by side.

---

## 10. Metric Definitions

All evaluation metrics are computed deterministically in `backend/app/services/evaluation_service.py` (independent of Streamlit):

- **Precision@K:**
  $$\text{Precision@K} = \frac{|\text{Retrieved}_{1..K} \cap \text{Relevant}|}{K}$$
- **Recall@K:**
  $$\text{Recall@K} = \frac{|\text{Retrieved}_{1..K} \cap \text{Relevant}|}{|\text{Relevant}|}$$
- **MRR (Mean Reciprocal Rank):**
  $$\text{RR@K} = \begin{cases} \frac{1}{\text{rank}_1} & \text{if first relevant chunk appears at } \text{rank}_1 \le K \\ 0 & \text{otherwise} \end{cases}$$
  averaged across all labeled questions.
- **Hit Rate@K:** `1.0` if at least one relevant chunk appears in top `K`, else `0.0`, averaged across labeled questions.
- **Latency (`latency_ms`):** Retrieval wall-clock time measured per question using `time.perf_counter()`, plus dataset-level `avg_latency_ms`.

> **Missing / Unanswerable Label Rule:** Questions with empty `relevant_chunk_ids` (such as `unanswerable` questions) are recorded as `skipped_unlabeled` with retrieval traces captured, and are **explicitly excluded** from retrieval metric denominators—never silently zeroed. Evaluating a dataset with zero labeled questions raises an explicit error.

---

## 11. Testing Instructions

```powershell
# Run full backend and frontend automated test suite (models/Ollama mocked for speed)
.\.venv\Scripts\python.exe -m pytest backend/tests frontend/tests -v

# Run Ruff linter across the repository
.\.venv\Scripts\ruff.exe check .
```

---

## 12. Known Limitations

- **No OCR for scanned PDFs:** Image-only PDFs without an embedded text layer are rejected (`400 Bad Request`).
- **Character-based chunking:** Splits by character window (`CHUNK_SIZE`, `CHUNK_OVERLAP`) rather than semantic/layout-aware boundaries; `Experiment` records active global `Settings` chunk parameters rather than historical per-document chunk settings.
- **In-memory BM25 index:** Rebuilt from SQLite `chunks` on startup, upload, and deletion (well-suited for local/medium corpora, not distributed sharding).
- **Single-user local SQLite:** Designed for local reproducibility and portfolio evaluation, not concurrent multi-tenant writes.
- **Deferred Phase 13–15 metrics:** Answer-level and abstention fields (`generated_answer`, `answer_correctness`, `faithfulness`, `citation_correctness`, `abstention_result`) are stored as `null` placeholders until Phases 13–15 are implemented.

---

## 13. Future Evidence-Repair Capabilities (Phases 9–15 Roadmap)

> **Status:** **Planned future work — NOT implemented yet.**

The current architecture is intentionally decoupled so Phases 9–15 can plug into `RetrievalService`, `GenerationService`, and `evaluation_service` without rewriting Phases 0–8 (Mode A: Standard RAG remains preserved):

1. **Phase 9 — Evidence Inspector (`evidence_inspector.py`, `POST /agentic/inspect`):** Inspects retrieved evidence sufficiency (deterministic checks + optional Ollama JSON assessment).
2. **Phase 10 — Failure Diagnoser (`failure_diagnoser.py`, `POST /agentic/diagnose`):** Classifies retrieval failures using the taxonomy already prepared in Update 2 (`keyword_mismatch`, `semantic_retrieval_failure`, `ranking_failure`, `multi_part_question`, `insufficient_context`, `potentially_unavailable`).
3. **Phase 11 — Targeted Repair Planner & Executor (`repair_planner.py`, `repair_executor.py`, `POST /repair/execute`):** Applies targeted repairs (query rewrite, sub-question decomposition, strategy switching/RRF, top-k expansion) reusing `RetrievalService`.
4. **Phase 12 — Agentic Orchestrator (`agentic_orchestrator.py`, `POST /agentic/answer`):** Coordinates the stateful repair loop with SQLite workflow traces and hard safety limits.
5. **Phase 13 — Evidence Verifier (`evidence_verifier.py`):** Compares before/after evidence quality and enforces abstention when evidence remains insufficient.
6. **Phase 14 — Budget Controller (`budget_controller.py`):** Enforces token, latency, LLM-call, and repair-attempt budgets.
7. **Phase 15 — Agentic Evaluation & Dashboard (`POST /experiments/agentic/run`):** Evaluates Fixed vs. Always-On Iterative vs. Evidence-Repair RAG + ablations and adds 5 agentic views to the modular Streamlit frontend.
