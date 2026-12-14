"""Centralized configuration for Evidence-Repair RAG.

All runtime settings are loaded from environment variables or a local `.env`
file so no values are hardcoded across application modules.
"""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_project_path(raw_path: str) -> Path:
    """Resolve a path relative to the repository root if not already absolute."""
    candidate = Path(raw_path.strip())
    if candidate.is_absolute():
        return candidate
    return (PROJECT_ROOT / candidate).resolve()


def validate_hybrid_weights(dense_weight: float, bm25_weight: float) -> None:
    """Validate hybrid retrieval fusion weights (non-negative, not both zero)."""
    if dense_weight < 0:
        raise ValueError(f"dense_weight must be >= 0, got {dense_weight}.")
    if bm25_weight < 0:
        raise ValueError(f"bm25_weight must be >= 0, got {bm25_weight}.")
    if dense_weight + bm25_weight <= 0:
        raise ValueError("dense_weight and bm25_weight must not both be zero.")


def validate_rrf_constant(rrf_constant: int) -> None:
    """Validate Reciprocal Rank Fusion constant k (must be > 0)."""
    if rrf_constant <= 0:
        raise ValueError(f"rrf_constant must be > 0, got {rrf_constant}.")


VALID_EVIDENCE_INSPECTION_MODES = ("heuristic", "llm", "combined")
VALID_DIAGNOSIS_MODES = ("rule_based", "llm_assisted", "combined")
VALID_DIAGNOSIS_POLICIES = ("rule_first", "prefer_llm_when_ambiguous", "llm_first")
VALID_REPAIR_PLANNER_MODES = ("rule_based", "llm_assisted", "combined")


def validate_evidence_inspection_mode(mode: str) -> str:
    """Normalize and validate the evidence inspection mode."""
    normalized = mode.strip().lower()
    if normalized not in VALID_EVIDENCE_INSPECTION_MODES:
        allowed = ", ".join(VALID_EVIDENCE_INSPECTION_MODES)
        raise ValueError(
            f"evidence_inspection_mode must be one of ({allowed}), got {mode!r}."
        )
    return normalized


def validate_diagnosis_mode(mode: str) -> str:
    """Normalize and validate the failure diagnosis mode."""
    normalized = mode.strip().lower()
    if normalized not in VALID_DIAGNOSIS_MODES:
        allowed = ", ".join(VALID_DIAGNOSIS_MODES)
        raise ValueError(f"diagnosis_mode must be one of ({allowed}), got {mode!r}.")
    return normalized


def validate_diagnosis_policy(policy: str) -> str:
    """Normalize and validate the failure diagnosis decision policy."""
    normalized = policy.strip().lower()
    if normalized not in VALID_DIAGNOSIS_POLICIES:
        allowed = ", ".join(VALID_DIAGNOSIS_POLICIES)
        raise ValueError(f"diagnosis_policy must be one of ({allowed}), got {policy!r}.")
    return normalized


def validate_repair_planner_mode(mode: str) -> str:
    """Normalize and validate the targeted repair planner mode."""
    normalized = mode.strip().lower()
    if normalized not in VALID_REPAIR_PLANNER_MODES:
        allowed = ", ".join(VALID_REPAIR_PLANNER_MODES)
        raise ValueError(f"repair_planner_mode must be one of ({allowed}), got {mode!r}.")
    return normalized


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application metadata
    app_name: str = "Evidence-Repair RAG"
    log_level: str = "INFO"

    # Database
    database_url: str = "sqlite:///./data/app.db"

    # Document ingestion and chunking
    upload_directory: str = "./data/uploads"
    datasets_directory: str = "./data/datasets"
    experiments_directory: str = "./data/experiments"
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Embeddings and vector storage
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vector_database_path: str = "./data/chroma"
    chroma_collection_name: str = "evidence_repair_chunks"

    # Retrieval and reranking
    default_top_k: int = 5
    initial_retrieval_top_k: int = 20
    rerank_candidates: int = 20
    final_top_k: int = 5
    dense_weight: float = 0.5
    bm25_weight: float = 0.5
    rrf_constant: int = 60
    reranking_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Local LLM generation via Ollama (no paid API required)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout_seconds: float = 120.0

    # Phase 9: Evidence sufficiency inspection (starting defaults; tune on validation data)
    evidence_min_relevance: float = 0.40
    evidence_min_coverage: float = 0.50
    evidence_min_completeness: float = 0.50
    evidence_inspection_mode: str = "heuristic"

    # Phase 10: Retrieval failure diagnosis (starting defaults; tune on validation data)
    diagnosis_mode: str = "rule_based"
    diagnosis_policy: str = "prefer_llm_when_ambiguous"
    diagnosis_low_rank_threshold: int = 3
    diagnosis_min_lexical_overlap: float = 0.15
    diagnosis_short_chunk_chars: int = 180
    diagnosis_expanded_k_multiplier: int = 3

    # Phase 11: Targeted retrieval repair (starting defaults; tune on validation data)
    repair_planner_mode: str = "rule_based"
    repair_llm_enabled: bool = True
    repair_max_query_chars: int = 300
    repair_max_rewrite_alternatives: int = 2
    repair_max_expansion_terms: int = 5
    repair_max_expanded_top_k: int = 30
    repair_expanded_k_multiplier: int = 3
    repair_adjacent_window: int = 1
    repair_max_adjacent_chunks: int = 10
    max_subquestions: int = 3
    repair_max_subquestion_chars: int = 200
    repair_broader_top_k: int = 20

    # Phase 12 & 14: Agentic orchestration hard limits & budget weights
    max_repair_attempts: int = 3
    max_llm_calls: int = 6
    max_query_rewrites: int = 2
    max_decomposition_calls: int = 1
    max_candidate_chunks: int = 80
    max_workflow_duration_seconds: float = 180.0
    max_context_tokens: int = 4096
    max_generation_tokens: int = 1024
    budget_retrieval_weight: float = 0.25
    budget_reranking_weight: float = 0.50
    budget_llm_weight: float = 1.00
    budget_token_weight: float = 0.001
    agentic_cross_strategy_probes: bool = True

    # Phase 13: Evidence verification & stopping rules (starting defaults; tune on validation data)
    max_consecutive_no_improvement: int = 2
    verification_min_improvement_delta: float = 0.02

    # Optional project-local model cache paths (keeps downloads off C: drive)
    hf_home: str | None = None
    sentence_transformers_home: str | None = None
    torch_home: str | None = None

    @model_validator(mode="after")
    def validate_rag_parameters(self) -> "Settings":
        """Validate core numeric configuration values at startup."""
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be greater than 0.")
        if self.chunk_overlap < 0:
            raise ValueError("CHUNK_OVERLAP must be non-negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.default_top_k <= 0:
            raise ValueError("DEFAULT_TOP_K must be greater than 0.")
        if self.initial_retrieval_top_k <= 0:
            raise ValueError("INITIAL_RETRIEVAL_TOP_K must be greater than 0.")
        if self.rerank_candidates <= 0:
            raise ValueError("RERANK_CANDIDATES must be greater than 0.")
        if self.final_top_k <= 0:
            raise ValueError("FINAL_TOP_K must be greater than 0.")
        validate_hybrid_weights(self.dense_weight, self.bm25_weight)
        validate_rrf_constant(self.rrf_constant)
        if self.ollama_timeout_seconds <= 0:
            raise ValueError("OLLAMA_TIMEOUT_SECONDS must be greater than 0.")
        for threshold_name, threshold_val in (
            ("EVIDENCE_MIN_RELEVANCE", self.evidence_min_relevance),
            ("EVIDENCE_MIN_COVERAGE", self.evidence_min_coverage),
            ("EVIDENCE_MIN_COMPLETENESS", self.evidence_min_completeness),
        ):
            if not 0.0 <= threshold_val <= 1.0:
                raise ValueError(
                    f"{threshold_name} must be between 0.0 and 1.0, got {threshold_val}."
                )
        self.evidence_inspection_mode = validate_evidence_inspection_mode(
            self.evidence_inspection_mode
        )
        self.diagnosis_mode = validate_diagnosis_mode(self.diagnosis_mode)
        self.diagnosis_policy = validate_diagnosis_policy(self.diagnosis_policy)
        if self.diagnosis_low_rank_threshold < 2:
            raise ValueError("DIAGNOSIS_LOW_RANK_THRESHOLD must be >= 2.")
        if not 0.0 <= self.diagnosis_min_lexical_overlap <= 1.0:
            raise ValueError(
                "DIAGNOSIS_MIN_LEXICAL_OVERLAP must be between 0.0 and 1.0, "
                f"got {self.diagnosis_min_lexical_overlap}."
            )
        if self.diagnosis_short_chunk_chars <= 0:
            raise ValueError("DIAGNOSIS_SHORT_CHUNK_CHARS must be greater than 0.")
        if self.diagnosis_expanded_k_multiplier < 2:
            raise ValueError("DIAGNOSIS_EXPANDED_K_MULTIPLIER must be >= 2.")
        self.repair_planner_mode = validate_repair_planner_mode(self.repair_planner_mode)
        if self.repair_max_query_chars <= 0:
            raise ValueError("REPAIR_MAX_QUERY_CHARS must be greater than 0.")
        if self.repair_max_rewrite_alternatives < 1:
            raise ValueError("REPAIR_MAX_REWRITE_ALTERNATIVES must be >= 1.")
        if self.repair_max_expansion_terms < 1:
            raise ValueError("REPAIR_MAX_EXPANSION_TERMS must be >= 1.")
        if self.repair_max_expanded_top_k < 1:
            raise ValueError("REPAIR_MAX_EXPANDED_TOP_K must be >= 1.")
        if self.repair_expanded_k_multiplier < 2:
            raise ValueError("REPAIR_EXPANDED_K_MULTIPLIER must be >= 2.")
        if self.repair_adjacent_window < 1:
            raise ValueError("REPAIR_ADJACENT_WINDOW must be >= 1.")
        if self.repair_max_adjacent_chunks < 1:
            raise ValueError("REPAIR_MAX_ADJACENT_CHUNKS must be >= 1.")
        if self.max_subquestions < 1:
            raise ValueError("MAX_SUBQUESTIONS must be >= 1.")
        if self.repair_max_subquestion_chars <= 0:
            raise ValueError("REPAIR_MAX_SUBQUESTION_CHARS must be greater than 0.")
        if self.repair_broader_top_k < 1:
            raise ValueError("REPAIR_BROADER_TOP_K must be >= 1.")
        if self.max_repair_attempts < 1:
            raise ValueError("MAX_REPAIR_ATTEMPTS must be >= 1.")
        if self.max_llm_calls < 1:
            raise ValueError("MAX_LLM_CALLS must be >= 1.")
        if self.max_query_rewrites < 0:
            raise ValueError("MAX_QUERY_REWRITES must be >= 0.")
        if self.max_decomposition_calls < 0:
            raise ValueError("MAX_DECOMPOSITION_CALLS must be >= 0.")
        if self.max_candidate_chunks < 1:
            raise ValueError("MAX_CANDIDATE_CHUNKS must be >= 1.")
        if self.max_workflow_duration_seconds <= 0.0:
            raise ValueError("MAX_WORKFLOW_DURATION_SECONDS must be > 0.")
        if self.max_context_tokens < 1:
            raise ValueError("MAX_CONTEXT_TOKENS must be >= 1.")
        if self.max_generation_tokens < 1:
            raise ValueError("MAX_GENERATION_TOKENS must be >= 1.")
        for weight_name, weight_val in (
            ("BUDGET_RETRIEVAL_WEIGHT", self.budget_retrieval_weight),
            ("BUDGET_RERANKING_WEIGHT", self.budget_reranking_weight),
            ("BUDGET_LLM_WEIGHT", self.budget_llm_weight),
            ("BUDGET_TOKEN_WEIGHT", self.budget_token_weight),
        ):
            if weight_val < 0.0:
                raise ValueError(f"{weight_name} must be >= 0.0, got {weight_val}.")
        if self.max_consecutive_no_improvement < 1:
            raise ValueError("MAX_CONSECUTIVE_NO_IMPROVEMENT must be >= 1.")
        if not 0.0 <= self.verification_min_improvement_delta <= 1.0:
            raise ValueError(
                "VERIFICATION_MIN_IMPROVEMENT_DELTA must be between 0.0 and 1.0, "
                f"got {self.verification_min_improvement_delta}."
            )
        return self

    def apply_cache_environment(self) -> None:
        """Apply configured model cache directories for this process if set."""
        cache_vars = {
            "HF_HOME": self.hf_home,
            "SENTENCE_TRANSFORMERS_HOME": self.sentence_transformers_home,
            "TORCH_HOME": self.torch_home,
        }
        for env_key, path_value in cache_vars.items():
            if path_value and path_value.strip():
                resolved = _resolve_project_path(path_value)
                resolved.mkdir(parents=True, exist_ok=True)
                os.environ.setdefault(env_key, str(resolved))

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        Path(self.upload_directory).mkdir(parents=True, exist_ok=True)
        Path(self.datasets_directory).mkdir(parents=True, exist_ok=True)
        Path(self.experiments_directory).mkdir(parents=True, exist_ok=True)
        Path(self.vector_database_path).mkdir(parents=True, exist_ok=True)
        self.apply_cache_environment()

        if self.database_url.startswith("sqlite:///"):
            db_path = self.database_url.removeprefix("sqlite:///")
            if db_path and db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance and apply cache paths."""
    loaded = Settings()
    loaded.apply_cache_environment()
    return loaded


settings = get_settings()
