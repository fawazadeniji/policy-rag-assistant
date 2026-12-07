from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    api_port: int
    policies_dir: Path
    eval_questions_path: Path
    results_csv_path: Path
    reports_dir: Path

    top_k: int
    score_threshold: float
    chunk_size: int
    chunk_overlap: int
    embedding_dimension: int

    min_relevance_score: float
    llm_provider: str

    openai_api_key: str | None
    openai_model: str | None

    azure_openai_api_key: str | None
    azure_openai_endpoint: str | None
    azure_openai_api_version: str | None
    azure_openai_deployment_name: str | None


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_settings() -> Settings:
    """Load settings from environment variables with sensible defaults."""
    load_dotenv()

    project_root = _project_root()
    policies_default = project_root / "data" / "policies"
    eval_default = project_root / "data" / "eval" / "test_questions.csv"
    reports_default = project_root / "reports"
    results_default = project_root / "results.csv"

    return Settings(
        api_port=int(os.getenv("PORT", "8000")),
        policies_dir=Path(os.getenv("POLICIES_DIR", str(policies_default))).resolve(),
        eval_questions_path=Path(
            os.getenv("EVAL_QUESTIONS_PATH", str(eval_default))
        ).resolve(),
        results_csv_path=Path(
            os.getenv("RESULTS_CSV_PATH", str(results_default))
        ).resolve(),
        reports_dir=Path(os.getenv("REPORTS_DIR", str(reports_default))).resolve(),
        top_k=int(os.getenv("TOP_K", "4")),
        score_threshold=float(os.getenv("SCORE_THRESHOLD", "0.28")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "700")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
        embedding_dimension=int(os.getenv("EMBEDDING_DIMENSION", "256")),
        min_relevance_score=float(os.getenv("MIN_RELEVANCE_SCORE", "0.2")),
        llm_provider=os.getenv("LLM_PROVIDER", "none").lower().strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        azure_openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_openai_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        azure_openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_openai_deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    )


def provider_configured(settings: Settings) -> bool:
    if settings.llm_provider == "azure":
        return bool(
            settings.azure_openai_api_key
            and settings.azure_openai_endpoint
            and settings.azure_openai_api_version
            and settings.azure_openai_deployment_name
        )
    if settings.llm_provider == "openai":
        return bool(settings.openai_api_key and settings.openai_model)
    return False
