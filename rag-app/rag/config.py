"""All settings, read from environment variables (or a .env file)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent.parent

# The first file wins, and real environment variables win over both.
load_dotenv(APP_DIR / ".env")
load_dotenv(APP_DIR.parent / ".env")


class ConfigError(RuntimeError):
    """A required setting is missing or wrong."""


@dataclass(frozen=True)
class Settings:
    database_url: str
    nvidia_api_key: str
    nvidia_base_url: str
    embedding_model: str
    # Tried in order. Hosted models get retired, so keep at least one backup.
    chat_models: tuple[str, ...]
    chunk_size: int
    chunk_overlap: int
    top_k: int
    daily_question_limit: int
    session_question_limit: int
    max_question_chars: int
    # An uploaded PDF with at most this many chunks (about 1,000 characters each) is given to the
    # model whole instead of searched, so questions about the whole document can be answered.
    whole_document_chunks: int = 15
    # Limits for PDFs that visitors upload.
    upload_max_mb: int = 5
    upload_max_pages: int = 50
    upload_max_chunks: int = 300
    session_upload_limit: int = 3
    # Check each answer, tried in order like the chat models. Other companies' models than the
    # main chat model, so the judge doesn't share its blind spots.
    judge_models: tuple[str, ...] = ("thinkingmachines/inkling-2-mini", "qwen/qwen4-35b-a3b")
    # Seconds a chat model may take to start answering before the next one is tried.
    model_timeout: float = 15
    # Seconds to wait for a question's embedding (normally about 1.5s). When it's down, search
    # falls back to keywords, so a short wait matters more than catching a slow reply.
    embedding_timeout: float = 5
    # Seconds a judge model may stay silent. Judging writes JSON for every claim, so it gets longer.
    judge_timeout: float = 20


def load_settings() -> Settings:
    missing = [k for k in ("DATABASE_URL", "NVIDIA_API_KEY") if not os.getenv(k)]
    if missing:
        raise ConfigError(f"Missing settings: {', '.join(missing)}. See .env.example.")

    models = os.getenv(
        "CHAT_MODELS",
        "nvidia/nemotron-3.5-super-vl-120b-a12b,minimaxai/minimax-m3.1-flash,"
        "nvidia/nemotron-3-ultra-550b-a55b,thinkingmachines/inkling-2-mini",
    )
    judges = os.getenv("JUDGE_MODEL", "thinkingmachines/inkling-2-mini,qwen/qwen4-35b-a3b")
    return Settings(
        database_url=os.environ["DATABASE_URL"],
        nvidia_api_key=os.environ["NVIDIA_API_KEY"],
        nvidia_base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b"),
        chat_models=tuple(m.strip() for m in models.split(",") if m.strip()),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        top_k=int(os.getenv("TOP_K", "5")),
        daily_question_limit=int(os.getenv("DAILY_QUESTION_LIMIT", "200")),
        session_question_limit=int(os.getenv("SESSION_QUESTION_LIMIT", "20")),
        max_question_chars=int(os.getenv("MAX_QUESTION_CHARS", "500")),
        upload_max_mb=int(os.getenv("UPLOAD_MAX_MB", "5")),
        upload_max_pages=int(os.getenv("UPLOAD_MAX_PAGES", "50")),
        upload_max_chunks=int(os.getenv("UPLOAD_MAX_CHUNKS", "300")),
        session_upload_limit=int(os.getenv("SESSION_UPLOAD_LIMIT", "3")),
        whole_document_chunks=int(os.getenv("WHOLE_DOCUMENT_CHUNKS", "15")),
        judge_models=tuple(m.strip() for m in judges.split(",") if m.strip()),
        model_timeout=float(os.getenv("MODEL_TIMEOUT", "15")),
        embedding_timeout=float(os.getenv("EMBEDDING_TIMEOUT", "5")),
    )
