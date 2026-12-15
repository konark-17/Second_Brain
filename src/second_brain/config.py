"""Configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Application settings for indexing, retrieval, and LLM generation."""

    docs_dir: Path = Path(os.getenv("DOCS_DIR", "docs"))
    storage_dir: Path = Path(os.getenv("STORAGE_DIR", "storage"))

    # Chunking parameters (in lines/characters)
    chunk_max_chars: int = int(os.getenv("CHUNK_MAX_CHARS", "600"))
    chunk_overlap_lines: int = int(os.getenv("CHUNK_OVERLAP_LINES", "2"))

    # Retrieval parameters
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    top_k: int = int(os.getenv("TOP_K", "5"))

    # LLM & Embedding API settings (OpenAI-compatible)
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    embed_model: str = os.getenv("EMBED_MODEL", "text-embedding-3-small")
    embed_backend: str = os.getenv("EMBED_BACKEND", "local").lower()


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
