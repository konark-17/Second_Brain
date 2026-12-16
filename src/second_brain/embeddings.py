"""Embedding providers: OpenAI-compatible API embeddings and local deterministic fallback."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np
from openai import OpenAI

from .config import Settings

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "in", "is", "it", "its",
    "me", "my", "of", "on", "or", "our", "should", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "to", "us", "was",
    "we", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "would", "you", "your",
})


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer preserving identifiers while dropping common stopwords."""
    return [t for t in TOKEN_PATTERN.findall(text.lower()) if t not in STOPWORDS]


class Embedder(Protocol):
    """Protocol for text embedding backends."""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed a list of document texts into a 2D float32 array (N, D)."""

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query string into a 1D float32 array (D,)."""


class APIEmbedder:
    """Calls an OpenAI-compatible embeddings API (OpenAI, Gemini, etc.)."""

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        if not api_key or api_key == "your_api_key_here":
            raise ValueError(
                "LLM_API_KEY is not set. Add your API key to .env or set EMBED_BACKEND=local."
            )
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def embed_documents(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in resp.data)
        arr = np.asarray(vectors, dtype=np.float32)
        return _l2_normalize(arr)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class LocalHashEmbedder:
    """Zero-dependency local dense embedder using signed word + char-ngram hashing."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = tokenize(text)
        # Word unigrams + character trigrams capture both terms and subword similarity
        features = list(words)
        lowered = text.lower()
        for i in range(max(0, len(lowered) - 2)):
            features.append(f"c3:{lowered[i:i+3]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            weight = 2.0 if not feat.startswith("c3:") else 0.5
            vec[idx] += sign * weight
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        arr = np.vstack([self._encode_one(t) for t in texts])
        return _l2_normalize(arr)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    """Normalize rows to unit length so dot product equals cosine similarity."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (arr / norms).astype(np.float32)


def get_embedder(settings: Settings) -> Embedder:
    """Instantiate the configured embedding backend."""
    if settings.embed_backend == "api":
        return APIEmbedder(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.embed_model,
        )
    return LocalHashEmbedder()
