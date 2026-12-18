"""Local persistence for chunk metadata, dense embeddings, and BM25 index."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import Embedder, tokenize
from .ingest import Chunk

CHUNKS_FILE = "chunks.json"
EMBEDDINGS_FILE = "embeddings.npy"
META_FILE = "meta.json"


@dataclass
class KnowledgeIndex:
    """In-memory representation of the dual (Vector + BM25) index."""

    chunks: list[Chunk]
    embeddings: np.ndarray
    bm25: BM25Okapi
    embed_backend: str


def build_and_save_index(
    chunks: list[Chunk],
    embedder: Embedder,
    storage_dir: Path,
    embed_backend: str,
) -> KnowledgeIndex:
    """Embed all chunks, build BM25, and persist to disk."""
    if not chunks:
        raise ValueError("No chunks to index. Add .md, .txt, or .pdf files to docs/.")

    storage_dir.mkdir(parents=True, exist_ok=True)
    texts = [c.text for c in chunks]
    embeddings = embedder.embed_documents(texts)

    tokenized_corpus = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    (storage_dir / CHUNKS_FILE).write_text(
        json.dumps([c.to_dict() for c in chunks], indent=2),
        encoding="utf-8",
    )
    np.save(storage_dir / EMBEDDINGS_FILE, embeddings)
    (storage_dir / META_FILE).write_text(
        json.dumps({"embed_backend": embed_backend, "num_chunks": len(chunks)}, indent=2),
        encoding="utf-8",
    )

    return KnowledgeIndex(
        chunks=chunks,
        embeddings=embeddings,
        bm25=bm25,
        embed_backend=embed_backend,
    )


def load_index(storage_dir: Path) -> KnowledgeIndex:
    """Load persisted chunks and embeddings, and reconstruct BM25."""
    chunks_path = storage_dir / CHUNKS_FILE
    emb_path = storage_dir / EMBEDDINGS_FILE
    meta_path = storage_dir / META_FILE

    if not chunks_path.exists() or not emb_path.exists():
        raise FileNotFoundError(
            f"Index not found in {storage_dir}. Run `python -m second_brain.cli ingest` first."
        )

    raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = [Chunk.from_dict(item) for item in raw_chunks]
    embeddings = np.load(emb_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    tokenized_corpus = [tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    return KnowledgeIndex(
        chunks=chunks,
        embeddings=embeddings,
        bm25=bm25,
        embed_backend=meta.get("embed_backend", "local"),
    )
