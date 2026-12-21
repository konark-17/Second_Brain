"""Hybrid retrieval combining dense vector search and BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .embeddings import Embedder, tokenize
from .index import KnowledgeIndex
from .ingest import Chunk

SearchMode = Literal["hybrid", "vector", "bm25"]


@dataclass
class SearchResult:
    """A retrieved chunk with its final score and component ranks."""

    chunk: Chunk
    score: float
    vector_rank: int | None = None
    bm25_rank: int | None = None


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    k: int = 60,
) -> list[tuple[int, float]]:
    """Merge multiple ranked index lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[int, float] = {}
    for ranking in ranked_lists:
        for rank, doc_idx in enumerate(ranking, start=1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    """Performs vector, BM25, or hybrid RRF search over a KnowledgeIndex."""

    def __init__(self, index: KnowledgeIndex, embedder: Embedder, rrf_k: int = 60) -> None:
        self.index = index
        self.embedder = embedder
        self.rrf_k = rrf_k

    def _vector_ranking(self, query: str) -> tuple[list[int], np.ndarray]:
        query_vec = self.embedder.embed_query(query)
        # Embeddings are L2-normalized, so dot product == cosine similarity
        sims = self.index.embeddings @ query_vec
        ranked_indices = np.argsort(-sims).tolist()
        return ranked_indices, sims

    def _bm25_ranking(self, query: str) -> tuple[list[int], np.ndarray]:
        tokens = tokenize(query)
        scores = np.asarray(self.index.bm25.get_scores(tokens), dtype=np.float32)
        ranked_indices = np.argsort(-scores).tolist()
        return ranked_indices, scores

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: SearchMode = "hybrid",
    ) -> list[SearchResult]:
        """Retrieve top_k chunks using the specified retrieval mode."""
        num_docs = len(self.index.chunks)
        if num_docs == 0:
            return []

        vec_ranking, vec_scores = self._vector_ranking(query)
        bm25_ranking, bm25_scores = self._bm25_ranking(query)

        vec_rank_map = {doc_idx: rank for rank, doc_idx in enumerate(vec_ranking, start=1)}
        bm25_rank_map = {doc_idx: rank for rank, doc_idx in enumerate(bm25_ranking, start=1)}

        if mode == "vector":
            chosen = [(idx, float(vec_scores[idx])) for idx in vec_ranking[:top_k]]
        elif mode == "bm25":
            chosen = [(idx, float(bm25_scores[idx])) for idx in bm25_ranking[:top_k]]
        elif mode == "hybrid":
            # Take top candidates from both lists before fusing
            pool_size = min(num_docs, max(top_k * 3, 15))
            # Filter out zero-score BM25 docs so pure misses don't pollute RRF
            bm25_nonzero = [idx for idx in bm25_ranking[:pool_size] if bm25_scores[idx] > 0]
            fused = reciprocal_rank_fusion(
                [vec_ranking[:pool_size], bm25_nonzero],
                k=self.rrf_k,
            )
            chosen = fused[:top_k]
        else:
            raise ValueError(f"Unsupported search mode: {mode}")

        return [
            SearchResult(
                chunk=self.index.chunks[idx],
                score=score,
                vector_rank=vec_rank_map.get(idx),
                bm25_rank=bm25_rank_map.get(idx),
            )
            for idx, score in chosen
        ]
