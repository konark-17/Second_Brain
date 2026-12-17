"""Retrieval evaluation measuring Hit Rate@k and MRR across Vector, BM25, and Hybrid modes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .retriever import HybridRetriever, SearchMode


@dataclass
class ModeMetrics:
    """Aggregated retrieval metrics for a single search mode."""

    mode: SearchMode
    total: int
    hit_rate: float
    mrr: float


def evaluate_retriever(
    retriever: HybridRetriever,
    dataset_path: Path,
    top_k: int = 5,
) -> list[ModeMetrics]:
    """Run all evaluation queries across vector, bm25, and hybrid modes."""
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    modes: list[SearchMode] = ["vector", "bm25", "hybrid"]
    results: list[ModeMetrics] = []

    for mode in modes:
        hits = 0
        reciprocal_ranks = 0.0

        for case in cases:
            question = case["question"]
            expected_source = case["expected_source"]
            expected_sub = case.get("expected_substring", "").lower()

            retrieved = retriever.search(question, top_k=top_k, mode=mode)
            matched_rank: int | None = None

            for rank, res in enumerate(retrieved, start=1):
                source_ok = res.chunk.source == expected_source
                sub_ok = (not expected_sub) or (expected_sub in res.chunk.text.lower())
                if source_ok and sub_ok:
                    matched_rank = rank
                    break

            if matched_rank is not None:
                hits += 1
                reciprocal_ranks += 1.0 / matched_rank

        total = len(cases)
        results.append(
            ModeMetrics(
                mode=mode,
                total=total,
                hit_rate=hits / total if total else 0.0,
                mrr=reciprocal_ranks / total if total else 0.0,
            )
        )

    return results
