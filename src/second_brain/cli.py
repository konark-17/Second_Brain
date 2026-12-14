"""Rich CLI entrypoint for Second Brain."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from .config import get_settings
from .embeddings import get_embedder
from .eval import evaluate_retriever
from .index import build_and_save_index, load_index
from .ingest import load_documents
from .qa import answer_question
from .retriever import HybridRetriever

console = Console()


def cmd_ingest(_args: argparse.Namespace) -> None:
    settings = get_settings()
    chunks = load_documents(
        docs_dir=settings.docs_dir,
        max_chars=settings.chunk_max_chars,
        overlap_lines=settings.chunk_overlap_lines,
    )
    embedder = get_embedder(settings)
    build_and_save_index(
        chunks=chunks,
        embedder=embedder,
        storage_dir=settings.storage_dir,
        embed_backend=settings.embed_backend,
    )
    console.print(
        f"[green]Indexed {len(chunks)} chunks[/green] from [bold]{settings.docs_dir}[/bold] "
        f"(embed_backend={settings.embed_backend}) -> [bold]{settings.storage_dir}[/bold]"
    )


def cmd_search(args: argparse.Namespace) -> None:
    settings = get_settings()
    index = load_index(settings.storage_dir)
    embedder = get_embedder(settings)
    retriever = HybridRetriever(index=index, embedder=embedder, rrf_k=settings.rrf_k)
    results = retriever.search(query=args.query, top_k=args.top_k, mode=args.mode)

    table = Table(title=f"Top {len(results)} Results ({args.mode})")
    table.add_column("Rank", style="cyan", width=5)
    table.add_column("Citation", style="magenta")
    table.add_column("Score", justify="right", style="green")
    table.add_column("Vec#", justify="right")
    table.add_column("BM25#", justify="right")
    table.add_column("Snippet")

    for i, res in enumerate(results, start=1):
        snippet = res.chunk.text.replace("\n", " ")[:120] + "..."
        table.add_row(
            str(i),
            res.chunk.citation,
            f"{res.score:.4f}",
            str(res.vector_rank or "-"),
            str(res.bm25_rank or "-"),
            snippet,
        )
    console.print(table)


def cmd_ask(args: argparse.Namespace) -> None:
    settings = get_settings()
    index = load_index(settings.storage_dir)
    embedder = get_embedder(settings)
    retriever = HybridRetriever(index=index, embedder=embedder, rrf_k=settings.rrf_k)
    results = retriever.search(query=args.question, top_k=args.top_k, mode=args.mode)

    answer_res = answer_question(question=args.question, results=results, settings=settings)
    console.print(Panel(Markdown(answer_res.answer), title="Answer", border_style="green"))

    console.print("\n[bold]Retrieved Sources:[/bold]")
    for i, res in enumerate(answer_res.sources, start=1):
        console.print(
            f"  [{i}] [magenta]{res.chunk.citation}[/magenta] "
            f"(score={res.score:.4f}, vec_rank={res.vector_rank}, bm25_rank={res.bm25_rank})"
        )


def cmd_eval(args: argparse.Namespace) -> None:
    settings = get_settings()
    index = load_index(settings.storage_dir)
    embedder = get_embedder(settings)
    retriever = HybridRetriever(index=index, embedder=embedder, rrf_k=settings.rrf_k)

    metrics = evaluate_retriever(
        retriever=retriever,
        dataset_path=Path(args.dataset),
        top_k=args.top_k,
    )

    table = Table(title=f"Retrieval Evaluation (k={args.top_k})")
    table.add_column("Mode", style="cyan")
    table.add_column("Queries", justify="right")
    table.add_column(f"Hit Rate@{args.top_k}", justify="right", style="green")
    table.add_column(f"MRR@{args.top_k}", justify="right", style="yellow")

    for m in metrics:
        table.add_row(m.mode, str(m.total), f"{m.hit_rate:.2%}", f"{m.mrr:.3f}")
    console.print(table)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="second-brain",
        description="Local-First Second Brain with Hybrid Search (BM25 + Vector RRF) & Citations",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Chunk and index all documents in docs/")
    p_ingest.set_defaults(func=cmd_ingest)

    p_search = sub.add_parser("search", help="Retrieve top chunks without calling an LLM")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.set_defaults(func=cmd_search)

    p_ask = sub.add_parser("ask", help="Ask a question and get a cited answer from the LLM")
    p_ask.add_argument("question", help="Question to answer")
    p_ask.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("eval", help="Benchmark vector vs bm25 vs hybrid retrieval")
    p_eval.add_argument("--dataset", default="eval_dataset.json")
    p_eval.add_argument("--top-k", type=int, default=5)
    p_eval.set_defaults(func=cmd_eval)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
