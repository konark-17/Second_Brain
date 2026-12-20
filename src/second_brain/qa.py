"""Grounded Q&A generation with strict inline citations."""

from __future__ import annotations

from dataclasses import dataclass

from openai import OpenAI

from .config import Settings
from .retriever import SearchResult

SYSTEM_PROMPT = """You are a precise, local-first knowledge assistant ("Second Brain").
Answer the user's question using ONLY the provided context snippets.

Rules:
1. Every factual claim MUST include an inline citation in the exact format [filename#Lstart-Lend] matching the source header of the snippet you used.
2. If the provided context does not contain enough information to answer the question, respond: "I don't know based on the indexed documents."
3. Do not invent facts, file names, or line numbers.
4. Keep the answer clear, concise, and structured."""


@dataclass
class AnswerResult:
    """Generated answer along with the retrieved sources used."""

    answer: str
    sources: list[SearchResult]


def format_context(results: list[SearchResult]) -> str:
    """Format retrieved chunks into a numbered context block with citation tags."""
    blocks = []
    for i, res in enumerate(results, start=1):
        blocks.append(f"[{i}] Source: [{res.chunk.citation}]\n{res.chunk.text}")
    return "\n\n---\n\n".join(blocks)


def answer_question(
    question: str,
    results: list[SearchResult],
    settings: Settings,
) -> AnswerResult:
    """Generate a grounded answer with inline citations from retrieved chunks."""
    if not results:
        return AnswerResult(
            answer="I don't know based on the indexed documents (no matching chunks found).",
            sources=[],
        )

    if not settings.llm_api_key or settings.llm_api_key == "your_api_key_here":
        raise ValueError(
            "LLM_API_KEY is missing. Copy .env.example to .env and add your API key."
        )

    context = format_context(results)
    client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)

    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    content = response.choices[0].message.content or ""
    return AnswerResult(answer=content.strip(), sources=results)
