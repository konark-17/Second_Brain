# Local-First "Second Brain" with Hybrid Search & Citations

A modern RAG (Retrieval-Augmented Generation) project built from scratch in Python—without heavy black-box frameworks—so you can learn and demonstrate:

- **Line-Aware Chunking:** Preserves exact `[filename#Lstart-Lend]` metadata for verifiable citations.
- **Hybrid Retrieval (Vector + BM25):** Combines semantic similarity with exact keyword matching (e.g., error codes like `ERR-4092`) using **Reciprocal Rank Fusion (RRF)**.
- **Grounded Generation:** Enforces strict inline citations and refuses to hallucinate when context is missing.
- **Retrieval Evaluation:** Benchmarks `vector` vs `bm25` vs `hybrid` on **Hit Rate@k** and **MRR@k**.

## Setup

1. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Copy `.env.example` to `.env` and add your API key (works with OpenAI, Google Gemini's OpenAI-compatible endpoint, Groq, etc.):
   ```powershell
   Copy-Item .env.example .env
   ```
3. Index the sample documents in `docs/`:
   ```powershell
   $env:PYTHONPATH="src"; python -m second_brain.cli ingest
   ```

## Usage

- **Inspect hybrid retrieval (no LLM call needed):**
  ```powershell
  $env:PYTHONPATH="src"; python -m second_brain.cli search "ERR-4092" --mode hybrid
  ```
- **Ask a question with inline citations:**
  ```powershell
  $env:PYTHONPATH="src"; python -m second_brain.cli ask "How do I mitigate ERR-4092 in production?"
  ```
- **Run the retrieval benchmark:**
  ```powershell
  $env:PYTHONPATH="src"; python -m second_brain.cli eval --top-k 3
  ```
