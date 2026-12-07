# Q3 Engineering Roadmap

## Milestone 1: Observability & Tracing
- Roll out OpenTelemetry tracing across all Python microservices.
- Emit structured JSON logs with `trace_id` and `request_id` on every warning and error.

## Milestone 2: Search & AI Assistant
- Replace legacy keyword-only search with hybrid retrieval (BM25 + dense embeddings merged via Reciprocal Rank Fusion).
- Add automated retrieval evaluation (Hit Rate@5 and MRR) to CI before deploying prompt or chunking changes.
- Enforce strict inline citations so users can verify every generated claim against source files.
