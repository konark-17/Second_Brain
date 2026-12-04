# Modern AI Engineering Projects & Learning Roadmap

A structured guide to the 5 modern AI project ideas discussed—designed to build practical AI engineering skills and stand out on a resume—followed by the architecture of **Project 1 (Local-First Second Brain)** that we built.

---

## 1. Local-First "Second Brain" with Hybrid Search & Citations *(Intermediate-Friendly)*

* **What You'll Learn:** Embeddings, vector similarity, BM25 keyword search, Reciprocal Rank Fusion (RRF), line-aware chunking, and grounded prompting.
* **Problem Statement:** Standard RAG (Retrieval-Augmented Generation) apps often fail on exact terms (like error codes, IDs, or function names) because pure vector search misses exact keyword matches, and sending private notes to external cloud tools without verification risks hallucinations and privacy issues.
* **Solution:** Build a local-first knowledge assistant that indexes `.md`, `.txt`, and `.pdf` files into both a **dense vector index** and a **BM25 keyword index**, merges their rankings using **Reciprocal Rank Fusion (RRF)**, enforces strict inline citations (`[filename#Lstart-Lend]`), and includes an evaluation script (`Hit Rate@k` and `MRR@k`) to benchmark `vector` vs. `bm25` vs. `hybrid`.
* **Resume Signal:** Demonstrates that you understand *why* naive RAG breaks and how to fix and measure it.

---

## 2. Automated LLM Evaluation & Regression Testing Pipeline *(MLOps / AI Engineering)*

* **What You'll Learn:** LLM-as-a-Judge, prompt versioning, hallucination detection, latency/cost benchmarking, and CI/CD for AI.
* **Problem Statement:** Teams tweaking prompts or swapping models often break existing edge cases silently because AI outputs are non-deterministic and manual "vibe checking" does not scale.
* **Solution:** Build a CLI or GitHub Action framework where developers define a dataset of test inputs and expected behaviors (JSON schema, tone, factual grounding). On every prompt or model change, the tool runs the suite against multiple models, scores outputs using deterministic checks plus an LLM-as-a-Judge rubric, and outputs a pass/fail diff report on accuracy, latency, and token cost.
* **Resume Signal:** Differentiates you as an engineer who knows how to *test and measure* AI systems, not just build demos.

---

## 3. Multi-Step Research & Action Agent with Human-in-the-Loop *(Agentic AI)*

* **What You'll Learn:** Tool/function calling, state machines, structured outputs, sandboxing, and human approval gates.
* **Problem Statement:** Single-prompt chatbots cannot reliably handle multi-step workflows (such as triaging bug reports, checking logs, and drafting a PR), while fully autonomous agents risk taking destructive actions without oversight.
* **Solution:** Build an agentic workflow (for example, an Automated Incident/Bug Triage Agent) that reads an incoming issue, searches a codebase or docs, classifies the root cause, and pauses at a **human-in-the-loop checkpoint** to ask for approval before creating a ticket or applying a patch.
* **Resume Signal:** Demonstrates practical mastery of agent loops, structured tool use, and safe guardrails.

---

## 4. Multimodal UI / Document QA & Data Extractor *(Vision + Structured Output)*

* **What You'll Learn:** Vision-Language Models (VLMs), OCR vs. VLM tradeoffs, Pydantic/JSON schema enforcement, and confidence scoring.
* **Problem Statement:** Traditional OCR pipelines struggle with messy real-world layouts (invoices with merged cells, handwritten notes, or UI screenshots with overlapping elements), breaking downstream automation.
* **Solution:** Build an end-to-end extractor (for complex receipts, lab reports, or UI bug screenshots) that uses a Vision-Language Model to extract data directly into a **strictly typed JSON schema**, flags low-confidence fields for human review, and benchmarks cost/accuracy against a traditional OCR + text-LLM baseline.
* **Resume Signal:** Shows you can work beyond text-only models and enforce reliable structured outputs in messy real-world pipelines.

---

## 5. Domain-Specific Fine-Tuned Small Language Model (SLM) vs. Frontier Model Benchmark *(Advanced)*

* **What You'll Learn:** Dataset curation, synthetic data generation, LoRA/QLoRA fine-tuning, quantization, and cost-performance analysis.
* **Problem Statement:** Calling large frontier models for narrow, high-volume tasks (like SQL generation, entity extraction, or customer intent routing) is expensive and often too slow for real-time apps.
* **Solution:** Generate and clean a high-quality synthetic training dataset (distilled from a larger model and verified with rules), fine-tune a small 1B–3B parameter model using QLoRA, quantize it to run fast on consumer hardware, and publish a benchmark comparing your fine-tuned SLM against a frontier model on **accuracy, latency, and cost per 1M tokens**.
* **Resume Signal:** Proves you understand model training mechanics, data quality, and production unit economics.

---

## Suggested Progression

1. **Start with #1 (Hybrid RAG)** or **#4 (Multimodal Extractor)** to master APIs, embeddings, retrieval, and structured outputs.
2. **Move to #2 (Eval Pipeline)** or **#3 (Agent with Human-in-the-Loop)** to build production reliability and agentic workflows.
3. **Finish with #5 (Fine-Tuned SLM)** to showcase model training and unit-economics optimization.
