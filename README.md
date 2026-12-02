# Token Optimizer — Experimental LLM Cost Optimization Framework

> **Status: Work in Progress (Experimental)**
> This project is under active development. The core pipeline, backend API, and unit tests are implemented, **but full benchmark results are not yet finalized or proven** as I am still testing and iterating on different optimization strategies.

A modular FastAPI middleware that sits between an application and any OpenAI-compatible LLM API to experiment with reducing token usage and cost while tracking answer quality.

---

## How the Pipeline Works

```
Query + Context + History
         │
         ▼
[1] Semantic Cache (FAISS + Entity Guard) ──► Exact/paraphrase hit (0 tokens)
         │
         ▼
[2] Symbolic Offload (CSV / JSON) ──────────► Local aggregation (0 tokens) or Schema-only
         │
         ▼
[3] Router / Learned Policy ────────────────► Picks model tier + context keep ratio
         │
         ▼
[4] Context & History Compression ──────────► O(1) memory state, 2-hop sentence pruning,
         │                                    token-level filler removal, & delta reuse
         ▼
[5] Prefix-Aligned LLM Call ────────────────► Telemetry logged to SQLite (tokens, latency, F1)
```

---

## Core Capabilities

* **Plug-and-Play Middleware (`app/`)**: Toggle individual optimization stages on or off per request and inspect step-by-step execution traces.
* **2-Hop Context Pruning & Token Compression**: Uses `all-MiniLM-L6-v2` to keep only question-relevant sentences (including multi-hop bridging facts), then strips low-information filler words while protecting entities, numbers, and negations.
* **Entity-Guarded Semantic & Delta Cache**: Uses FAISS vector search with context-hash and entity/number checks to prevent false hits, plus delta-prompt reuse for slightly modified follow-up questions.
* **Symbolic Offloading**: Computes basic `count`, `sum`, `avg`, `min`, and `max` queries on structured CSV/JSON locally, or compresses large payloads to schema + sample rows.
* **$O(1)$ Memory State & Prefix Alignment**: Distills older chat turns into a compact memory block and places static context at the prompt prefix for provider KV-caching.
* **Automated A/B Comparison & Offline Eval (`eval/`, `tests/`)**: Runs a 12-case Baseline vs. Framework suite (measuring tokens, latency, and Token F1), alongside offline HotpotQA grid and policy-training scripts.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run unit & integration tests (mocked LLM calls)
python -m pytest -v

# Start the API & workbench
python run.py
```

Open `http://127.0.0.1:8000` to add an OpenAI-compatible API key (Groq, DeepSeek, OpenRouter, Gemini, or Ollama) and test Baseline vs. Framework runs.

---

## Current Limitations
* Large-scale HotpotQA benchmark runs and ablation curves are still pending.
* The FAISS semantic cache is currently in-memory and resets on restart.
* Symbolic offloading currently covers single-table CSV/JSON aggregations.
