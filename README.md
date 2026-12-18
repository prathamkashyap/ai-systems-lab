# AI Systems Lab

[![CI](https://github.com/prathamkashyap/ai-systems-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/prathamkashyap/ai-systems-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Live Demo](https://img.shields.io/badge/demo-Render%20%28mock--only%29-0ea5e9)](https://ai-systems-lab-bwkf.onrender.com)

**Live demo (mock-only, zero API keys):** [ai-systems-lab-bwkf.onrender.com](https://ai-systems-lab-bwkf.onrender.com) *(free tier sleeps when idle; first wake takes ~50s).*


A working FastAPI **inference gateway** and **hybrid RAG pipeline** built for AI systems engineering — with SingleFlight request deduplication, TTL+LRU caching, micro-batching, circuit breakers, SSE token streaming, Prometheus observability, and reproducible offline benchmarks.

Everything runs completely offline by default using the deterministic `MockProvider` and a local hashed TF-IDF embedder. Real providers (Anthropic, OpenAI, Ollama, vLLM) and an optional stdlib `OpenAICompatibleEmbedder` activate via configuration when you want live inference.

## What's Inside

- **Inference Gateway (`backend/`):** TTL+LRU cache, **SingleFlight** in-flight deduplication (eliminates cache stampedes under concurrency), bounded concurrent micro-batching, per-provider circuit breakers with exclusive `HALF_OPEN` probes, provider failover, and SSE streaming (`/v1/completions/stream`).
- **Multi-Provider Support (`backend/providers/`):** Uniform interface for **Anthropic Messages**, **OpenAI / OpenAI-compatible** APIs (Ollama, vLLM, DeepSeek, Groq), and deterministic **MockProvider**.
- **Hybrid RAG Pipeline (`data/`):** Chunking → dense hashed TF-IDF vectors (or optional `OpenAICompatibleEmbedder`) + **inverted-index BM25** → **Reciprocal Rank Fusion (RRF)** or **calibrated convex fusion** (`mode="convex"`, default `alpha=0.7`).
- **Evaluation & Benchmarks (`ai/eval/`, `benchmarks/`, `colab/`):** Offline RAG eval comparison (`vector`, `bm25`, `hybrid`, `convex`), JSONL Gateway eval CLI (`python -m ai.eval.harness`), latency sweep benchmark with JSON export, fault-injection benchmark, and Colab T4 GPU notebooks.
- **Interactive Playground (`backend/static/`):** Zero-dependency web UI for completions, SSE streaming, RAG search, a 50-request live stampede stress test, and side-by-side JSON/Prometheus metrics.

## Architecture

```mermaid
flowchart LR
    Client[Client / UI] -->|HTTP / SSE| API[FastAPI app<br/>backend/main.py]
    API --> GW[Gateway<br/>backend/gateway.py]
    GW --> Cache[(TTL+LRU Cache<br/>backend/cache.py)]
    GW --> SF[SingleFlight<br/>backend/singleflight.py]
    SF --> Batcher[MicroBatcher<br/>backend/batching.py]
    Batcher --> Router{Circuit Breaker Router}
    Router -->|Guarded| P1[AnthropicProvider]
    Router -->|Guarded| P2[OpenAIProvider]
    Router -->|Guarded| P3[MockProvider]
    GW --> Metrics[(Metrics & Prometheus<br/>backend/metrics.py)]

    subgraph Hybrid Retrieval Pipeline
        Docs[Documents] --> Chunk[chunking.py]
        Chunk --> Embed[embeddings.py]
        Chunk --> BM25[hybrid.py]
        Embed --> Store[(VectorStore)]
        Query[Query] --> Embed
        Query --> BM25
        Store --> RRF[Reciprocal Rank Fusion]
        BM25 --> RRF
        RRF --> Results[Top-k chunks]
    end
```

Deep-dive diagrams and decisions live in [`system-design/architecture.md`](system-design/architecture.md) and [`system-design/adr/`](system-design/adr/).

## Quickstart

```bash
git clone https://github.com/prathamkashyap/ai-systems-lab.git
cd ai-systems-lab
pip install -e ".[dev]"

# 1. Run gateway + hybrid RAG end to end (offline, zero API keys)
python -m examples.quickstart

# 2. Run the test suite (566 tests) and linter
ruff check . && pytest -q

# 3. Run offline RAG evaluation and the Gateway JSONL eval harness
python -m ai.eval
python -m ai.eval.harness --metric keyword

# 4. Run latency sweep (with optional JSON export) and fault-injection benchmarks
python -m benchmarks.latency_bench --runs 3 --concurrency 1,4,8
python -m benchmarks.latency_bench --n 200 --window-ms 50 --json results.json
python -m benchmarks.fault_bench

# 5. Start the interactive server & playground (serves on port 8000; docs at /docs)
uvicorn backend.main:app --reload
```

### Real Model Providers (Opt-In)

```bash
# Anthropic
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn backend.main:app --reload

# OpenAI-compatible API (OpenAI, Ollama, vLLM)
export OPENAI_API_KEY=sk-...          # optional for local Ollama/vLLM
export OPENAI_BASE_URL=your-endpoint  # e.g. Ollama / vLLM /v1 URL
uvicorn backend.main:app --reload
```

### Docker

```bash
docker compose -f infrastructure/docker-compose.yml up --build
```

## Measured Benchmarks

`python -m benchmarks.latency_bench --n 200 --window-ms 50 --concurrency 1,4,8` on Python `3.14.6` / macOS (`arm64`) with `MockProvider(base_latency_ms=15, jitter_ms=5)`:

| Scenario | Provider calls | Batches | Wall (ms) | Throughput (req/s) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (unique prompts, no cache) | 200 | 13 | 300.52 | 665.51 | 287.59 | 298.68 |
| **Concurrent identical (SingleFlight)** | **1** | **1** | **46.63** | **4,289.02** | **37.74** | **40.41** |
| Wide window 50ms (`concurrency=1`) | 200 | 4 | 1,181.39 | 169.29 | 1,171.28 | 1,179.75 |
| Wide window 50ms (`concurrency=4`) | 200 | 4 | 298.99 | 668.93 | 294.34 | 295.17 |
| Wide window 50ms (`concurrency=8`) | 200 | 4 | **156.53** | **1,277.67** | **152.59** | **153.82** |
| Sequential repeated (cache enabled) | **1** | 1 | 42.46 | 4,710.41 | 0.05 | 0.08 |

See [`benchmarks/results/README.md`](benchmarks/results/README.md) and [`docs/CURRENT_STATE.md`](docs/CURRENT_STATE.md) for multi-run statistics and `fault_bench` resilience results (circuit-breaker fast-fail `28.18ms → 6.98ms`, exclusive `HALF_OPEN` probe `1/16`, SingleFlight cancellation isolation `10/20` cancelled with `10` survivors).

## API Surface

| Endpoint | Method | Description |
|---|---|---|
| `/` or `/playground` | `GET` | Interactive web playground |
| `/v1/completions` | `POST` | Single completion (cached, deduplicated, batched) |
| `/v1/completions/stream` | `POST` | SSE token streaming |
| `/v1/completions/batch` | `POST` | Explicit batch of up to 16 completions |
| `/v1/rag/search` | `GET` | `hybrid` (RRF), `convex` (`alpha=0.7`), `vector`, or `bm25` retrieval |
| `/health` | `GET` | Provider health, circuit breaker states, uptime |
| `/metrics` | `GET` | JSON latency percentiles, hit/dedup rates |
| `/metrics/prometheus` | `GET` | Prometheus text exposition format |
| `/docs` | `GET` | OpenAPI Swagger UI |

## Public-Demo Hardening & Deployment

The live Render demo deploys from [`render.yaml`](render.yaml) (`plan: free`, Docker) with `AI_SYSTEMS_LAB_MODE=public-demo`, which registers **only `MockProvider`** even if external API keys are set and enforces:

- Per-client token-bucket rate limits (`60` burst, `2/s` refill, `UVICORN_PROXY_HEADERS=false`) — [ADR 0009](system-design/adr/0009-public-request-rate-limits.md)
- Bounded ASGI body size (`256 KiB`, HTTP `413`), upload readers (`8`), and upload timeout (`5s`), with same-origin-only CORS — [ADR 0008](system-design/adr/0008-public-http-ingress.md), [ADR 0010](system-design/adr/0010-public-upload-bounds.md)
- Bounded inference admission (`4` active, `16` pending, `64` waiters) and monotonic deadlines (`10s` work, `15s` stream, `5s` shutdown grace) — [ADR 0006](system-design/adr/0006-public-demo-admission.md), [ADR 0007](system-design/adr/0007-public-demo-deadlines.md)

Full operational details, env-var ranges, and the release checklist live in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Design Decisions & Failure Scenarios

Core architectural choices and failure modes are documented in [`system-design/adr/`](system-design/adr/):

- **Caching & Deduplication:** TTL+LRU cache ([ADR 0002](system-design/adr/0002-caching-strategy.md)) and `SingleFlight` in-flight coalescing to prevent cache stampedes ([ADR 0003](system-design/adr/0003-singleflight-deduplication.md)).
- **Resilience & Failover:** Per-provider circuit breakers with exclusive `HALF_OPEN` probes and fallback routing ([ADR 0004](system-design/adr/0004-resilience-circuit-breaker.md)).
- **Retrieval Fusion:** Inverted-index BM25 + dense vector retrieval via RRF or calibrated convex fusion ([ADR 0005](system-design/adr/0005-hybrid-retrieval-rrf.md)).
- **Public-Demo Boundaries:** Bounded admission ([ADR 0006](system-design/adr/0006-public-demo-admission.md)), monotonic deadlines ([ADR 0007](system-design/adr/0007-public-demo-deadlines.md)), HTTP ingress ([ADR 0008](system-design/adr/0008-public-http-ingress.md)), token-bucket rate limits ([ADR 0009](system-design/adr/0009-public-request-rate-limits.md)), and upload bounds ([ADR 0010](system-design/adr/0010-public-upload-bounds.md)).

## Repository Structure

```text
ai-systems-lab/
├── backend/              # FastAPI gateway: cache, SingleFlight, batcher, circuit breakers, ingress
│   ├── static/           # Zero-dependency web playground
│   └── providers/        # Anthropic, OpenAI-compatible, and Mock providers
├── ai/
│   ├── eval/             # RAG eval suite + JSONL Gateway eval harness CLI
│   └── prompts/          # Versioned system prompt templates
├── data/                 # Chunking, inverted-index BM25, TF-IDF + OpenAICompatibleEmbedder, RRF & convex fusion
├── benchmarks/           # latency_bench (sweeps + JSON export), fault_bench, paper_experiments
├── colab/                # T4 GPU experiment notebooks and archived JSON results
├── paper/                # 13-page IEEE manuscript PDF, Overleaf source zip, reproduction notes
├── scripts/              # Archive & reproducibility verification scripts
├── infrastructure/       # Dockerfile, docker-compose
├── system-design/        # Architecture docs + ADRs 0001–0010
├── docs/                 # DEPLOYMENT.md, CURRENT_STATE.md
├── tests/                # pytest unit and integration tests
└── examples/             # Offline quickstart script
```

## Research Paper

The empirical systems paper covering `SingleFlight` coalescing, bounded micro-batching, circuit-breaker failover, and multi-domain BEIR hybrid RAG (75,128 documents, 2,677 test queries) is archived in [`paper/`](paper/README.md):

- [`paper/ai_systems_lab_paper.pdf`](paper/ai_systems_lab_paper.pdf) — 13-page IEEE two-column manuscript
- [`paper/ai_systems_lab_paper_source.zip`](paper/ai_systems_lab_paper_source.zip) — Overleaf-ready LaTeX source, `references.bib` (55 verified entries), and 8 vector PDF figures

See [`REPRODUCING.md`](REPRODUCING.md) for offline sweeps, Colab T4 GPU notebooks, and `make paper-verify`.

## License

MIT — see [LICENSE](LICENSE).
