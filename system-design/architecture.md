# Architecture

## System overview

```mermaid
flowchart LR
    Client[Client / UI] -->|HTTP / SSE| Ingress[HTTP Ingress & Rate Limiter<br/>ingress.py, rate_limit.py]
    Ingress --> API[FastAPI app<br/>backend/main.py]
    API --> GW[Gateway<br/>backend/gateway.py]
    GW --> Admission[Admission & Deadlines<br/>admission.py, deadlines.py]
    Admission --> Cache[(TTL+LRU Cache<br/>canonical JSON v1 key)]
    Admission --> SF[SingleFlight Deduplicator<br/>backend/singleflight.py]
    SF --> Batcher[MicroBatcher<br/>backend/batching.py]
    Batcher --> Router{Provider router & circuit breakers}
    Router -->|guard / call| P1[AnthropicProvider]
    Router -->|guard / call| P2[OpenAIProvider]
    Router -->|guard / call| P3[MockProvider]
    GW --> Metrics[(MetricsRegistry & Prometheus<br/>backend/metrics.py)]

    subgraph Hybrid Retrieval Pipeline
        Docs[Documents] --> Chunk[chunking.py]
        Chunk --> Embed[embeddings.py<br/>hashed TF-IDF]
        Chunk --> BM25[hybrid.py<br/>inverted-index BM25]
        Embed --> Store[(VectorStore<br/>dense cosine index)]
        Query[Query text] --> Embed
        Query --> BM25
        Store --> RRF[hybrid.py<br/>RRF / convex fusion]
        BM25 --> RRF
        RRF --> Results[Top-k fused chunks]
    end
```

In `AI_SYSTEMS_LAB_MODE=developer` (the default), the app registers Anthropic, OpenAI-compatible,
and Mock providers with unbounded developer defaults. In `AI_SYSTEMS_LAB_MODE=public-demo`,
`backend/config.py` forces `MockProvider`-only registration and activates per-process HTTP rate
limiting, bounded body/upload ingress, same-origin CORS restrictions, admission budgets, monotonic
deadlines, and fail-closed shutdown draining.

## Request lifecycle with SingleFlight Deduplication

```mermaid
sequenceDiagram
    participant C1 as Client 1
    participant C2 as Client 2 (Concurrent Duplicate)
    participant I as Ingress & Rate Limit
    participant G as Gateway
    participant Ca as Cache
    participant SF as SingleFlight
    participant B as MicroBatcher
    participant P as Provider

    C1->>I: POST /v1/completions (req A)
    C2->>I: POST /v1/completions (req A)
    I->>G: rate + body + reader bounds passed
    G->>Ca: lookup(canonical key A) [miss]
    G->>SF: prepare_many / execute(key A)
    Note over SF: C1 becomes Initiator<br/>C2 joins existing in-flight flight
    SF->>B: submit(req A) [Initiator only]
    Note over B: wait up to window_ms<br/>or until batch full
    B->>P: complete(req A) under CircuitBreaker.guard()
    P-->>B: response A
    B-->>SF: response A
    SF-->>G: C1 receives (deduplicated=false)
    SF-->>G: C2 receives (deduplicated=true)
    G->>Ca: store(canonical key A, response A)
    G-->>C1: Response A (cached=false)
    G-->>C2: Response A (cached=true, deduplicated=true)
```

## Design principles

1. **Providers are interchangeable and resilient.**
   Everything implements the `Provider` interface (`backend/providers/base.py`) and is guarded by a
   per-provider `CircuitBreaker` (`backend/circuit_breaker.py`) using `guard()` for both unary calls
   and streaming lifecycles. Adding or swapping backends (Anthropic, OpenAI, local Ollama/vLLM)
   never requires modifications to gateway routing or batching logic. See
   [ADR 0001](adr/0001-provider-abstraction.md) and [ADR 0004](adr/0004-resilience-circuit-breaker.md).

2. **Canonical caching and cancellation-safe SingleFlight deduplication.**
   Cache keys serialize the effective request envelope with versioned JSON (`ai-systems-lab.inference.v1`)
   to prevent delimiter collisions across messages and parameters. `SingleFlight`
   (`backend/singleflight.py`) coalesces identical concurrent requests into a single execution using
   shielded waits so cancelling one caller does not abort shared work. See
   [ADR 0002](adr/0002-caching-strategy.md) and [ADR 0003](adr/0003-singleflight-deduplication.md).

3. **Transactional hybrid retrieval with RRF and convex fusion.**
   `RetrievalPipeline` (`data/pipeline.py`) combines hashed TF-IDF dense vectors with inverted-index
   BM25 via Reciprocal Rank Fusion (`mode="hybrid"`) or min–max calibrated convex fusion
   (`mode="convex"`, default `alpha=0.7`) in `data/hybrid.py`, keyed by stable metadata document IDs.
   Incremental ingestion builds candidate indexes off to the side and swaps them atomically on
   success. See [ADR 0005](adr/0005-hybrid-retrieval-rrf.md).

4. **Bounded public-demo hardening.**
   Public mode isolates `MockProvider`-only inference behind deterministic per-process limits:
   - Admission budgets and FIFO pending queues: [ADR 0006](adr/0006-public-demo-admission.md)
   - Monotonic inference deadlines and bounded shutdown: [ADR 0007](adr/0007-public-demo-deadlines.md)
   - Bounded ASGI body parsing and same-origin CORS: [ADR 0008](adr/0008-public-http-ingress.md)
   - Canonical IP token-bucket request rate limits: [ADR 0009](adr/0009-public-request-rate-limits.md)
   - Concurrent upload-reader caps and body-read timeouts: [ADR 0010](adr/0010-public-upload-bounds.md)

5. **Zero external dependencies for offline reproducibility.**
   `MockProvider` requires no API key, no network, and no downloaded weights. Unit tests,
   benchmarks, and local development run offline in seconds.

## Architecture Decision Records

| ADR | Topic |
|---|---|
| [0001](adr/0001-provider-abstraction.md) | Provider abstraction interface |
| [0002](adr/0002-caching-strategy.md) | TTL + LRU caching strategy |
| [0003](adr/0003-singleflight-deduplication.md) | SingleFlight in-flight deduplication |
| [0004](adr/0004-resilience-circuit-breaker.md) | Circuit breaker fault tolerance and `guard()` |
| [0005](adr/0005-hybrid-retrieval-rrf.md) | Hybrid retrieval with Reciprocal Rank Fusion |
| [0006](adr/0006-public-demo-admission.md) | Public-demo admission budgets |
| [0007](adr/0007-public-demo-deadlines.md) | Public-demo inference deadlines and shutdown |
| [0008](adr/0008-public-http-ingress.md) | Public HTTP ingress bounds and CORS |
| [0009](adr/0009-public-request-rate-limits.md) | Public request rate limits |
| [0010](adr/0010-public-upload-bounds.md) | Public upload-reader bounds and body timeouts |
