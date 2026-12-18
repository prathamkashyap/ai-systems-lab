"""FastAPI application: the HTTP surface of the AI systems lab.

Run locally:
    uvicorn backend.main:app --reload

Endpoints:
    POST /v1/completions         - single completion (routed, cached, batched, deduplicated)
    POST /v1/completions/stream  - streaming completion tokens via Server-Sent Events (SSE)
    POST /v1/completions/batch   - explicit batch of completions
    GET  /health                 - liveness, per-provider health & circuit breaker states
    GET  /metrics                - JSON latency percentiles, hit rate, dedup stats
    GET  /metrics/prometheus     - standard Prometheus text format scrape endpoint
    GET  /v1/rag/search          - hybrid/dense/BM25 retrieval search endpoint
    GET  /                       - interactive AI Systems Lab Playground UI
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse

from backend.admission import AdmissionRejected
from backend.config import (
    build_admission,
    build_body_limit,
    build_body_read_limits,
    build_providers,
    build_rate_limiter,
)
from backend.deadlines import (
    InferenceDeadlineExceeded,
    ShutdownIncomplete,
    StreamFinalizationError,
    observe,
    settled,
)
from backend.gateway import Gateway, NoProviderAvailable
from backend.ingress import BodyLimitMiddleware
from backend.models import (
    BatchCompletionRequest,
    BatchCompletionResponse,
    CompletionRequest,
    CompletionResponse,
    HealthResponse,
    MetricsSnapshot,
)
from backend.rate_limit import RateLimitMiddleware
from data.pipeline import Document, RetrievalPipeline

_START_TIME = time.monotonic()
_STATIC_DIR = Path(__file__).parent / "static"

# Enforce the application mode before any live provider can be constructed.
_MAX_BODY_BYTES = build_body_limit()
_BODY_READ_LIMITS = build_body_read_limits()
_RATE_LIMITER = build_rate_limiter()
gateway = Gateway(providers=build_providers(), admission=build_admission())

# Pre-seeded RAG knowledge base for interactive exploration
rag_pipeline = RetrievalPipeline(dim=256, chunk_size=80)
rag_pipeline.ingest([
    Document(
        id="sys-caching",
        text=(
            "Inference gateways use TTL and LRU caching to reduce redundant compute. "
            "Under high concurrency, cache stampedes (thundering herd) occur when identical "
            "requests simultaneously miss the cache. SingleFlight request deduplication coalesces "
            "in-flight executions so only one request hits the model provider."
        ),
        metadata={"category": "caching"},
    ),
    Document(
        id="sys-batching",
        text=(
            "Micro-batching accumulates concurrent requests across a brief time window (e.g. 10ms-50ms) "
            "and passes them to the GPU or provider in a single tensor operation or batch request. "
            "This significantly improves throughput while slightly trading off tail latency."
        ),
        metadata={"category": "batching"},
    ),
    Document(
        id="sys-hybrid-search",
        text=(
            "Hybrid search combines dense vector similarity (cosine distance on neural embeddings) "
            "with sparse lexical matching (BM25 term frequencies). Reciprocal Rank Fusion (RRF) "
            "robustly fuses the two ranking distributions without requiring score normalization."
        ),
        metadata={"category": "retrieval"},
    ),
    Document(
        id="sys-circuit-breaker",
        text=(
            "Circuit breakers monitor provider error rates. When consecutive failures cross a threshold, "
            "the circuit opens to fast-fail subsequent calls immediately. After a cooldown, half-open probe "
            "calls test provider recovery before fully closing the circuit."
        ),
        metadata={"category": "resilience"},
    ),
])


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        yield
    finally:
        await gateway.aclose()


app = FastAPI(
    title="AI Systems Lab — Inference Gateway",
    version="1.2.0",
    description=(
        "An enterprise-grade, routed, cached, batched, and deduplicated inference gateway "
        "with circuit breaking, hybrid RAG, and live Prometheus observability."
    ),
    lifespan=lifespan,
)

if _MAX_BODY_BYTES is None:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
else:
    # The public playground is same-origin; grant no cross-origin permissions.
    app.add_middleware(
        BodyLimitMiddleware, max_body_bytes=_MAX_BODY_BYTES,
        max_body_readers=_BODY_READ_LIMITS[0], body_timeout_s=_BODY_READ_LIMITS[1],
    )
if _RATE_LIMITER is not None:
    # Starlette inserts at index zero: last registered runs before body reading.
    app.add_middleware(RateLimitMiddleware, limiter=_RATE_LIMITER)


@app.exception_handler(AdmissionRejected)
async def admission_rejected_handler(request, exc) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"error": {"code": "capacity_unavailable", "message": "Public demo is busy"}},
    )


_TIMEOUT_ERROR = {"error": {
    "code": "inference_deadline_exceeded", "message": "Inference deadline exceeded"
}}


@app.exception_handler(InferenceDeadlineExceeded)
async def inference_timeout_handler(request, exc) -> JSONResponse:
    return JSONResponse(status_code=504, content=_TIMEOUT_ERROR)


class _AdmittedStreamingResponse(StreamingResponse):
    def __init__(self, content, stream):
        super().__init__(content, media_type="text/event-stream")
        self.stream = stream
        self.stream.response_owned = True

    async def __call__(self, scope, receive, send):
        headers_sent = False

        async def tracked_send(message):
            nonlocal headers_sent
            await send(message)
            if message["type"] == "http.response.start":
                headers_sent = True

        try:
            self.stream.start()
            if self.stream.deadline is None:
                await super().__call__(scope, receive, tracked_send)
            else:
                async with asyncio.timeout_at(self.stream.deadline):
                    await super().__call__(scope, receive, tracked_send)
        except (TimeoutError, InferenceDeadlineExceeded):
            if self.stream.budget is None:
                raise
            self.stream._expire()
            try:
                await self.stream.aclose()
            except (ShutdownIncomplete, StreamFinalizationError):
                pass  # cleanup classified ownership; emit only the sanitized timeout

            async def terminal():
                if headers_sent:
                    await send({"type": "http.response.body", "body": (
                        "event: error\ndata: " + json.dumps(_TIMEOUT_ERROR) + "\n\n"
                    ).encode(), "more_body": False})
                else:
                    await JSONResponse(status_code=504, content=_TIMEOUT_ERROR)(scope, receive, send)

            sender = asyncio.create_task(terminal())
            sender.add_done_callback(observe)
            self.stream.budget._response_tasks.add(sender)
            sender.add_done_callback(self.stream.budget._response_tasks.discard)
            if not await settled({sender}, self.stream.budget.cancel_grace_s):
                sender.cancel()
                self.stream.budget.fail_closed()
        finally:
            try:
                await self.body_iterator.aclose()
            finally:
                try:
                    await self.stream.aclose()
                except (ShutdownIncomplete, StreamFinalizationError):
                    pass
                finally:
                    self.stream.finish_response()


@app.post("/v1/completions", response_model=CompletionResponse)
async def create_completion(req: CompletionRequest) -> CompletionResponse:
    try:
        return await gateway.complete(req)
    except NoProviderAvailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/completions/stream")
async def create_streaming_completion(req: CompletionRequest) -> StreamingResponse:
    # Reserve before StreamingResponse can send a successful status. No stream
    # task is started when capacity is unavailable.
    stream = gateway.open_stream(req)
    async def event_generator():
        try:
            async for token in stream:
                chunk_data = json.dumps({"text": token, "model": req.model})
                yield f"data: {chunk_data}\n\n"
            yield "data: [DONE]\n\n"
        except InferenceDeadlineExceeded:
            raise  # response owner emits one terminal error, never [DONE]
        except Exception as exc:  # noqa: BLE001
            err_data = json.dumps({"error": "Inference failed"} if gateway.admission is not None
                                  else {"error": str(exc)})
            yield f"data: {err_data}\n\n"


    return _AdmittedStreamingResponse(event_generator(), stream)


@app.post("/v1/completions/batch", response_model=BatchCompletionResponse)
async def create_batch_completion(req: BatchCompletionRequest) -> BatchCompletionResponse:
    start = time.perf_counter()
    try:
        responses = await gateway.complete_many(req.requests)
    except NoProviderAvailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    total_ms = (time.perf_counter() - start) * 1000
    return BatchCompletionResponse(
        responses=list(responses), total_latency_ms=total_ms, batched=True
    )


@app.get("/v1/rag/search")
async def rag_search(
    query: str = Query(
        ..., min_length=1, max_length=2000, pattern=r"\S", description="Search query string"
    ),
    mode: Literal["hybrid", "convex", "vector", "bm25"] = "hybrid",
    top_k: int = Query(5, ge=1, le=20),
    alpha: float = Query(0.7, ge=0.0, le=1.0, description="Dense weight for convex fusion"),
) -> list[dict]:
    results = rag_pipeline.query(query, top_k=top_k, mode=mode, alpha=alpha)
    return [{"text": r.text, "score": round(r.score, 4), "metadata": r.metadata} for r in results]


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    provider_health = await gateway.health()
    status = "ok" if any(provider_health.values()) else "degraded"
    return HealthResponse(
        status=status,
        providers=provider_health,
        circuit_breakers=gateway.circuit_breaker_states(),
        uptime_s=time.monotonic() - _START_TIME,
    )


@app.get("/metrics", response_model=MetricsSnapshot)
async def metrics() -> MetricsSnapshot:
    return MetricsSnapshot(**gateway.metrics.snapshot())


@app.get("/metrics/prometheus", response_class=PlainTextResponse)
async def prometheus_metrics() -> str:
    return gateway.metrics.to_prometheus_text()


@app.get("/", response_class=HTMLResponse)
@app.get("/playground", response_class=HTMLResponse)
async def playground() -> HTMLResponse:
    index_file = _STATIC_DIR / "index.html"
    if index_file.exists():
        return HTMLResponse(content=index_file.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>AI Systems Lab Playground</h1><p>UI loading error</p>")
