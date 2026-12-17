# ADR 0004: Circuit breaker pattern for provider fault tolerance

## Status
Accepted

## Context
External model APIs (OpenAI, Anthropic) or self-hosted LLM endpoints (vLLM, Ollama) can experience
transient degradation, network timeouts, or quota exhaustion. If the inference gateway repeatedly
sends requests to a failing provider, callers experience prolonged latency timeouts (e.g. 30s per request)
and resource exhaustion.

## Decision
Introduce a `CircuitBreaker` (`backend/circuit_breaker.py`) per provider in the `Gateway`:
- **States**: `CLOSED` (normal routing), `OPEN` (tripped, fast-fail), and `HALF_OPEN` (probe requests).
- **Thresholds**: Configurable failure threshold (default: 3 consecutive failures) trips the circuit to `OPEN`.
- **Fast-fail**: When `OPEN`, requests bypass the failing provider immediately in sub-millisecond time and attempt the next provider in the fallback chain.
- **Recovery**: After a cooldown window (default: 10s), the state transitions to `HALF_OPEN`. At most one probe executes at a time (`_half_open_probe_in_flight`), and probe ownership is released in `finally` only after the guarded operation finishes or unwinds. If consecutive probe requests succeed, the circuit closes; if a probe fails, the cooldown resets.
- **Guard and cancellation semantics**: `CircuitBreaker.guard()` is an async context manager used by both `CircuitBreaker.call()` and `Gateway._stream_complete()`. Normal exit records success, `Exception` records failure, and `BaseException` (`CancelledError`, `GeneratorExit`) is left uncounted so caller disconnects or cancellations do not falsely trip the breaker.
- **Streaming fallback**: Streaming requests fail over to the next provider only before the first chunk is yielded. Once a chunk has been emitted, errors propagate and record a failure rather than splicing two providers' outputs.
- State is reported via `/health` and Prometheus metrics.

## Consequences
- **Positive:** Protects gateway tail latency during third-party provider outages; requests failover immediately rather than waiting for socket timeouts.
- **Positive:** Protects upstream APIs from repeated hammering during partial outages and prevents concurrent `HALF_OPEN` probe storms or leaked probe permits on cancellation.
- **Positive:** Both unary completions and SSE streams share identical circuit-breaker admission and failure-accounting semantics.
- **Negative:** Provider must experience successful probe calls in `HALF_OPEN` before normal traffic resumes.
