"""Offline fault-injection benchmarks for gateway resilience invariants:
1. Circuit breaker fast-fail latency and fallback behavior.
2. Exclusive HALF_OPEN probe admission under concurrent recovery traffic.
3. SingleFlight cancellation isolation when callers cancel mid-flight.

Run:
    python -m benchmarks.fault_bench
"""

from __future__ import annotations

import asyncio
import time

from backend.circuit_breaker import CircuitBreaker, CircuitOpenError
from backend.gateway import Gateway
from backend.models import CompletionRequest
from backend.providers.base import Provider
from backend.providers.mock_provider import MockProvider
from backend.singleflight import SingleFlight


class _SlowFailingProvider(Provider):
    name = "slow-failing"

    def __init__(self, delay_s: float = 0.02) -> None:
        self.delay_s = delay_s
        self.calls = 0

    async def complete(self, messages, *, model, max_tokens, temperature):
        self.calls += 1
        await asyncio.sleep(self.delay_s)
        raise RuntimeError("simulated upstream outage")

    async def health(self) -> bool:
        return False


async def bench_circuit_breaker_fast_fail() -> dict:
    failing = _SlowFailingProvider(delay_s=0.02)
    fallback = MockProvider(base_latency_ms=5, jitter_ms=0)
    gw = Gateway(
        providers=[failing, fallback],
        batch_window_ms=1.0,
        circuit_failure_threshold=3,
        circuit_recovery_timeout=10.0,
    )

    latencies_closed: list[float] = []
    latencies_open: list[float] = []
    for i in range(10):
        t0 = time.perf_counter()
        resp = await gw.complete(CompletionRequest(prompt=f"cb-{i}", model="mock-small", cache=False))
        ms = (time.perf_counter() - t0) * 1000
        assert resp.provider == "mock"
        if i < 3:
            latencies_closed.append(ms)
        else:
            latencies_open.append(ms)

    await gw.aclose()
    return {
        "name": "circuit_breaker_fast_fail",
        "failing_provider_calls": failing.calls,
        "pre_trip_mean_ms": sum(latencies_closed) / len(latencies_closed),
        "post_trip_mean_ms": sum(latencies_open) / len(latencies_open),
    }


async def bench_half_open_probe_exclusivity() -> dict:
    cb: CircuitBreaker[str] = CircuitBreaker(
        name="probe-bench",
        failure_threshold=1,
        recovery_timeout=0.02,
        half_open_success_threshold=1,
    )

    async def fail() -> str:
        raise RuntimeError("trip")

    try:
        await cb.call(fail)
    except RuntimeError:
        pass

    await asyncio.sleep(0.03)
    gate = asyncio.Event()
    entered = asyncio.Event()
    probe_calls = 0

    async def slow_probe() -> str:
        nonlocal probe_calls
        probe_calls += 1
        entered.set()
        await gate.wait()
        return "ok"

    first = asyncio.create_task(cb.call(slow_probe))
    await entered.wait()

    rejected = 0
    burst = await asyncio.gather(
        *(cb.call(slow_probe) for _ in range(15)),
        return_exceptions=True,
    )
    for item in burst:
        if isinstance(item, CircuitOpenError):
            rejected += 1

    gate.set()
    assert await first == "ok"
    return {
        "name": "half_open_probe_exclusivity",
        "concurrent_arrivals": 16,
        "probes_executed": probe_calls,
        "fast_failed_while_probing": rejected,
        "final_state": cb.state.value,
    }


async def bench_singleflight_cancellation_isolation() -> dict:
    sf: SingleFlight[str] = SingleFlight()
    started = asyncio.Event()
    release = asyncio.Event()
    executions = 0

    async def shared_work() -> str:
        nonlocal executions
        executions += 1
        started.set()
        await release.wait()
        return "shared-result"

    tasks = [asyncio.create_task(sf.execute("key-1", shared_work)) for _ in range(20)]
    await started.wait()
    await asyncio.sleep(0.005)

    for t in tasks[:10]:
        t.cancel()
    cancelled = sum(
        1 for res in await asyncio.gather(*tasks[:10], return_exceptions=True)
        if isinstance(res, asyncio.CancelledError)
    )

    release.set()
    survivors = await asyncio.gather(*tasks[10:])
    assert all(val == "shared-result" for val, _ in survivors)

    return {
        "name": "singleflight_cancellation_isolation",
        "total_callers": 20,
        "cancelled_callers": cancelled,
        "surviving_callers": len(survivors),
        "provider_executions": executions,
    }


async def run_all() -> list[dict]:
    return [
        await bench_circuit_breaker_fast_fail(),
        await bench_half_open_probe_exclusivity(),
        await bench_singleflight_cancellation_isolation(),
    ]


def main() -> None:
    results = asyncio.run(run_all())
    for row in results:
        print(f"=== {row['name']} ===")
        for k, v in row.items():
            if k == "name":
                continue
            print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
