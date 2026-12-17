import asyncio

import pytest

from backend.admission import AdmissionBudget
from backend.gateway import Gateway, NoProviderAvailable
from backend.models import CompletionRequest
from backend.providers.base import Provider
from backend.providers.mock_provider import MockProvider


class FailingProvider(Provider):
    name = "failing"

    async def complete(self, messages, *, model, max_tokens, temperature):
        raise RuntimeError("simulated provider outage")

    async def health(self) -> bool:
        return False


async def test_basic_completion():
    gw = Gateway(providers=[MockProvider(base_latency_ms=1, jitter_ms=1)])
    resp = await gw.complete(CompletionRequest(prompt="hello world", model="mock-small"))
    assert resp.provider == "mock"
    assert not resp.cached
    assert resp.output_tokens > 0


async def test_cache_hit_on_repeated_request():
    gw = Gateway(providers=[MockProvider(base_latency_ms=1, jitter_ms=1)])
    req = CompletionRequest(prompt="repeat me", model="mock-small", cache=True)
    first = await gw.complete(req)
    second = await gw.complete(req)
    assert not first.cached
    assert second.cached
    assert second.text == first.text


async def test_cache_disabled_bypasses_cache():
    gw = Gateway(providers=[MockProvider(base_latency_ms=1, jitter_ms=1)])
    req = CompletionRequest(prompt="no cache please", model="mock-small", cache=False)
    first = await gw.complete(req)
    second = await gw.complete(req)
    assert not first.cached
    assert not second.cached


async def test_fallback_to_next_provider_on_failure():
    gw = Gateway(providers=[FailingProvider(), MockProvider(base_latency_ms=1, jitter_ms=1)])
    resp = await gw.complete(CompletionRequest(prompt="fallback test", model="mock-small"))
    assert resp.provider == "mock"


async def test_no_provider_available_raises():
    gw = Gateway(providers=[FailingProvider()])
    with pytest.raises(NoProviderAvailable):
        await gw.complete(CompletionRequest(prompt="doomed", model="mock-small"))


async def test_concurrent_requests_are_batched():
    gw = Gateway(providers=[MockProvider(base_latency_ms=5, jitter_ms=0)], batch_window_ms=20, max_batch_size=32)
    reqs = [CompletionRequest(prompt=f"p{i}", model="mock-small", cache=False) for i in range(10)]
    responses = await asyncio.gather(*(gw.complete(r) for r in reqs))
    assert len(responses) == 10
    assert gw._batcher.stats["batches_executed"] <= 3  # should coalesce, not fire 10 separate batches


async def test_concurrent_duplicate_requests_singleflight():
    gw = Gateway(providers=[MockProvider(base_latency_ms=10, jitter_ms=0)], batch_window_ms=10, max_batch_size=32)
    reqs = [CompletionRequest(prompt="same-prompt", model="mock-small", cache=True) for _ in range(10)]
    responses = await asyncio.gather(*(gw.complete(r) for r in reqs))
    assert len(responses) == 10
    # Exactly one execution executed by the underlying provider
    assert gw._batcher.stats["batches_executed"] == 1
    # 9 requests were deduplicated in-flight
    dedup_count = sum(1 for r in responses if r.deduplicated)
    assert dedup_count == 9


async def test_metrics_recorded():
    gw = Gateway(providers=[MockProvider(base_latency_ms=1, jitter_ms=1)])
    await gw.complete(CompletionRequest(prompt="metric me", model="mock-small"))
    snap = gw.metrics.snapshot()
    assert snap["total_requests"] == 1
    assert snap["requests_by_provider"]["mock"] == 1


async def test_complete_many_all_callers_cancel_before_failure_without_warning():
    started = asyncio.Event()
    release = asyncio.Event()
    about_to_fail = asyncio.Event()
    execution_count = 0
    loop = asyncio.get_running_loop()
    loop_errors = []
    previous_exception_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: loop_errors.append(context))

    class ControlledFailingProvider(Provider):
        name = "controlled-failing"

        async def complete(self, messages, *, model, max_tokens, temperature):
            nonlocal execution_count
            execution_count += 1
            started.set()
            await release.wait()
            about_to_fail.set()
            raise RuntimeError("controlled provider outage")

        async def health(self) -> bool:
            return False

    admission = AdmissionBudget(max_active=4, max_pending=16, max_requests=16)
    gw = Gateway(
        providers=[ControlledFailingProvider()],
        admission=admission,
        batch_window_ms=1.0,
    )
    req = CompletionRequest(prompt="shared batch prompt", model="mock-small", cache=True)

    try:
        batch_caller = asyncio.create_task(gw.complete_many([req, req]))
        await asyncio.wait_for(started.wait(), timeout=1)
        join_caller = asyncio.create_task(gw.complete_many([req]))
        await asyncio.sleep(0)

        batch_caller.cancel()
        join_caller.cancel()
        for caller in (batch_caller, join_caller):
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(caller, timeout=1)

        release.set()
        await asyncio.wait_for(about_to_fail.wait(), timeout=1)

        async def wait_for_cleanup() -> None:
            while gw._singleflight.in_flight_count or admission.active or admission.requests:
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_for_cleanup(), timeout=1)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    finally:
        release.set()
        await gw.aclose()
        loop.set_exception_handler(previous_exception_handler)

    assert execution_count == 1
    assert gw._singleflight.in_flight_count == 0
    assert admission.active == 0
    assert admission.requests == 0
    assert loop_errors == []


def test_gateway_rejects_nonpositive_batch_concurrency():
    with pytest.raises(ValueError, match="batch_concurrency"):
        Gateway(providers=[MockProvider()], batch_concurrency=0)


async def test_gateway_bounded_batch_concurrency():
    active = 0
    peak_active = 0

    class TrackingProvider(Provider):
        name = "tracking"

        async def complete(self, messages, *, model, max_tokens, temperature):
            nonlocal active, peak_active
            active += 1
            peak_active = max(peak_active, active)
            await asyncio.sleep(0.02)
            active -= 1
            return "ok", 1, 1

        async def health(self) -> bool:
            return True

    gw = Gateway(
        providers=[TrackingProvider()],
        batch_window_ms=20,
        max_batch_size=16,
        batch_concurrency=3,
    )
    reqs = [CompletionRequest(prompt=f"p{i}", model="mock-small", cache=False) for i in range(6)]
    responses = await asyncio.gather(*(gw.complete(r) for r in reqs))
    await gw.aclose()

    assert len(responses) == 6
    assert 2 <= peak_active <= 3
