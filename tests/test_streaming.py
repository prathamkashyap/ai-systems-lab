import asyncio
import time
from contextlib import aclosing

import pytest

from backend.admission import AdmissionBudget
from backend.circuit_breaker import CircuitState
from backend.gateway import Gateway, NoProviderAvailable
from backend.models import CompletionRequest
from backend.providers.base import Provider
from backend.providers.mock_provider import MockProvider


class ControlledStreamProvider(Provider):
    def __init__(self, name: str = "controlled") -> None:
        self.name = name
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.finalized = 0
        self.started = asyncio.Event()
        self.allow_first = asyncio.Event()
        self.allow_rest = asyncio.Event()
        self.cleanup = asyncio.Event()
        self.cleanup.set()
        self.stopped = asyncio.Event()
        self.cancellations: asyncio.Queue[None] = asyncio.Queue(maxsize=16)
        self.chunks_to_yield: list[str] = ["chunk-1 ", "chunk-2"]
        self.fail_before_first: Exception | None = None
        self.fail_after_first: Exception | None = None

    async def complete(self, messages, *, model, max_tokens, temperature):
        return "ok", 1, 1

    async def health(self) -> bool:
        return True

    async def stream_complete(self, messages, *, model, max_tokens, temperature):
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.started.set()
        try:
            await self.allow_first.wait()
            if self.fail_before_first is not None:
                raise self.fail_before_first
            yield self.chunks_to_yield[0]
            await self.allow_rest.wait()
            if self.fail_after_first is not None:
                raise self.fail_after_first
            for chunk in self.chunks_to_yield[1:]:
                yield chunk
        except asyncio.CancelledError:
            self.cancellations.put_nowait(None)
            while not self.cleanup.is_set():
                try:
                    await self.cleanup.wait()
                except asyncio.CancelledError:
                    self.cancellations.put_nowait(None)
            raise
        finally:
            self.finalized += 1
            self.active -= 1
            self.stopped.set()


def _expire_breaker(cb) -> None:
    cb._last_state_change = time.monotonic() - cb.recovery_timeout - 1


async def test_streaming_completion():
    gw = Gateway(providers=[MockProvider(base_latency_ms=1, jitter_ms=1)])
    chunks = []
    async for chunk in gw.stream_complete(
        CompletionRequest(prompt="test stream", model="mock-small", stream=True)
    ):
        chunks.append(chunk)

    assert len(chunks) > 1
    joined = "".join(chunks)
    assert "[mock:mock-small" in joined
    assert "echoing" in joined


async def test_streaming_failures_trip_circuit_and_open_circuit_blocks_provider():
    primary = ControlledStreamProvider("primary")
    primary.allow_first.set()
    primary.fail_before_first = RuntimeError("stream boom")

    gw = Gateway(providers=[primary], circuit_failure_threshold=2, circuit_recovery_timeout=60.0)
    cb = gw._circuit_breakers["primary"]
    req = CompletionRequest(prompt="fail stream", model="mock-small", stream=True)

    for _ in range(2):
        with pytest.raises(NoProviderAvailable):
            async for _ in gw.stream_complete(req):
                pass

    assert cb.state == CircuitState.OPEN
    assert primary.calls == 2
    assert primary.finalized == 2

    # OPEN circuit must fast-fail without invoking primary again.
    with pytest.raises(NoProviderAvailable):
        async for _ in gw.stream_complete(req):
            pass
    assert primary.calls == 2


async def test_streaming_fallback_when_primary_fails_before_first_chunk():
    primary = ControlledStreamProvider("primary")
    primary.allow_first.set()
    primary.fail_before_first = RuntimeError("connect failed")
    fallback = MockProvider(base_latency_ms=0, jitter_ms=0)

    gw = Gateway(providers=[primary, fallback], circuit_failure_threshold=2)
    chunks = [
        chunk
        async for chunk in gw.stream_complete(
            CompletionRequest(prompt="fallback stream", model="mock-small", stream=True)
        )
    ]
    assert "[mock:mock-small" in "".join(chunks)
    assert primary.calls == 1
    assert primary.finalized == 1
    assert gw._circuit_breakers["primary"]._consecutive_failures == 1
    assert gw.metrics.snapshot()["errors"] == 0


async def test_streaming_failure_after_partial_output_does_not_fallback():
    primary = ControlledStreamProvider("primary")
    primary.allow_first.set()
    primary.allow_rest.set()
    primary.fail_after_first = RuntimeError("mid-stream reset")
    fallback = ControlledStreamProvider("fallback")
    fallback.allow_first.set()
    fallback.allow_rest.set()

    gw = Gateway(providers=[primary, fallback], circuit_failure_threshold=2)
    received = []
    with pytest.raises(RuntimeError, match="mid-stream reset"):
        async for chunk in gw.stream_complete(
            CompletionRequest(prompt="partial stream", model="mock-small", stream=True)
        ):
            received.append(chunk)

    assert received == ["chunk-1 "]
    assert fallback.calls == 0
    assert primary.finalized == 1
    assert gw._circuit_breakers["primary"]._consecutive_failures == 1
    assert gw.metrics.snapshot()["errors"] == 1


async def test_streaming_records_success_only_after_exhaustion():
    primary = ControlledStreamProvider("primary")
    primary.allow_first.set()
    gw = Gateway(
        providers=[primary],
        circuit_failure_threshold=1,
        circuit_recovery_timeout=60.0,
    )
    cb = gw._circuit_breakers["primary"]
    cb.half_open_success_threshold = 1
    cb._state = CircuitState.OPEN
    cb._consecutive_failures = 1
    _expire_breaker(cb)
    assert cb.state == CircuitState.HALF_OPEN

    gen = gw.stream_complete(CompletionRequest(prompt="probe", model="mock-small", stream=True))
    first = await anext(gen)
    assert first == "chunk-1 "
    # Still mid-stream: HALF_OPEN probe must still be in flight and NOT closed yet.
    assert cb._half_open_probe_in_flight is True
    assert cb.state == CircuitState.HALF_OPEN

    primary.allow_rest.set()
    rest = [chunk async for chunk in gen]
    assert rest == ["chunk-2"]
    assert cb.state == CircuitState.CLOSED
    assert cb._half_open_probe_in_flight is False
    assert primary.finalized == 1


async def test_half_open_streaming_is_exclusive_and_concurrent_streams_fall_back():
    primary = ControlledStreamProvider("primary")
    fallback = ControlledStreamProvider("fallback")
    fallback.allow_first.set()
    fallback.allow_rest.set()

    gw = Gateway(providers=[primary, fallback], circuit_failure_threshold=1, circuit_recovery_timeout=60.0)
    cb = gw._circuit_breakers["primary"]
    cb.half_open_success_threshold = 2
    cb._state = CircuitState.OPEN
    cb._consecutive_failures = 1
    _expire_breaker(cb)

    probe_gen = gw.stream_complete(CompletionRequest(prompt="probe", model="mock-small", stream=True))
    probe_task = asyncio.create_task(anext(probe_gen))
    await asyncio.wait_for(primary.started.wait(), timeout=1)

    # Concurrent stream while HALF_OPEN probe is active must not enter primary.
    concurrent_chunks = [
        chunk
        async for chunk in gw.stream_complete(
            CompletionRequest(prompt="concurrent", model="mock-small", stream=True)
        )
    ]
    assert concurrent_chunks == ["chunk-1 ", "chunk-2"]
    assert primary.calls == 1
    assert primary.max_active == 1
    assert fallback.calls == 1
    assert cb._consecutive_failures == 1

    primary.allow_first.set()
    primary.allow_rest.set()
    assert await asyncio.wait_for(probe_task, timeout=1) == "chunk-1 "
    assert [chunk async for chunk in probe_gen] == ["chunk-2"]
    assert cb.state == CircuitState.HALF_OPEN  # threshold=2 requires a second probe

    second_chunks = [
        chunk
        async for chunk in gw.stream_complete(
            CompletionRequest(prompt="probe-2", model="mock-small", stream=True)
        )
    ]
    assert second_chunks == ["chunk-1 ", "chunk-2"]
    assert primary.calls == 2
    assert primary.max_active == 1
    assert cb.state == CircuitState.CLOSED


async def test_failed_half_open_stream_reopens_circuit():
    primary = ControlledStreamProvider("primary")
    primary.allow_first.set()
    primary.fail_before_first = RuntimeError("probe stream failed")

    gw = Gateway(providers=[primary], circuit_failure_threshold=1, circuit_recovery_timeout=60.0)
    cb = gw._circuit_breakers["primary"]
    cb._state = CircuitState.OPEN
    cb._consecutive_failures = 1
    _expire_breaker(cb)

    with pytest.raises(NoProviderAvailable):
        async for _ in gw.stream_complete(
            CompletionRequest(prompt="probe", model="mock-small", stream=True)
        ):
            pass

    assert cb.state == CircuitState.OPEN
    assert cb._half_open_probe_in_flight is False
    assert cb._consecutive_failures == 2
    assert primary.finalized == 1


async def test_cancelled_and_interrupted_streams_do_not_count_as_failure_or_success():
    primary = ControlledStreamProvider("primary")
    gw = Gateway(providers=[primary], circuit_failure_threshold=1, circuit_recovery_timeout=60.0)
    cb = gw._circuit_breakers["primary"]

    # 1. Task cancellation before first chunk does not trip CLOSED circuit.
    gen = gw.stream_complete(CompletionRequest(prompt="cancel", model="mock-small", stream=True))
    task = asyncio.create_task(anext(gen))
    await asyncio.wait_for(primary.started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)
    await gen.aclose()

    assert cb.state == CircuitState.CLOSED
    assert cb._consecutive_failures == 0
    assert primary.finalized == 1

    # 2. Early break / close after first chunk does not record HALF_OPEN success.
    cb._state = CircuitState.OPEN
    cb._consecutive_failures = 1
    _expire_breaker(cb)
    cb.half_open_success_threshold = 1
    primary.allow_first.set()

    gen2 = gw.stream_complete(CompletionRequest(prompt="interrupt", model="mock-small", stream=True))
    async with aclosing(gen2):
        assert await anext(gen2) == "chunk-1 "

    assert cb.state == CircuitState.HALF_OPEN
    assert cb._consecutive_successes == 0
    assert cb._consecutive_failures == 1
    assert cb._half_open_probe_in_flight is False
    assert primary.finalized == 2


async def test_repeated_cancellation_retains_half_open_probe_until_stream_cleanup_finishes():
    async with asyncio.timeout(2):
        primary = ControlledStreamProvider("primary")
        primary.cleanup.clear()
        gw = Gateway(providers=[primary], circuit_failure_threshold=1, circuit_recovery_timeout=60.0)
        cb = gw._circuit_breakers["primary"]
        cb.half_open_success_threshold = 1
        cb._state = CircuitState.OPEN
        cb._consecutive_failures = 1
        _expire_breaker(cb)

        gen = gw.stream_complete(CompletionRequest(prompt="cleanup", model="mock-small", stream=True))
        task = asyncio.create_task(anext(gen))
        try:
            await primary.started.wait()
            for _ in range(3):
                task.cancel()
                await primary.cancellations.get()
                assert primary.active == 1
                assert cb._half_open_probe_in_flight is True
                with pytest.raises(NoProviderAvailable):
                    async for _ in gw.stream_complete(
                        CompletionRequest(prompt="blocked", model="mock-small", stream=True)
                    ):
                        pass

            primary.cleanup.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            await gen.aclose()

            assert primary.active == 0
            assert primary.finalized == 1
            assert cb._half_open_probe_in_flight is False
            assert cb.state == CircuitState.HALF_OPEN
            assert cb._consecutive_failures == 1
        finally:
            primary.cleanup.set()
            primary.allow_first.set()
            primary.allow_rest.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await gen.aclose()


@pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
async def test_public_demo_stream_admission_and_breaker_lifecycle(outcome):
    async with asyncio.timeout(2):
        primary = ControlledStreamProvider("primary")
        budget = AdmissionBudget(max_active=2, max_pending=0, max_requests=4, stream_timeout_s=5.0)
        gw = Gateway(providers=[primary], admission=budget, circuit_failure_threshold=1)
        cb = gw._circuit_breakers["primary"]
        req = CompletionRequest(prompt=f"public-{outcome}", model="mock-small", stream=True)

        if outcome == "success":
            primary.allow_first.set()
            primary.allow_rest.set()
            stream = gw.open_stream(req)
            chunks = [chunk async for chunk in stream]
            await stream.aclose()
            assert chunks == ["chunk-1 ", "chunk-2"]
            assert cb.state == CircuitState.CLOSED
        elif outcome == "failure":
            primary.allow_first.set()
            primary.fail_before_first = RuntimeError("public failure")
            stream = gw.open_stream(req)
            with pytest.raises(NoProviderAvailable):
                async for _ in stream:
                    pass
            await stream.aclose()
            assert cb.state == CircuitState.OPEN
        else:
            stream = gw.open_stream(req)
            step = asyncio.create_task(anext(stream))
            await primary.started.wait()
            await budget.close_streams()
            with pytest.raises((asyncio.CancelledError, StopAsyncIteration)):
                await step
            assert cb.state == CircuitState.CLOSED
            assert cb._consecutive_failures == 0

        assert primary.finalized == 1
        assert (budget.active, budget.pending, budget.requests) == (0, 0, 0)
        await gw.aclose()


async def test_streaming_works_when_provider_has_no_circuit_breaker():
    provider = MockProvider(base_latency_ms=0, jitter_ms=0)
    gw = Gateway(providers=[provider])
    gw._circuit_breakers.clear()

    chunks = [
        chunk
        async for chunk in gw.stream_complete(
            CompletionRequest(prompt="no breaker", model="mock-small", stream=True)
        )
    ]
    assert "[mock:mock-small" in "".join(chunks)
