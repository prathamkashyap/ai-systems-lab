"""Benchmarks the gateway's latency/throughput characteristics with and
without caching, micro-batching, and SingleFlight in-flight deduplication,
using the deterministic MockProvider so results are reproducible without
network access or API costs.

Run:
    python -m benchmarks.latency_bench
    python -m benchmarks.latency_bench --runs 3
"""

from __future__ import annotations

import argparse
import asyncio
import platform
import statistics
import time

from backend.gateway import Gateway
from backend.models import CompletionRequest
from backend.providers.mock_provider import MockProvider


def _make_counted_provider(base_latency_ms: float = 15, jitter_ms: float = 5):
    provider = MockProvider(base_latency_ms=base_latency_ms, jitter_ms=jitter_ms)
    actual_complete = provider.complete
    calls = 0

    async def counted_complete(*args, **kwargs):
        nonlocal calls
        calls += 1
        return await actual_complete(*args, **kwargs)

    provider.complete = counted_complete
    return provider, lambda: calls


async def _fire(gateway: Gateway, n: int, unique_prompts: bool, cache: bool) -> dict:
    async def one(i: int) -> float:
        prompt = f"prompt-{i}" if unique_prompts else "prompt-shared"
        start = time.perf_counter()
        await gateway.complete(CompletionRequest(prompt=prompt, model="mock-small", cache=cache))
        return (time.perf_counter() - start) * 1000

    wall_start = time.perf_counter()
    latencies = await asyncio.gather(*(one(i) for i in range(n)))
    wall_ms = (time.perf_counter() - wall_start) * 1000
    return {
        "n": n,
        "wall_ms": wall_ms,
        "throughput_rps": n / (wall_ms / 1000),
        "p50_ms": statistics.median(latencies),
        "p95_ms": statistics.quantiles(latencies, n=20)[18] if n >= 20 else max(latencies),
        "mean_ms": statistics.mean(latencies),
    }


async def run_all() -> list[dict]:
    scenarios = []
    n = 200

    # 1. Baseline: No caching, unique prompts (independent batches)
    provider, call_count = _make_counted_provider()
    gw = Gateway(providers=[provider], batch_window_ms=10, max_batch_size=16)
    r = await _fire(gw, n, unique_prompts=True, cache=False)
    scenarios.append(
        {
            "scenario": "baseline (unique prompts, no cache)",
            **r,
            "provider_calls": call_count(),
            **gw._batcher.stats,
        }
    )

    # 2. Concurrent identical prompts WITH SingleFlight request deduplication
    provider, call_count = _make_counted_provider()
    gw = Gateway(providers=[provider], batch_window_ms=10, max_batch_size=16)
    r = await _fire(gw, n, unique_prompts=False, cache=True)
    snap = gw.metrics.snapshot()
    scenarios.append(
        {
            "scenario": "concurrent identical prompts (SingleFlight enabled)",
            **r,
            "provider_calls": call_count(),
            "deduplicated_requests": snap["deduplicated_requests"],
            "deduplication_rate": f"{snap['deduplication_rate'] * 100:.1f}%",
            "batches_executed": gw._batcher.stats["batches_executed"],
        }
    )

    # 3. Unique prompts, large batch window (sequential flush, concurrency=1)
    provider, call_count = _make_counted_provider()
    gw = Gateway(
        providers=[provider],
        batch_window_ms=50,
        max_batch_size=64,
        batch_concurrency=1,
    )
    r = await _fire(gw, n, unique_prompts=True, cache=False)
    scenarios.append(
        {
            "scenario": "unique prompts (wide batch window 50ms, seq)",
            **r,
            "provider_calls": call_count(),
            **gw._batcher.stats,
        }
    )

    # 4. Unique prompts, large batch window with bounded concurrent flush
    provider, call_count = _make_counted_provider()
    gw = Gateway(
        providers=[provider],
        batch_window_ms=50,
        max_batch_size=64,
        batch_concurrency=8,
    )
    r = await _fire(gw, n, unique_prompts=True, cache=False)
    scenarios.append(
        {
            "scenario": "unique prompts (wide 50ms, concurrency=8)",
            **r,
            "provider_calls": call_count(),
            **gw._batcher.stats,
        }
    )

    # 4. Sequential repeated prompt -> sub-millisecond memory cache speedup
    provider, call_count = _make_counted_provider()
    gw = Gateway(providers=[provider], batch_window_ms=10, max_batch_size=16)
    latencies = []
    seq_start = time.perf_counter()
    for _ in range(n):
        start = time.perf_counter()
        await gw.complete(CompletionRequest(prompt="prompt-shared", model="mock-small", cache=True))
        latencies.append((time.perf_counter() - start) * 1000)
    wall_ms = (time.perf_counter() - seq_start) * 1000
    scenarios.append(
        {
            "scenario": "repeated prompt (sequential cache hits)",
            "n": n,
            "wall_ms": wall_ms,
            "throughput_rps": n / (wall_ms / 1000),
            "p50_ms": statistics.median(latencies),
            "p95_ms": statistics.quantiles(latencies, n=20)[18] if n >= 20 else max(latencies),
            "mean_ms": statistics.mean(latencies),
            "provider_calls": call_count(),
            "cache_hit_rate": f"{gw.cache.hit_rate * 100:.1f}%",
        }
    )

    return scenarios


def print_table(rows: list[dict]) -> None:
    cols = [
        "scenario",
        "n",
        "wall_ms",
        "throughput_rps",
        "p50_ms",
        "p95_ms",
        "mean_ms",
        "provider_calls",
    ]
    widths = {
        c: max(
            len(c),
            *(
                len(f"{row.get(c, ''):.2f}" if isinstance(row.get(c), float) else str(row.get(c, "")))
                for row in rows
            ),
        )
        for c in cols
    }

    def fmt(v) -> str:
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    header = " | ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for row in rows:
        print(" | ".join(fmt(row.get(c, "")).ljust(widths[c]) for c in cols))


def _summarize_runs(all_runs: list[list[dict]]) -> None:
    print(f"\nMulti-run summary ({len(all_runs)} runs):")
    metrics = ["wall_ms", "throughput_rps", "p50_ms", "p95_ms", "mean_ms"]
    for idx in range(len(all_runs[0])):
        name = all_runs[0][idx]["scenario"]
        parts = []
        for m in metrics:
            vals = [run[idx][m] for run in all_runs]
            mean_val = statistics.mean(vals)
            std_val = statistics.stdev(vals) if len(vals) > 1 else 0.0
            parts.append(f"{m}={mean_val:.2f}±{std_val:.2f}")
        calls = all_runs[0][idx]["provider_calls"]
        print(f"  {name}: provider_calls={calls}; " + ", ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the AI Systems Lab gateway.")
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of benchmark repetitions to execute (default: 1).",
    )
    args = parser.parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be >= 1")

    print(
        f"Environment: Python {platform.python_version()} | "
        f"{platform.system()} {platform.release()} ({platform.machine()}) | "
        "MockProvider(base_latency_ms=15, jitter_ms=5)"
    )

    all_runs = [asyncio.run(run_all()) for _ in range(args.runs)]
    for run_idx, results in enumerate(all_runs, start=1):
        if args.runs > 1:
            print(f"\nRun {run_idx}/{args.runs}:")
        print_table(results)
        for row in results:
            extra = {
                k: v
                for k, v in row.items()
                if k
                not in {
                    "scenario",
                    "n",
                    "wall_ms",
                    "throughput_rps",
                    "p50_ms",
                    "p95_ms",
                    "mean_ms",
                    "provider_calls",
                }
            }
            if extra:
                print(f"  {row['scenario']}: {extra}")

    if args.runs > 1:
        _summarize_runs(all_runs)


if __name__ == "__main__":
    main()
