"""Benchmarks the gateway's latency/throughput characteristics with and
without caching, micro-batching, and SingleFlight in-flight deduplication,
using the deterministic MockProvider so results are reproducible without
network access or API costs.

Run:
    python -m benchmarks.latency_bench
    python -m benchmarks.latency_bench --runs 3
    python -m benchmarks.latency_bench --n 200 --window-ms 50 --concurrency 1,4,8 --json results.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import statistics
import time
from pathlib import Path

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


async def run_all(
    n: int = 200,
    window_ms: float = 50.0,
    concurrencies: list[int] | None = None,
) -> list[dict]:
    if concurrencies is None:
        concurrencies = [1, 8]

    scenarios = []
    window_label = f"{window_ms:g}ms"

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

    # 3+. Unique prompts, wide batch window across requested batch_concurrency levels
    for conc in concurrencies:
        provider, call_count = _make_counted_provider()
        gw = Gateway(
            providers=[provider],
            batch_window_ms=window_ms,
            max_batch_size=64,
            batch_concurrency=conc,
        )
        r = await _fire(gw, n, unique_prompts=True, cache=False)
        label = (
            f"unique prompts (wide batch window {window_label}, seq)"
            if conc == 1
            else f"unique prompts (wide {window_label}, concurrency={conc})"
        )
        scenarios.append(
            {
                "scenario": label,
                **r,
                "provider_calls": call_count(),
                **gw._batcher.stats,
            }
        )

    # Final: Sequential repeated prompt -> sub-millisecond memory cache speedup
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


def _build_summary(all_runs: list[list[dict]]) -> list[dict]:
    metrics = ["wall_ms", "throughput_rps", "p50_ms", "p95_ms", "mean_ms"]
    summary = []
    for idx in range(len(all_runs[0])):
        entry: dict = {
            "scenario": all_runs[0][idx]["scenario"],
            "n": all_runs[0][idx]["n"],
            "provider_calls": all_runs[0][idx]["provider_calls"],
        }
        for m in metrics:
            vals = [run[idx][m] for run in all_runs]
            entry[f"{m}_mean"] = round(statistics.mean(vals), 4)
            entry[f"{m}_std"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
        summary.append(entry)
    return summary


def _summarize_runs(summary: list[dict], num_runs: int) -> None:
    print(f"\nMulti-run summary ({num_runs} runs):")
    metrics = ["wall_ms", "throughput_rps", "p50_ms", "p95_ms", "mean_ms"]
    for entry in summary:
        parts = [f"{m}={entry[f'{m}_mean']:.2f}±{entry[f'{m}_std']:.2f}" for m in metrics]
        print(f"  {entry['scenario']}: provider_calls={entry['provider_calls']}; " + ", ".join(parts))


def _parse_concurrencies(raw: str) -> list[int]:
    values = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            val = int(token)
        except ValueError as exc:
            raise SystemExit(f"Invalid --concurrency value: {token!r}") from exc
        if val < 1:
            raise SystemExit("--concurrency values must be >= 1")
        if val not in values:
            values.append(val)
    if not values:
        raise SystemExit("--concurrency must contain at least one integer >= 1")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the AI Systems Lab gateway.")
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of benchmark repetitions to execute (default: 1).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=200,
        help="Number of requests per scenario (default: 200).",
    )
    parser.add_argument(
        "--window-ms",
        type=float,
        default=50.0,
        help="Micro-batch window in milliseconds for wide-window sweep scenarios (default: 50).",
    )
    parser.add_argument(
        "--concurrency",
        type=str,
        default="1,8",
        help="Comma-separated batch_concurrency values for wide-window sweep (default: 1,8).",
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Optional path to write JSON benchmark output (use '-' for stdout only).",
    )
    args = parser.parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be >= 1")
    if args.n < 1:
        raise SystemExit("--n must be >= 1")
    if args.window_ms < 0:
        raise SystemExit("--window-ms must be >= 0")
    concurrencies = _parse_concurrencies(args.concurrency)

    env_info = {
        "python": platform.python_version(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "provider": "MockProvider(base_latency_ms=15, jitter_ms=5)",
    }

    all_runs = [
        asyncio.run(run_all(n=args.n, window_ms=args.window_ms, concurrencies=concurrencies))
        for _ in range(args.runs)
    ]
    summary = _build_summary(all_runs)

    payload = {
        "environment": env_info,
        "parameters": {
            "runs": args.runs,
            "n": args.n,
            "window_ms": args.window_ms,
            "concurrency": concurrencies,
        },
        "runs": all_runs,
        "summary": summary,
    }

    if args.json == "-":
        print(json.dumps(payload, indent=2))
        return

    print(
        f"Environment: Python {env_info['python']} | "
        f"{env_info['system']} {env_info['release']} ({env_info['machine']}) | "
        f"{env_info['provider']}"
    )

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
        _summarize_runs(summary, args.runs)

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON results to {out_path}")


if __name__ == "__main__":
    main()
