"""Reproducible multi-parameter experiment suite for empirical systems analysis.

Runs four controlled offline experiments using deterministic MockProvider and
the bundled RAG evaluation fixtures so every figure is 100% reproducible
without external API keys or network access:

  1. Micro-batching window_ms x batch_concurrency trade-off sweep
  2. Duplicate-ratio workload sweep (no cache vs. SingleFlight+cache vs. sequential cache)
  3. Fault-tolerance & resilience characterization (circuit breaker, HALF_OPEN, cancellation)
  4. Retrieval ablation (vector vs. bm25 vs. hybrid RRF across top_k in {1, 2, 3, 5})

Run:
    python -m benchmarks.paper_experiments
    python -m benchmarks.paper_experiments --runs 3 --out benchmarks/results/paper_experiments.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import statistics
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from ai.eval.rag_eval import RAGEvaluator, load_rag_corpus, load_rag_tasks
from backend.gateway import Gateway
from backend.models import CompletionRequest
from backend.providers.mock_provider import MockProvider
from benchmarks.fault_bench import run_all as run_fault_bench
from data.pipeline import Document, RetrievalPipeline


def _make_counted_provider(base_latency_ms: float = 15.0, jitter_ms: float = 5.0):
    provider = MockProvider(base_latency_ms=base_latency_ms, jitter_ms=jitter_ms)
    orig = provider.complete
    calls = 0

    async def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return await orig(*args, **kwargs)

    provider.complete = counted
    return provider, lambda: calls


def _p95(values: list[float]) -> float:
    return statistics.quantiles(values, n=20)[18] if len(values) >= 20 else max(values)


def _mean_std(values: list[float]) -> tuple[float, float]:
    return (
        round(statistics.mean(values), 3),
        round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
    )


async def _study_batch_concurrency(runs: int, n: int = 200) -> list[dict]:
    windows = [10.0, 25.0, 50.0]
    concurrencies = [1, 2, 4, 8]
    rows: list[dict] = []

    for window_ms in windows:
        for conc in concurrencies:
            wall_vals, rps_vals, p50_vals, p95_vals, batch_vals = [], [], [], [], []
            for _ in range(runs):
                provider, call_count = _make_counted_provider()
                gw = Gateway(
                    providers=[provider],
                    batch_window_ms=window_ms,
                    max_batch_size=64,
                    batch_concurrency=conc,
                )

                async def one(i: int, _gw: Gateway = gw) -> float:
                    t0 = time.perf_counter()
                    await _gw.complete(
                        CompletionRequest(prompt=f"sweep-prompt-{i}", model="mock-small", cache=False)
                    )
                    return (time.perf_counter() - t0) * 1000

                w0 = time.perf_counter()
                lats = await asyncio.gather(*(one(i) for i in range(n)))
                wall_ms = (time.perf_counter() - w0) * 1000
                wall_vals.append(wall_ms)
                rps_vals.append(n / (wall_ms / 1000))
                p50_vals.append(statistics.median(lats))
                p95_vals.append(_p95(lats))
                batch_vals.append(gw._batcher.stats["batches_executed"])
                assert call_count() == n

            w_m, w_s = _mean_std(wall_vals)
            r_m, r_s = _mean_std(rps_vals)
            p50_m, p50_s = _mean_std(p50_vals)
            p95_m, p95_s = _mean_std(p95_vals)
            rows.append(
                {
                    "window_ms": window_ms,
                    "batch_concurrency": conc,
                    "n": n,
                    "batches_executed_mean": round(statistics.mean(batch_vals), 2),
                    "wall_ms_mean": w_m,
                    "wall_ms_std": w_s,
                    "throughput_rps_mean": r_m,
                    "throughput_rps_std": r_s,
                    "p50_ms_mean": p50_m,
                    "p50_ms_std": p50_s,
                    "p95_ms_mean": p95_m,
                    "p95_ms_std": p95_s,
                }
            )
    return rows


def _build_prompts(n: int, dup_ratio: float) -> list[str]:
    n_dup = round(n * dup_ratio)
    n_uniq = n - n_dup
    return ["hot-shared-prompt"] * n_dup + [f"unique-prompt-{i}" for i in range(n_uniq)]


async def _study_duplicate_ratio(runs: int, n: int = 200) -> list[dict]:
    ratios = [0.0, 0.25, 0.50, 0.75, 0.90, 0.99]
    rows: list[dict] = []

    for ratio in ratios:
        prompts = _build_prompts(n, ratio)
        for mode in ("no_cache", "cache_and_singleflight"):
            use_cache = mode == "cache_and_singleflight"
            wall_vals, rps_vals, p50_vals, p95_vals = [], [], [], []
            call_vals, dedup_vals, hit_vals = [], [], []

            for _ in range(runs):
                provider, call_count = _make_counted_provider()
                gw = Gateway(
                    providers=[provider],
                    batch_window_ms=10.0,
                    max_batch_size=16,
                    batch_concurrency=4,
                )

                async def one(p: str, _gw: Gateway = gw, _cache: bool = use_cache) -> float:
                    t0 = time.perf_counter()
                    await _gw.complete(CompletionRequest(prompt=p, model="mock-small", cache=_cache))
                    return (time.perf_counter() - t0) * 1000

                w0 = time.perf_counter()
                lats = await asyncio.gather(*(one(p) for p in prompts))
                wall_ms = (time.perf_counter() - w0) * 1000
                snap = gw.metrics.snapshot()

                wall_vals.append(wall_ms)
                rps_vals.append(n / (wall_ms / 1000))
                p50_vals.append(statistics.median(lats))
                p95_vals.append(_p95(lats))
                call_vals.append(float(call_count()))
                dedup_vals.append(float(snap["deduplicated_requests"]))
                hit_vals.append(float(snap["cache_hits"]))

            w_m, w_s = _mean_std(wall_vals)
            r_m, r_s = _mean_std(rps_vals)
            p50_m, _ = _mean_std(p50_vals)
            p95_m, _ = _mean_std(p95_vals)
            c_m, _ = _mean_std(call_vals)
            d_m, _ = _mean_std(dedup_vals)
            h_m, _ = _mean_std(hit_vals)
            rows.append(
                {
                    "duplicate_ratio": ratio,
                    "mode": mode,
                    "n": n,
                    "provider_calls_mean": c_m,
                    "call_reduction_pct": round((1 - c_m / n) * 100, 2),
                    "deduplicated_mean": d_m,
                    "cache_hits_mean": h_m,
                    "wall_ms_mean": w_m,
                    "wall_ms_std": w_s,
                    "throughput_rps_mean": r_m,
                    "throughput_rps_std": r_s,
                    "p50_ms_mean": p50_m,
                    "p95_ms_mean": p95_m,
                }
            )
    return rows


async def _study_fault_tolerance(runs: int) -> dict:
    raw_runs = [{row["name"]: row for row in await run_fault_bench()} for _ in range(runs)]
    pre = [r["circuit_breaker_fast_fail"]["pre_trip_mean_ms"] for r in raw_runs]
    post = [r["circuit_breaker_fast_fail"]["post_trip_mean_ms"] for r in raw_runs]
    pre_m, pre_s = _mean_std(pre)
    post_m, post_s = _mean_std(post)
    return {
        "runs": runs,
        "circuit_breaker_fast_fail": {
            "failing_provider_calls": raw_runs[0]["circuit_breaker_fast_fail"]["failing_provider_calls"],
            "pre_trip_mean_ms": pre_m,
            "pre_trip_std_ms": pre_s,
            "post_trip_mean_ms": post_m,
            "post_trip_std_ms": post_s,
            "speedup_ratio": round(pre_m / max(post_m, 0.001), 2),
        },
        "half_open_probe_exclusivity": raw_runs[0]["half_open_probe_exclusivity"],
        "singleflight_cancellation_isolation": raw_runs[0]["singleflight_cancellation_isolation"],
    }


def _study_rag_ablation() -> dict:
    corpus_rows = load_rag_corpus()
    tasks = load_rag_tasks()
    docs = [
        Document(id=row["id"], text=row["text"], metadata=row.get("metadata", {}))
        for row in corpus_rows
    ]
    pipeline = RetrievalPipeline(dim=256, chunk_size=80)
    pipeline.ingest(docs)
    evaluator = RAGEvaluator(tasks)

    rows = []
    for top_k in (1, 2, 3, 5):
        for mode in ("vector", "bm25", "hybrid"):
            eval_results = []
            by_cat: dict[str, list[float]] = defaultdict(list)
            for task in tasks:
                hits = pipeline.query(task.question, top_k=top_k, mode=mode)
                ids = [h.metadata.get("source_id", "") for h in hits]
                contexts = [h.text for h in hits]
                answer = " ".join(contexts[:1])
                res = evaluator.evaluate_result(task, ids, contexts, answer)
                eval_results.append(res)
                by_cat[task.category or "general"].append(res.context_recall)
            summary = evaluator.evaluate_all(eval_results)
            rows.append(
                {
                    "top_k": top_k,
                    "mode": mode,
                    "n_queries": summary.n_tasks,
                    "precision_mrr": round(summary.mean_context_precision, 4),
                    "context_recall": round(summary.mean_context_recall, 4),
                    "keyword_coverage": round(summary.mean_keyword_coverage, 4),
                    "faithfulness": round(summary.mean_faithfulness, 4),
                    "by_category": {
                        cat: round(sum(vals) / len(vals), 4)
                        for cat, vals in sorted(by_cat.items())
                    },
                }
            )
    return {
        "n_docs": len(docs),
        "n_queries": len(tasks),
        "embedder": "HashedTfidfEmbedder(dim=256, chunk_size=80)",
        "results": rows,
    }


async def run_all(runs: int = 3, n: int = 200) -> dict:
    print(f"Running Study 1/4: batch window x concurrency sweep (runs={runs}, n={n})...")
    s1 = await _study_batch_concurrency(runs=runs, n=n)
    print(f"Running Study 2/4: duplicate-ratio ablation (runs={runs}, n={n})...")
    s2 = await _study_duplicate_ratio(runs=runs, n=n)
    print(f"Running Study 3/4: fault-tolerance characterization (runs={runs})...")
    s3 = await _study_fault_tolerance(runs=runs)
    print("Running Study 4/4: RAG retrieval ablation (top_k in {1,2,3,5})...")
    s4 = _study_rag_ablation()

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "provider": "MockProvider(base_latency_ms=15.0, jitter_ms=5.0)",
        },
        "study_1_batch_concurrency": s1,
        "study_2_duplicate_ratio": s2,
        "study_3_fault_tolerance": s3,
        "study_4_rag_ablation": s4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible empirical experiments for paper reporting.")
    parser.add_argument("--runs", type=int, default=3, help="Repetitions per experiment (default: 3).")
    parser.add_argument("--n", type=int, default=200, help="Requests per latency scenario (default: 200).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/results/paper_experiments.json"),
        help="Path to write JSON results.",
    )
    args = parser.parse_args()
    if args.runs < 1 or args.n < 1:
        raise SystemExit("--runs and --n must be >= 1")

    results = asyncio.run(run_all(runs=args.runs, n=args.n))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote experiment results to {args.out}")


if __name__ == "__main__":
    main()
