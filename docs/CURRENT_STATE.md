# Current State Baseline

Measurement performed **2026-12-17** on branch `fix/stream-circuit-breaker`
(base commit `5272d8a`, with stream circuit-breaker, retrieval, evaluation,
bounded batch concurrency, fault-injection benchmark, UI polish, CI, deployment
docs, benchmark sweep/JSON flags, eval harness CLI, and optional
`OpenAICompatibleEmbedder` commits applied locally).

## Environment

| Item | Observed value |
|---|---|
| Python | `3.14.6` (`.venv/bin/python`) |
| OS / Arch | `Darwin 27.2.0` (`arm64`) |
| Lint | `.venv/bin/ruff check .` → `All checks passed!` |
| Tests | `.venv/bin/pytest -q` → `556 passed in 7.33s` |
| CI workflow | `.github/workflows/ci.yml` YAML valid; includes `quickstart` and `ai.eval` smoke checks |

CI matrix (`.github/workflows/ci.yml`) targets Python `3.11` and `3.12`; local
checks on Python `3.14.6` do not replace those CI environments.

## Verified Commands

| Command | Status | Observed result |
|---|---|---|
| `.venv/bin/ruff check .` | passed | `All checks passed!` |
| `.venv/bin/pytest -q` | passed | `556 passed in 7.33s` (0 failed, 0 skipped) |
| `.venv/bin/python -m examples.quickstart` | passed | Mock completion (`10.3ms`), sequential cache hit (`0.03ms`), `4/5` concurrent deduplicated (provider called once), 2 chunks indexed, hybrid RAG score `0.0328`. |
| `.venv/bin/python -m ai.eval` | passed | 14-doc / 12-query categorized fixture (`top_k=2`): `vector` MRR `0.9583` / recall `0.9583` / kw `0.8889`, `bm25` MRR `1.0000` / recall `1.0000` / kw `0.9722`, `hybrid` MRR `1.0000` / recall `0.9583` / kw `0.9722`. |
| `.venv/bin/python -m ai.eval.harness` | passed | Offline Gateway + `MockProvider` CLI on `qa_basic.jsonl` (`n=5`, `metric=keyword`, `mean_score=0.2000`, `python-typed` `1.0000`). |
| `.venv/bin/python -m benchmarks.fault_bench` | passed | Circuit-breaker fast-fail `28.18ms → 6.98ms` (`3` failing calls); `HALF_OPEN` probe exclusivity `1/16` (`15` fast-failed, closed); SingleFlight cancellation isolation `10/20` cancelled, `10` survivors succeeded (`1` execution). |
| `.venv/bin/python -m benchmarks.latency_bench --runs 3` | passed | 3-run summary below; `batch_concurrency=8` cut 50ms wide-window wall time from `1,183.05ms` to `156.02ms` (~7.6× faster). Also supports `--n`, `--window-ms`, `--concurrency`, and `--json`. |

## Multi-Run Benchmark Summary (3 Runs)

`MockProvider(base_latency_ms=15, jitter_ms=5)`, `n = 200` per scenario:

| Scenario | Provider calls | Batches | Wall (ms) | Throughput (req/s) | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (unique prompts, no cache) | 200 | 13 | 296.22 ± 1.60 | 675.19 ± 3.63 | 288.42 ± 0.93 | 293.16 ± 1.08 | 283.11 ± 0.61 |
| Concurrent identical (SingleFlight) | 1 | 1 | 50.20 ± 3.55 | 3997.51 ± 283.87 | 39.65 ± 2.89 | 43.46 ± 2.77 | 39.93 ± 2.52 |
| Unique prompts (wide 50ms, seq) | 200 | 4 | 1183.05 ± 13.35 | 169.07 ± 1.90 | 1176.55 ± 14.27 | 1179.34 ± 13.86 | 1132.99 ± 8.47 |
| Unique prompts (wide 50ms, `concurrency=8`) | 200 | 4 | 156.02 ± 2.42 | 1282.13 ± 19.88 | 151.92 ± 1.50 | 152.35 ± 1.54 | 148.68 ± 1.51 |
| Sequential repeated (cache enabled) | 1 | 1 | 40.07 ± 6.68 | 5078.87 ± 786.91 | 0.04 ± 0.02 | 0.07 ± 0.02 | 0.20 ± 0.03 |

## Not Verified in This Environment

- Live external API requests (Anthropic, OpenAI-compatible, Ollama, vLLM).
- Docker image build / Compose startup (Docker daemon not verified here).
- Python `3.11` / `3.12` CI runs for the current uncommitted changes.
