"""A small evaluation harness: loads JSONL task files (prompt + expected
answer/keywords), runs them through any callable "solver", and scores
results with pluggable metrics (exact match, keyword coverage).

Usage:
    from ai.eval.harness import EvalHarness, exact_match, keyword_coverage

    async def solver(prompt: str) -> str:
        return await my_model.complete(prompt)

    harness = EvalHarness.from_jsonl("ai/eval/tasks/qa_basic.jsonl")
    report = await harness.run(solver, metric=keyword_coverage)
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

Solver = Callable[[str], Awaitable[str]]
Metric = Callable[[str, "Task"], float]


@dataclass
class Task:
    id: str
    prompt: str
    expected: str = ""
    keywords: list[str] = field(default_factory=list)


@dataclass
class TaskResult:
    task_id: str
    prompt: str
    output: str
    score: float


@dataclass
class EvalReport:
    results: list[TaskResult]

    @property
    def mean_score(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.score for r in self.results) / len(self.results)

    def to_dict(self) -> dict:
        return {
            "mean_score": self.mean_score,
            "n_tasks": len(self.results),
            "results": [r.__dict__ for r in self.results],
        }


def exact_match(output: str, task: Task) -> float:
    return 1.0 if output.strip().lower() == task.expected.strip().lower() else 0.0


def keyword_coverage(output: str, task: Task) -> float:
    if not task.keywords:
        return 0.0
    lowered = output.lower()
    hits = sum(1 for kw in task.keywords if kw.lower() in lowered)
    return hits / len(task.keywords)


class EvalHarness:
    def __init__(self, tasks: list[Task]) -> None:
        self.tasks = tasks

    @classmethod
    def from_jsonl(cls, path: str | Path) -> EvalHarness:
        tasks = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tasks.append(
                    Task(
                        id=row["id"],
                        prompt=row["prompt"],
                        expected=row.get("expected", ""),
                        keywords=row.get("keywords", []),
                    )
                )
        return cls(tasks)

    async def run(self, solver: Solver, metric: Metric = keyword_coverage) -> EvalReport:
        results = []
        for task in self.tasks:
            output = await solver(task.prompt)
            score = metric(output, task)
            results.append(TaskResult(task_id=task.id, prompt=task.prompt, output=output, score=score))
        return EvalReport(results=results)


def _run_gateway_cli(
    tasks_path: Path,
    metric_name: str = "keyword",
    model: str = "mock-small",
    temperature: float = 0.0,
    cache: bool = True,
) -> dict:
    import asyncio

    from backend.gateway import Gateway
    from backend.models import CompletionRequest
    from backend.providers.mock_provider import MockProvider

    metrics: dict[str, Metric] = {
        "keyword": keyword_coverage,
        "exact": exact_match,
    }
    metric_fn = metrics[metric_name]

    harness = EvalHarness.from_jsonl(tasks_path)
    gw = Gateway(providers=[MockProvider(base_latency_ms=1, jitter_ms=0)])

    async def solver(prompt: str) -> str:
        resp = await gw.complete(
            CompletionRequest(
                prompt=prompt,
                model=model,
                temperature=temperature,
                cache=cache,
            )
        )
        return resp.text

    report = asyncio.run(harness.run(solver, metric=metric_fn))
    data = report.to_dict()
    data["metric"] = metric_name
    data["model"] = model
    data["tasks_path"] = str(tasks_path)
    return data


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run JSONL eval tasks through the Gateway (MockProvider).")
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path(__file__).resolve().parent / "tasks" / "qa_basic.jsonl",
        help="Path to JSONL eval task file (default: ai/eval/tasks/qa_basic.jsonl).",
    )
    parser.add_argument(
        "--metric",
        choices=["keyword", "exact"],
        default="keyword",
        help="Scoring metric to apply (default: keyword).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mock-small",
        help="Model name to pass to Gateway (default: mock-small).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable Gateway response caching during evaluation.",
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Optional path to write JSON eval report (use '-' for stdout only).",
    )
    args = parser.parse_args()

    payload = _run_gateway_cli(
        tasks_path=args.tasks,
        metric_name=args.metric,
        model=args.model,
        temperature=args.temperature,
        cache=not args.no_cache,
    )

    if args.json == "-":
        print(json.dumps(payload, indent=2))
        return

    print(
        f"Eval harness: {payload['tasks_path']} | metric={payload['metric']} "
        f"| model={payload['model']} | n={payload['n_tasks']} | mean_score={payload['mean_score']:.4f}"
    )
    print("task_id        | score")
    print("----------------------")
    for row in payload["results"]:
        print(f"{row['task_id']:<14} | {row['score']:.4f}")

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON eval report to {out_path}")


if __name__ == "__main__":
    main()
