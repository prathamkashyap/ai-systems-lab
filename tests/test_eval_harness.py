"""Tests for the offline evaluation harness and its Gateway CLI runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai.eval.harness import EvalHarness, Task, _run_gateway_cli, exact_match, keyword_coverage


def test_exact_match_case_and_whitespace() -> None:
    task = Task(id="t1", prompt="Capital?", expected="Paris", keywords=["Paris"])
    assert exact_match("  paris  ", task) == 1.0
    assert exact_match("London", task) == 0.0


def test_keyword_coverage() -> None:
    task = Task(id="t2", prompt="HTTP?", keywords=["HyperText", "Transfer", "Protocol"])
    assert keyword_coverage("Hypertext Transfer Protocol", task) == 1.0
    assert keyword_coverage("Transfer", task) == pytest.approx(1 / 3)
    assert keyword_coverage("none", task) == 0.0
    assert keyword_coverage("anything", Task(id="t3", prompt="empty")) == 0.0


def test_gateway_cli_default_tasks_offline() -> None:
    tasks_path = Path("ai/eval/tasks/qa_basic.jsonl")
    payload = _run_gateway_cli(tasks_path=tasks_path, metric_name="keyword", model="mock-small", temperature=0.0)
    assert payload["n_tasks"] == 5
    assert payload["metric"] == "keyword"
    assert payload["model"] == "mock-small"
    assert len(payload["results"]) == 5
    assert 0.0 <= payload["mean_score"] <= 1.0


def test_gateway_cli_custom_jsonl(tmp_path: Path) -> None:
    tasks_file = tmp_path / "custom.jsonl"
    tasks_file.write_text(
        json.dumps({"id": "echo-1", "prompt": "alpha beta", "keywords": ["alpha", "beta"]}) + "\n",
        encoding="utf-8",
    )
    payload = _run_gateway_cli(tasks_path=tasks_file, metric_name="keyword", cache=False)
    assert payload["n_tasks"] == 1
    assert payload["results"][0]["score"] == 1.0


def test_from_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    tasks_file = tmp_path / "blanks.jsonl"
    tasks_file.write_text(
        "\n" + json.dumps({"id": "a", "prompt": "hi", "expected": "hi"}) + "\n\n",
        encoding="utf-8",
    )
    harness = EvalHarness.from_jsonl(tasks_file)
    assert len(harness.tasks) == 1
    assert harness.tasks[0].id == "a"
