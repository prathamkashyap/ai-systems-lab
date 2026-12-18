.PHONY: install test lint fmt check verify paper-verify run demo bench eval quickstart docker-build docker-up clean

install:
	pip install -e ".[dev]"

test:
	pytest -v

lint:
	ruff check .

fmt:
	ruff check . --fix

check: lint test

verify:
	ruff check .
	pytest -q
	python -m examples.quickstart
	python -m ai.eval

paper-verify:
	python scripts/verify_paper_archive.py

run:
	uvicorn backend.main:app --reload

demo:
	AI_SYSTEMS_LAB_MODE=public-demo uvicorn backend.main:app --host 0.0.0.0 --port 8000 --no-proxy-headers --timeout-graceful-shutdown 6

bench:
	python -m benchmarks.latency_bench

fault-bench:
	python -m benchmarks.fault_bench

eval:
	python -m ai.eval

quickstart:
	python -m examples.quickstart

docker-build:
	docker build -f infrastructure/Dockerfile -t ai-systems-lab .

docker-up:
	docker compose -f infrastructure/docker-compose.yml up --build

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
