.PHONY: help install fmt lint type test test-all bench bench-md coverage check serve demo docker

PY ?= python

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install:  ## Install in editable mode with all extras
	$(PY) -m pip install -e ".[dev]"

fmt:  ## Format code
	ruff format .
	ruff check --fix .

lint:
	ruff format --check .
	ruff check .

type:
	mypy

test:  ## Fast test suite
	pytest -q -m "not slow"

test-all:  ## Everything, including slow benchmarks
	pytest -q

bench:  ## Accuracy benchmark against synthetic ground truth
	$(PY) -m trenchtwin.bench

bench-md:  ## Run benchmark and write report to docs/BENCHMARK.md
	$(PY) -m trenchtwin.bench --markdown docs/BENCHMARK.md

coverage:  ## Tests with coverage report and gate (floor 84%)
	$(PY) -m pytest -q -m "not slow" --cov --cov-report=term-missing --cov-fail-under=84

check: lint type test  ## What CI runs

serve:  ## API + viewer on http://127.0.0.1:8000
	trenchtwin serve

demo:
	trenchtwin demo --out out

docker:
	docker build -t trenchtwin .
