.PHONY: install fmt lint type test test-all bench check serve demo docker

PY ?= python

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

check: lint type test  ## What CI runs

serve:  ## API + viewer on http://127.0.0.1:8000
	trenchtwin serve

demo:
	trenchtwin demo --out out

docker:
	docker build -t trenchtwin .
