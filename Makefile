# TrenchTwin developer tasks. Run `make help` for a list.

VENV   ?= .venv
# First interpreter >= 3.10 on PATH; a bare `python3` is 3.9 on a stock macOS. Override: make install PYTHON=...
PYTHON ?= $(shell for p in python3.12 python3.11 python3.10 python3; do \
	command -v $$p >/dev/null 2>&1 && $$p -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null \
	&& { echo $$p; break; }; done)
BIN    := $(VENV)/bin
IMAGE  ?= trenchtwin
TAG    ?= latest
OUT    ?= out/demo
HOST   ?= 127.0.0.1
PORT   ?= 8000

.DEFAULT_GOAL := help
.PHONY: help install test lint demo sample serve benchmark docker clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "} {printf "  %-10s %s\n", $$1, $$2}'

$(BIN)/python:
	@test -n "$(PYTHON)" || { echo "error: TrenchTwin needs Python >= 3.10 and none was found on PATH." >&2; \
	  echo "       Install one (for example 'uv python install 3.12') or run: make install PYTHON=/path/to/python3.12" >&2; exit 1; }
	$(PYTHON) -m venv $(VENV)

install: $(BIN)/python ## Create .venv and install the package with dev extras (editable)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -e ".[dev]"

test: ## Run the test suite
	$(BIN)/pytest

lint: ## Run ruff
	$(BIN)/ruff check .

demo: ## Run the synthetic demo scene end to end (output dir: OUT, default out/demo)
	$(BIN)/trenchtwin demo --out $(OUT)

sample: ## Regenerate viewer/sample/viewer_data.json from the current pipeline
	$(BIN)/python scripts/make_viewer_sample.py

serve: ## Start the REST API (HOST, PORT; default 127.0.0.1:8000)
	$(BIN)/trenchtwin serve --host $(HOST) --port $(PORT)

benchmark: ## Run the accuracy benchmark and write docs/BENCHMARK.md
	$(BIN)/python benchmarks/run_benchmark.py

docker: ## Build the Docker image (IMAGE:TAG, default trenchtwin:latest)
	docker build -t $(IMAGE):$(TAG) .

clean: ## Remove caches, build artefacts and demo outputs
	rm -rf build dist .pytest_cache .ruff_cache out
	find . -path ./$(VENV) -prune -o -type d -name __pycache__ -exec rm -rf {} +
