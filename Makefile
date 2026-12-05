.PHONY: help install test cov lint fmt migrate faults bench gate graph tune docker-build docker-run clean

PY ?= python
export PYTHONPATH := src

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package and dev tools
	$(PY) -m pip install -e ".[dev]"

test:  ## Run the test suite
	$(PY) -m pytest

cov:  ## Run the test suite with a coverage report
	$(PY) -m pytest --cov=agentpipe --cov-report=term-missing

lint:  ## Check formatting and lint rules
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts

fmt:  ## Apply formatting
	$(PY) -m ruff format src tests scripts
	$(PY) -m ruff check --fix src tests scripts

migrate:  ## One job with the trace. make migrate JOB=job-01 P=0.3
	$(PY) -m agentpipe.cli migrate $(or $(JOB),job-01) --fault-rate $(or $(P),0.3)

faults:  ## Drive every fault mode through one worker
	$(PY) -m agentpipe.cli faults

bench:  ## Reproduce every table in the README into results/
	$(PY) -m agentpipe.cli bench

gate:  ## The check CI fails the build on
	$(PY) -m agentpipe.cli gate

graph:  ## Print the graph diagram and the dataset shape
	$(PY) -m agentpipe.cli graph

tune:  ## Hyper-parameter sweeps (dev split only)
	$(PY) scripts/tune_retries.py
	$(PY) scripts/tune_timeout.py

data:  ## Regenerate data/ from the generator
	$(PY) scripts/build_dataset.py

docker-build:  ## Build the container
	docker build -t multi-agent-pipeline .

docker-run:  ## Run the quality gate inside the container
	docker run --rm multi-agent-pipeline gate

clean:  ## Remove build and cache artefacts
	rm -rf .pytest_cache .ruff_cache .coverage build dist *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
