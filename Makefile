.DEFAULT_GOAL := help

.PHONY: help install check lint format typecheck test coverage

help:  ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## Install the virtual environment
	uv sync

check:  ## Run every quality gate: lockfile, pre-commit hooks and type checking
	uv lock --locked
	uv run pre-commit run -a
	uv run mypy

lint:  ## Lint with ruff
	uv run ruff check .

format:  ## Format with ruff
	uv run ruff format .

typecheck:  ## Type check with mypy
	uv run mypy

test:  ## Run the test suite
	uv run pytest -q

coverage:  ## Run the suite with coverage reporting
	uv run pytest --cov=charter --cov-report=term-missing --cov-report=xml

# --- Mutation testing (test quality) ----------------------------------------
# Coverage says a line ran; mutation testing says a test would notice if it broke.
# Config lives in [tool.mutmut] in pyproject.toml.

mutation:  ## Mutate the whole package (slow)
	uv run mutmut run

mutation-module:  ## Mutate one module, e.g. `make mutation-module MODULE=contracts`
	@test -n "$(MODULE)" || (echo "Usage: make mutation-module MODULE=<name>  (e.g. contracts, providers.mcp_client)"; exit 1)
	uv run mutmut run 'charter.$(MODULE).*'

mutation-results:  ## Show every mutant's result
	uv run mutmut results

mutation-survivors:  ## List only surviving mutants (test gaps to close)
	@uv run mutmut results 2>/dev/null | grep ': survived' || echo "No surviving mutants"

mutation-html:  ## Browsable HTML report in html/
	uv run mutmut html

mutation-clean:  ## Remove mutmut output
	rm -rf mutants/ .mutmut-cache html/ mutmut-stats.json

mutation-check:  ## Mutation-test the control modules (local gate; not run in CI)
	# These modules carry the controls charter's value rests on, so their
	# mutation score is the one worth watching. Review survivors with
	# `uv run mutmut results`; the intended floor is ~75% on each.
	uv run mutmut run 'charter.execution.*' 'charter.tools.*' 'charter.boundaries.*' 'charter.guardrails.*'
	uv run mutmut results
