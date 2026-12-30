.PHONY: sync lint test eval mutation-gate fetch-data build-holdout clean

sync:
	uv sync --extra dev

lint:
	uv run ruff check src tests

test:
	uv run pytest -v

eval:
	uv run medcatalog eval --provider deterministic --label deterministic_baseline --out reports/deterministic_baseline.json

mutation-gate:
	uv run medcatalog mutation-gate

fetch-data:
	uv run medcatalog fetch

build-holdout:
	uv run medcatalog build-holdout

clean:
	rm -rf .pytest_cache .ruff_cache *.egg-info src/*.egg-info
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +
