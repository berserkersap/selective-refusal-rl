.PHONY: setup hooks lint test

# Local GPU env (cu128 is a default group). CI installs the cpu group instead.
setup:
	uv sync --locked

# Needs network to github.com for hook repos; run from your own terminal.
hooks:
	uv run pre-commit install --hook-type pre-commit --hook-type commit-msg

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest
