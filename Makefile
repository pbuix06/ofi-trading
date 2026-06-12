.PHONY: help install install-dev test lint format collect backtest research clean

PYTHON := python
UV := uv

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Install production deps via uv
	$(UV) sync

install-dev: ## Install dev deps via uv
	$(UV) sync --extra dev
	$(UV) run pre-commit install

test: ## Run test suite
	$(UV) run pytest tests/ -v --tb=short

lint: ## Check code with ruff + black
	$(UV) run ruff check .
	$(UV) run black --check .

format: ## Auto-format with black + ruff
	$(UV) run black .
	$(UV) run ruff check --fix .

collect: ## Start the live data collector (Bybit WebSocket)
	$(UV) run python -m data.collectors.bybit

backtest: ## Run latest backtest config
	$(UV) run python -m backtest.run

research: ## Run OFI signal-research sweep (override FROM/TO/SYMBOL)
	$(UV) run python scripts/research_ofi.py --symbol $(or $(SYMBOL),BTCUSDT) \
		--from-date $(or $(FROM),2024-06-01) --to-date $(or $(TO),2024-06-01)

clean: ## Remove build artifacts and caches
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage dist build
