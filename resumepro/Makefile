.PHONY: help install install-dev test lint demo clean

help:
	@echo "Available targets:"
	@echo "  install      - Install runtime dependencies"
	@echo "  install-dev  - Install dev dependencies (tests, lint)"
	@echo "  test         - Run the test suite (offline, MockLLM)"
	@echo "  lint         - Run ruff linter"
	@echo "  demo         - Run end-to-end demo (offline)"
	@echo "  demo-ollama  - Run end-to-end demo against local Ollama"
	@echo "  clean        - Remove build artifacts"

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

test:
	RESUMEPRO_MOCK=1 pytest

lint:
	ruff check src tests

demo:
	RESUMEPRO_MOCK=1 python scripts/run_demo.py

demo-ollama:
	python scripts/run_demo.py

clean:
	rm -rf build/ dist/ *.egg-info src/*.egg-info
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf htmlcov .coverage coverage.xml
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -f data/output/*.json
