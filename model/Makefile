PYTHON := uv run python
DATA_DIR := data/raw/git_docs

.PHONY: extract-docs lint format clean

extract-docs:
	$(PYTHON) -m scripts.extract_git_docs --output-dir $(DATA_DIR)

lint:
	uv run ruff check scripts/
	uv run ruff format --check scripts/

format:
	uv run ruff check --fix scripts/
	uv run ruff format scripts/

clean:
	rm -rf $(DATA_DIR)/*.json
