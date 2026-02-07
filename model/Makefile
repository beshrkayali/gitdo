PYTHON := uv run python
DATA_DIR := data/raw/git_docs

TEACHER_MODEL := gpt-5-nano
EXAMPLES_PER_COMMAND := 20

.PHONY: extract-docs generate-synth-training-data lint format clean

extract-docs:
	$(PYTHON) -m scripts.extract_git_docs --output-dir $(DATA_DIR)

generate-synth-training-data:
	$(PYTHON) -m scripts.generate_synth_data --model $(TEACHER_MODEL) --examples-per-command $(EXAMPLES_PER_COMMAND)

lint:
	uv run ruff check scripts/
	uv run ruff format --check scripts/

format:
	uv run ruff check --fix scripts/
	uv run ruff format scripts/

clean:
	rm -rf $(DATA_DIR)/*.json
