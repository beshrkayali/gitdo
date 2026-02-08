PYTHON := uv run python
DATA_DIR := data/raw/git_docs

TEACHER_MODEL := gpt-5-nano
EXAMPLES_PER_COMMAND := 50

BASE_MODEL := Qwen/Qwen2.5-0.5B-Instruct
MODEL_CACHE := output/base-model

.PHONY: extract-docs generate-synth-training-data download-base-model train merge-lora lint format clean

extract-docs:
	$(PYTHON) -m scripts.extract_git_docs --output-dir $(DATA_DIR)

generate-synth-training-data:
	$(PYTHON) -m scripts.generate_synth_data --model $(TEACHER_MODEL) --examples-per-command $(EXAMPLES_PER_COMMAND)

download-base-model:
	$(PYTHON) -c "from huggingface_hub import snapshot_download; snapshot_download('$(BASE_MODEL)', local_dir='$(MODEL_CACHE)')"

train:
	PYTORCH_ENABLE_MPS_FALLBACK=1 $(PYTHON) -m train.sft_lora --model $(BASE_MODEL) --model-cache $(MODEL_CACHE)

merge-lora:
	$(PYTHON) -m train.merge_lora --base-model $(BASE_MODEL) --model-cache $(MODEL_CACHE)

lint:
	uv run ruff check scripts/ train/
	uv run ruff format --check scripts/ train/

format:
	uv run ruff check --fix scripts/ train/
	uv run ruff format scripts/ train/

clean:
	rm -rf $(DATA_DIR)/*.json
