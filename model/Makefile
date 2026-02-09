PYTHON := uv run python
DATA_DIR := data/raw/git_docs

TEACHER_MODEL := gpt-5-mini
EXAMPLES_PER_COMMAND := 50

BASE_MODEL := Qwen/Qwen2.5-0.5B-Instruct
MODEL_CACHE := output/base-model

MERGED_DIR := output/merged
GGUF_F16 := output/gitdo-qwen2.5-0.5b-f16.gguf
DIST_DIR := dist
LLAMA_CPP := llama.cpp
QUANTIZE := $(LLAMA_CPP)/build/bin/llama-quantize

.PHONY: extract-docs generate-synth-training-data download-base-model train merge-lora convert-gguf quantize build-llama-cpp eval lint format clean

extract-docs:
	$(PYTHON) -m scripts.extract_git_docs --output-dir $(DATA_DIR)

generate-synth-training-data:
	$(PYTHON) -m scripts.generate_synth_data --model $(TEACHER_MODEL) --examples-per-command $(EXAMPLES_PER_COMMAND)

download-base-model:
	$(PYTHON) -c "from huggingface_hub import snapshot_download; snapshot_download('$(BASE_MODEL)', local_dir='$(MODEL_CACHE)')"

train: download-base-model
	PYTORCH_ENABLE_MPS_FALLBACK=1 $(PYTHON) -m train.sft_lora --model $(BASE_MODEL) --model-cache $(MODEL_CACHE)

merge-lora:
	$(PYTHON) -m train.merge_lora --base-model $(BASE_MODEL) --model-cache $(MODEL_CACHE)

lint:
	uv run ruff check scripts/ train/
	uv run ruff format --check scripts/ train/

format:
	uv run ruff check --fix scripts/ train/
	uv run ruff format scripts/ train/

eval:
	$(PYTHON) -m scripts.eval --models $(MODELS) --train-path data/processed/train.jsonl --verbose

build-llama-cpp:
	cmake -B $(LLAMA_CPP)/build -S $(LLAMA_CPP) -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
	cmake --build $(LLAMA_CPP)/build --target llama-quantize -j

$(QUANTIZE): build-llama-cpp

convert-gguf:
	uv run --group export python $(LLAMA_CPP)/convert_hf_to_gguf.py $(MERGED_DIR) --outfile $(GGUF_F16) --outtype f16

quantize: $(QUANTIZE)
	mkdir -p $(DIST_DIR)
	$(QUANTIZE) $(GGUF_F16) $(DIST_DIR)/gitdo-qwen2.5-0.5b-q3_k_s.gguf Q3_K_S
	$(QUANTIZE) $(GGUF_F16) $(DIST_DIR)/gitdo-qwen2.5-0.5b-q3_k_m.gguf Q3_K_M
	$(QUANTIZE) $(GGUF_F16) $(DIST_DIR)/gitdo-qwen2.5-0.5b-q4_k_s.gguf Q4_K_S
	$(QUANTIZE) $(GGUF_F16) $(DIST_DIR)/gitdo-qwen2.5-0.5b-q4_k_m.gguf Q4_K_M
	$(QUANTIZE) $(GGUF_F16) $(DIST_DIR)/gitdo-qwen2.5-0.5b-q5_k_s.gguf Q5_K_S
	$(QUANTIZE) $(GGUF_F16) $(DIST_DIR)/gitdo-qwen2.5-0.5b-q5_k_m.gguf Q5_K_M

clean:
	rm -rf $(DATA_DIR)/*.json
