from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_CACHE = "output/base-model"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default=BASE_MODEL)
    parser.add_argument("--model-cache", type=str, default=MODEL_CACHE)
    parser.add_argument("--adapter-dir", type=str, default="output/lora")
    parser.add_argument("--output-dir", type=str, default="output/merged")
    args = parser.parse_args()

    model_path = args.model_cache if Path(args.model_cache).exists() else args.base_model

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
    )

    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    model = model.merge_and_unload()

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"merged model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
