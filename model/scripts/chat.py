from __future__ import annotations

import argparse
import subprocess

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are gitdo. You receive the user's intent and context about their git repository. "
    "You respond with ONLY the exact git command(s) to run, one per line. "
    "No explanations, no markdown, no prose. "
    "If the task requires multiple commands, output each on its own line in order. "
    "For destructive operations, prefix with a comment line: # warning: <reason>"
)


def get_repo_context() -> str:
    parts = []
    try:
        branch = subprocess.run(
            ["git", "branch", "--show-current"], capture_output=True, text=True, timeout=5
        )
        if branch.returncode == 0 and branch.stdout.strip():
            parts.append(f"branch: {branch.stdout.strip()}")
    except Exception:
        pass
    try:
        status = subprocess.run(
            ["git", "status", "--short"], capture_output=True, text=True, timeout=5
        )
        if status.returncode == 0:
            lines = status.stdout.strip().splitlines()
            if lines:
                parts.append(f"status:\n{chr(10).join(lines[:20])}")
            else:
                parts.append("status: clean")
    except Exception:
        pass
    return "\n".join(parts) if parts else "no context available"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="output/merged")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float16,
    ).to(device)
    model.eval()

    print("gitdo ready (type 'quit' to exit)\n")

    while True:
        try:
            intent = input("git do> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not intent or intent.lower() in ("quit", "exit"):
            break

        context = get_repo_context()
        user_msg = f"[context]\n{context}\n\n[intent]\n{intent}"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        print(f"\n{response}\n")


if __name__ == "__main__":
    main()
