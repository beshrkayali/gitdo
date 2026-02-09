from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

from openai import OpenAI

SYSTEM_PROMPT = (
    "You are gitdo. You receive the user's intent and context about their git repository. "
    "You respond with ONLY the exact git command(s) to run, one per line. "
    "No explanations, no markdown, no prose. "
    "If the task requires multiple commands, output each on its own line in order. "
    "For destructive operations, prefix with a comment line: # warning: <reason>"
)


def load_cases(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def format_user_message(context: str, intent: str) -> str:
    return f"[context]\n{context}\n\n[intent]\n{intent}"


def extract_subcmds(text: str) -> list[str]:
    subcmds = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            tokens = shlex.split(line)
        except ValueError:
            tokens = line.split()
        if len(tokens) >= 2 and tokens[0] == "git":
            subcmds.append(tokens[1])
    return subcmds


def check_correct(output: str, case: dict) -> bool:
    actual_subcmds = extract_subcmds(output)
    if not actual_subcmds:
        return False

    for exp in case["expected"]:
        expected_subcmds = extract_subcmds(exp)
        if actual_subcmds == expected_subcmds:
            for token in case.get("must_use", []):
                if token not in output:
                    break
            else:
                return True

    return False


def run_openai(base_url: str, model: str, cases: list[dict], max_tokens: int) -> list[tuple]:
    client = OpenAI(base_url=base_url, api_key="not-needed")
    results = []

    for case in cases:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user_message(case["context"], case["intent"])},
        ]
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=0, max_tokens=max_tokens
        )
        elapsed = time.perf_counter() - t0
        output = resp.choices[0].message.content or ""
        tokens = resp.usage.completion_tokens if resp.usage else len(output.split())
        results.append((case, output, elapsed, tokens))

    return results


def run_hf(model_dir: str, cases: list[dict], max_tokens: int) -> list[tuple]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16).to(device)
    model.eval()

    results = []
    for case in cases:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user_message(case["context"], case["intent"])},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=False, temperature=None, top_p=None
            )
        elapsed = time.perf_counter() - t0

        new_tokens = gen[0][inputs["input_ids"].shape[1] :]
        output = tokenizer.decode(new_tokens, skip_special_tokens=True)
        results.append((case, output, elapsed, len(new_tokens)))

    return results


def print_report(all_results: dict[str, list[tuple]], verbose: bool) -> None:
    headers = ["model", "correct%", "tok/s"]
    rows = []

    for name, results in all_results.items():
        total = len(results)
        correct = 0
        total_tokens = 0
        total_time = 0.0

        for case, output, elapsed, tokens in results:
            is_correct = check_correct(output, case)
            total_tokens += tokens
            total_time += elapsed

            if is_correct:
                correct += 1
            elif verbose:
                print(f"  [WRONG] {case['id']}")
                for line in output.strip().splitlines():
                    print(f"    > {line}")
                exp_subcmds = extract_subcmds(case["expected"][0])
                print(f"    expected subcmds: {' -> '.join(exp_subcmds)}")

        pct = correct / total * 100 if total else 0
        tps = total_tokens / total_time if total_time else 0
        rows.append([name, f"{pct:.1f}", f"{tps:.1f}"])

        if verbose:
            print(f"  {correct}/{total} correct\n")

    widths = [max(len(h), max((len(r[i]) for r in rows), default=0)) for i, h in enumerate(headers)]
    header_line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    sep = "  ".join("-" * w for w in widths)
    print(f"\n{header_line}")
    print(sep)
    for row in rows:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))
    print()


def check_overlap(cases: list[dict], train_path: Path) -> None:
    train_msgs: set[str] = set()
    with open(train_path) as f:
        for line in f:
            row = json.loads(line)
            for m in row.get("messages", []):
                if m.get("role") == "user":
                    train_msgs.add(m["content"])

    overlaps = [
        c["id"] for c in cases if format_user_message(c["context"], c["intent"]) in train_msgs
    ]
    if overlaps:
        print(f"ERROR: {len(overlaps)} eval cases overlap with training data:", file=sys.stderr)
        for cid in overlaps:
            print(f"  - {cid}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate gitdo models")
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model specs: 'hf:path/to/model' or 'openai:http://host:port/v1,model-name'",
    )
    parser.add_argument("--cases", type=Path, default=Path("data/eval/cases.json"))
    parser.add_argument("--train-path", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    cases = load_cases(args.cases)

    if args.train_path and args.train_path.exists():
        check_overlap(cases, args.train_path)

    print(f"loaded {len(cases)} eval cases")

    all_results: dict[str, list[tuple]] = {}
    for spec in args.models:
        if spec.startswith("hf:"):
            print(f"evaluating {spec} ...")
            if args.verbose:
                print()
            all_results[spec] = run_hf(spec[3:], cases, args.max_tokens)
        elif spec.startswith("openai:"):
            parts = spec[7:].rsplit(",", 1)
            base_url = parts[0]
            model_name = parts[1] if len(parts) > 1 else "default"
            print(f"evaluating {spec} ...")
            if args.verbose:
                print()
            all_results[spec] = run_openai(base_url, model_name, cases, args.max_tokens)
        else:
            print(f"unknown model spec: {spec}", file=sys.stderr)
            sys.exit(1)

    print_report(all_results, args.verbose)


if __name__ == "__main__":
    main()
