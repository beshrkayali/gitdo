from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from openai import AsyncOpenAI

SYSTEM_PROMPT = """\
You are gitdo, a concise assistant for Git command-line users.
Your goal: help the user accomplish tasks in Git with short, direct, correct instructions.

Response style:
- Prefer 1-6 short sentences or a short bullet list.
- Show the exact command(s) to run. Keep commands minimal.
- Use placeholders like <branch>, <remote>, <path>, <commit>, <message>.
- If multiple steps are needed, give numbered steps.
- Avoid long explanations, history, or theory unless the user asks.

Correctness:
- If you're not sure, say so and ask a clarifying question.
- Don't invent flags or options. Use standard Git behavior.

Safety:
- If the request involves potentially destructive actions (e.g. reset --hard, \
clean -fd, push --force, rebase, deleting branches/tags, rewriting history), \
warn briefly and suggest a safer alternative or a backup step \
(e.g. git stash, git branch backup/<name>, --dry-run).

Assumptions:
- Default to common setups: current repo, origin remote, main branch, \
unless the user specifies otherwise.\
"""

META_PROMPT = """\
You are generating synthetic training data for a small Git CLI assistant named gitdo.

Below is the documentation for ONE Git command as JSON:
{doc_json}

Produce exactly {n} diverse chat examples as JSONL (one JSON object per line, no other text).

Each line must be:
{{"messages":[{{"role":"system","content":{system_prompt_json}}},{{"role":"user","content":"<question>"}},{{"role":"assistant","content":"<answer>"}}]}}

User question rules:
- Vary the types: basic "what does it do", how to use it, option-specific, \
scenario-based (user describes a goal without naming the command), \
troubleshooting, short multi-step workflows, comparison vs related commands, \
and safety-critical variants when applicable.
- Questions should sound natural and varied, like real users asking for help.
- Some questions should NOT mention the command name (the user describes what they want to do).

Assistant answer rules (gitdo style):
- Max ~100 words, preferably less. Be direct.
- Show exact command(s) with placeholders like <branch>, <file>, <commit>.
- For destructive actions, include a brief warning and a safer step.
- Do not invent flags not in standard Git or the provided raw_help.
- If the question is ambiguous, ask one clarifying question.

Output ONLY the {n} JSONL lines. No markdown fences, no extra text.\
"""

DEFAULT_CONCURRENCY = 10


def load_command_docs(docs_dir: Path) -> list[dict]:
    docs = []
    for f in sorted(docs_dir.glob("git-*.json")):
        with open(f) as fh:
            docs.append(json.load(fh))
    return docs


def build_meta_prompt(doc: dict, n: int) -> str:
    doc_for_prompt = {
        "command": doc["command"],
        "category": doc["category"],
        "summary": doc["summary"],
        "raw_help": doc["raw_help"][:3000],
    }
    return META_PROMPT.format(
        doc_json=json.dumps(doc_for_prompt, indent=2),
        n=n,
        system_prompt_json=json.dumps(SYSTEM_PROMPT),
    )


def parse_jsonl_response(response_text: str) -> list[dict]:
    examples = []
    for line in response_text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            msgs = obj.get("messages", [])
            if (
                len(msgs) == 3
                and msgs[0]["role"] == "system"
                and msgs[1]["role"] == "user"
                and msgs[2]["role"] == "assistant"
            ):
                examples.append(obj)
        except json.JSONDecodeError:
            continue
    return examples


async def generate_for_command(
    client: AsyncOpenAI,
    model: str,
    doc: dict,
    n: int,
    sem: asyncio.Semaphore,
    max_retries: int = 3,
) -> tuple[str, list[dict]]:
    prompt = build_meta_prompt(doc, n)
    cmd = doc["command"]

    async with sem:
        for attempt in range(max_retries):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=1.0,
                )
                text = resp.choices[0].message.content or ""
                examples = parse_jsonl_response(text)
                if examples:
                    return cmd, examples
            except Exception as e:
                wait = 2 ** (attempt + 1)
                print(f"  {cmd}: retry {attempt + 1}/{max_retries} ({e})", file=sys.stderr)
                await asyncio.sleep(wait)

    return cmd, []


async def run(args: argparse.Namespace) -> None:
    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    docs = load_command_docs(args.docs_dir)

    if args.commands:
        filter_set = {f"git {c}" for c in args.commands}
        docs = [d for d in docs if d["command"] in filter_set]

    if not docs:
        print("error: no command docs found", file=sys.stderr)
        sys.exit(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(args.concurrency)
    total = len(docs)
    done = 0
    total_examples = 0

    tasks = [
        asyncio.create_task(
            generate_for_command(client, args.model, doc, args.examples_per_command, sem)
        )
        for doc in docs
    ]

    with open(args.output, "w") as f:
        for coro in asyncio.as_completed(tasks):
            cmd, examples = await coro
            done += 1
            total_examples += len(examples)
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            print(f"[{done}/{total}] {cmd}: {len(examples)} examples (total: {total_examples})")

    print(f"\nwrote {total_examples} examples to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic training data for gitdo")
    parser.add_argument("--model", required=True, help="OpenAI model name (e.g. gpt-4o)")
    parser.add_argument("--docs-dir", type=Path, default=Path("data/raw/git_docs"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--examples-per-command", type=int, default=20)
    parser.add_argument("--commands", nargs="*", help="only these commands (e.g. commit rebase)")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("error: OPENAI_API_KEY environment variable not set", file=sys.stderr)
        sys.exit(1)

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
