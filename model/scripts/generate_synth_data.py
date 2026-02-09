from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shlex
import sys
from pathlib import Path

from openai import AsyncOpenAI

SYSTEM_PROMPT = """\
You are gitdo. You receive the user's intent and context about their git repository. \
You respond with ONLY the exact git command(s) to run, one per line. \
No explanations, no markdown, no prose. \
If the task requires multiple commands, output each on its own line in order. \
For destructive operations, prefix with a comment line: # warning: <reason>\
"""

META_PROMPT = """\
You are generating synthetic training data for gitdo, a CLI tool that translates \
natural language into git commands.

The tool works like this:
  git do "add all files except README.md"
The CLI provides the model with:
1. A system prompt telling it to output only git commands
2. Repo context (current branch, recent status, log, etc.)
3. The user's intent as natural language

The model must respond with ONLY the raw git command(s), one per line. No explanations.

Below is the documentation for ONE Git command:
{doc_json}

Generate exactly {n} diverse training examples as a JSON object:
{{"pairs": [{{"context": "...", "intent": "...", "commands": "..."}}]}}

Rules for "context":
- Simulate realistic `git status`, branch name, recent log, or working directory state
- Vary between clean/dirty repos, different branches, merge conflicts, detached HEAD, etc.
- Some examples can have minimal context (just the branch name)
- Format like: "branch: main\\nstatus: 2 files modified (src/app.js, README.md)"

Rules for "intent":
- Short imperative phrases like a user would type after `git do "..."`
- Do NOT phrase as questions. Use task descriptions: "squash last 3 commits", \
"undo the last commit but keep changes", "show diff of staged files"
- Vary complexity: simple one-command tasks and multi-step workflows
- Some intents should NOT name the git command (describe the goal instead)
- Include intents that use concrete file names, branch names, commit messages

Rules for "commands":
- Output ONLY the exact git command(s), one per line
- Use concrete values from the context/intent when available, not placeholders
- For destructive operations, prefix with: # warning: <brief reason>
- Do not invent flags not in standard Git or the provided raw_help
- Multi-step tasks get multiple commands, each on its own line

Output ONLY the JSON object. No markdown fences, no extra text.\
"""

DEFAULT_CONCURRENCY = 10
MIN_PAIRS_RATIO = 0.5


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
    )


def format_user_message(context: str, intent: str) -> str:
    return f"[context]\n{context}\n\n[intent]\n{intent}"


def parse_pairs_response(text: str, n: int) -> list[dict]:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return []

    pairs = obj.get("pairs")
    if not isinstance(pairs, list):
        return []

    out = []
    for p in pairs:
        if not isinstance(p, dict):
            continue
        ctx = p.get("context", "")
        intent = p.get("intent", "")
        cmds = p.get("commands", "")
        if isinstance(intent, str) and intent.strip() and isinstance(cmds, str) and cmds.strip():
            out.append(
                {
                    "context": ctx.strip() if isinstance(ctx, str) else "",
                    "intent": intent.strip(),
                    "commands": cmds.strip(),
                }
            )

    return out[:n]


FLAG_RE = re.compile(r"(?<![A-Za-z0-9_])--?[A-Za-z][A-Za-z0-9-]*")

BLOCKED_SUBCMDS = {
    "version",
    "help",
    "gui",
    "gitk",
    "citool",
    "gitweb",
    "daemon",
    "instaweb",
    "http-backend",
}


def build_validator(docs: list[dict]) -> tuple[set[str], dict[str, set[str]]]:
    valid_subcmds: set[str] = set()
    flag_map: dict[str, set[str]] = {}
    for doc in docs:
        parts = doc["command"].split()
        if len(parts) >= 2:
            subcmd = parts[1]
            valid_subcmds.add(subcmd)
            flag_map[subcmd] = set(FLAG_RE.findall(doc.get("raw_help", "")))
    return valid_subcmds - BLOCKED_SUBCMDS, flag_map


def validate_pair(pair: dict, valid_subcmds: set[str], flag_map: dict[str, set[str]]) -> bool:
    for line in pair["commands"].strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# warning:"):
            continue
        if line.startswith("#"):
            return False
        try:
            tokens = shlex.split(line)
        except ValueError:
            tokens = line.split()
        if len(tokens) < 2 or tokens[0] != "git":
            return False
        subcmd = tokens[1]
        if subcmd not in valid_subcmds:
            return False
        allowed_flags = flag_map.get(subcmd, set())
        for t in tokens[2:]:
            if t.startswith("--"):
                flag = t.split("=")[0]
                if flag not in allowed_flags:
                    return False
            elif t.startswith("-") and len(t) > 1 and t[1].isalpha():
                short = t[:2]
                if short not in allowed_flags:
                    return False
    return True


def pairs_to_training_examples(pairs: list[dict]) -> list[dict]:
    return [
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": format_user_message(p["context"], p["intent"])},
                {"role": "assistant", "content": p["commands"]},
            ]
        }
        for p in pairs
    ]


async def generate_for_command(
    client: AsyncOpenAI,
    model: str,
    doc: dict,
    n: int,
    sem: asyncio.Semaphore,
    valid_subcmds: set[str],
    flag_map: dict[str, set[str]],
    max_retries: int = 3,
) -> tuple[str, list[dict], int]:
    prompt = build_meta_prompt(doc, n)
    cmd = doc["command"]
    min_pairs = max(1, int(n * MIN_PAIRS_RATIO))

    async with sem:
        for attempt in range(max_retries):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=1.0,
                    response_format={"type": "json_object"},
                )
                text = resp.choices[0].message.content or ""
                pairs = parse_pairs_response(text, n)
                rejected = 0
                valid_pairs = []
                for p in pairs:
                    if validate_pair(p, valid_subcmds, flag_map):
                        valid_pairs.append(p)
                    else:
                        rejected += 1
                if len(valid_pairs) >= min_pairs:
                    return cmd, pairs_to_training_examples(valid_pairs), rejected
            except Exception as e:
                wait = 2 ** (attempt + 1)
                print(f"  {cmd}: retry {attempt + 1}/{max_retries} ({e})", file=sys.stderr)
                await asyncio.sleep(wait)

    return cmd, [], 0


async def run(args: argparse.Namespace) -> None:
    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    docs = load_command_docs(args.docs_dir)

    if args.commands:
        filter_set = {f"git {c}" for c in args.commands}
        docs = [d for d in docs if d["command"] in filter_set]

    if not docs:
        print("error: no command docs found", file=sys.stderr)
        sys.exit(1)

    valid_subcmds, flag_map = build_validator(docs)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(args.concurrency)
    total = len(docs)
    done = 0
    total_examples = 0
    total_rejected = 0

    tasks = [
        asyncio.create_task(
            generate_for_command(
                client, args.model, doc, args.examples_per_command, sem, valid_subcmds, flag_map
            )
        )
        for doc in docs
    ]

    with open(args.output, "w") as f:
        for coro in asyncio.as_completed(tasks):
            cmd, examples, rejected = await coro
            done += 1
            total_examples += len(examples)
            total_rejected += rejected
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            rej = f" ({rejected} rejected)" if rejected else ""
            print(
                f"[{done}/{total}] {cmd}: {len(examples)} examples{rej} (total: {total_examples})"
            )  # noqa: E501

    print(f"\nwrote {total_examples} examples to {args.output} ({total_rejected} rejected)")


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
