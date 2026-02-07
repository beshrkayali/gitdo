from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def run_git(*args: str, timeout: int = 10) -> tuple[int, str]:
    try:
        result = subprocess.run(["git", *args], capture_output=True, text=True, timeout=timeout)
        return result.returncode, (result.stdout + result.stderr).strip()
    except subprocess.TimeoutExpired:
        return -1, ""
    except FileNotFoundError:
        print("error: git not found on PATH", file=sys.stderr)
        sys.exit(1)


SKIP_SECTIONS = {"Command aliases", "User-facing repository", "Developer-facing file formats"}
ENTRY_RE = re.compile(r"\s{2,}(\S+)\s{2,}(.+)")


def parse_help_all() -> dict[str, list[tuple[str, str]]]:
    _, output = run_git("help", "-a")
    categories: dict[str, list[tuple[str, str]]] = {}
    current = "__skip__"

    for line in output.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("See 'git help"):
            continue
        if not line[0].isspace():
            current = "__skip__" if any(stripped.startswith(s) for s in SKIP_SECTIONS) else stripped
            continue
        if current == "__skip__":
            continue
        if m := ENTRY_RE.match(line):
            categories.setdefault(current, []).append((m.group(1), m.group(2).strip()))

    return categories


def extract_all(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    _, ver = run_git("version")
    git_version = ver.removeprefix("git version ").strip()
    print(f"git version: {git_version}")

    categories = parse_help_all()
    total = sum(len(cmds) for cmds in categories.values())
    print(f"found {total} commands in {len(categories)} categories")

    cat_map: dict[str, list[str]] = {}
    failed: list[str] = []
    extracted = 0

    for category, commands in categories.items():
        cat_map[category] = []
        for name, summary in commands:
            cat_map[category].append(name)
            rc, raw_help = run_git(name, "-h")
            if rc == -1 or not raw_help:
                print(f"  SKIP {name}")
                failed.append(name)
                continue

            spec = {
                "command": f"git {name}",
                "category": category,
                "summary": summary,
                "raw_help": raw_help,
            }
            (output_dir / f"git-{name}.json").write_text(json.dumps(spec, indent=2) + "\n")
            extracted += 1

    print(f"\nextracted {extracted}/{total} commands ({len(failed)} failed)")

    manifest = {
        "git_version": git_version,
        "total_commands": extracted,
        "categories": cat_map,
        "failed": failed,
    }
    manifest_path = output_dir / "_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"manifest written to {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract git command documentation")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/git_docs"),
    )
    args = parser.parse_args()
    extract_all(args.output_dir)


if __name__ == "__main__":
    main()
