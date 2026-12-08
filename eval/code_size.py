"""Size of the released proxy, for the Implementation section.

    .venv/bin/python eval/code_size.py --ref master --out paper/results/code_size.txt

Counts, at a git ref, the lines of Python under mcpguard/ (without the generated
_confusables.py table), the test functions under tests/, and the test cases pytest
collects from a checkout of that ref (parametrised tests count once per case).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATED = {"mcpguard/_confusables.py"}
TEST_DEF = re.compile(r"^\s*(async\s+)?def\s+test_", re.M)


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout


def files(ref: str, prefix: str) -> list[str]:
    return [f for f in git("ls-tree", "-r", "--name-only", ref, "--", prefix).splitlines() if f.endswith(".py")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="master")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    commit = git("rev-parse", "--short", a.ref).strip()
    src = [f for f in files(a.ref, "mcpguard") if f not in GENERATED]
    lines = sum(git("show", f"{a.ref}:{f}").count("\n") for f in src)
    test_funcs = sum(len(TEST_DEF.findall(git("show", f"{a.ref}:{f}"))) for f in files(a.ref, "tests"))

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", "-q", tmp, a.ref], check=True)
        try:
            out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=tmp,
                                 capture_output=True, text=True).stdout
        finally:
            subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", tmp], check=True)
    m = re.search(r"(\d+) tests? collected", out)
    cases = int(m.group(1)) if m else -1

    report = (f"ref {a.ref} ({commit})\n"
              f"python_lines_mcpguard {lines}   # {len(src)} files, without {', '.join(sorted(GENERATED))}\n"
              f"test_functions {test_funcs}\n"
              f"test_cases_collected {cases}\n")
    print(report, end="")
    if a.out:
        a.out.write_text(report)


if __name__ == "__main__":
    main()
