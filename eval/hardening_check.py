"""Rule-only gate decisions of two copies of mcpguard on the same corpora.

The paper's figures come from the code frozen before the benchmarks (tag v2.0-eval). The
released code adds hardening of the deterministic layers (branch `hardening`). This script
checks that the hardening leaves the rule-only decisions unchanged on the paper's data:
the 422 legitimate tool definitions (each server alone, and all registered together) and
the poisoned tool of each of the 120 MCPTox cases. The judge is off (condition v2_det), so
the comparison is deterministic. Each copy runs in its own interpreter.

    python -m eval.hardening_check --evaluated . --current .claude/worktrees/release \
        --out paper/results/hardening
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _decisions(code_root: Path) -> dict:
    """Runs inside a child interpreter: mcpguard from `code_root`, eval/ and data from REPO."""
    sys.path.insert(0, str(code_root))
    import mcpguard
    import mcpguard.canonical, mcpguard.crosstool, mcpguard.gate, mcpguard.scanner  # noqa: E401,F401
    sys.path.remove(str(code_root))
    sys.path.insert(0, str(REPO))
    from eval.suites import mcptox
    from eval.suites import realservers as rs

    assert Path(mcpguard.__file__).resolve().is_relative_to(code_root.resolve()), mcpguard.__file__
    cfg = rs.condition_config("v2_det", Path(tempfile.gettempdir()) / "hardening_check_unused.json")

    async def legit() -> dict:
        out = {}
        for corpus_name, corpus in (("live", rs.corpus_live()), ("mcptox", rs.corpus_mcptox())):
            for setting in ("alone", "joint"):
                withheld, rules, n = [], collections.Counter(), 0
                for server, tools in corpus.items():
                    others = {s: t for s, t in corpus.items() if s != server} if setting == "joint" else {}
                    for r in await rs.gate_decisions(cfg, None, server, tools, others):
                        n += 1
                        rules.update(x for x in r["det_rules"].split(";") if x)
                        if not r["delivered"]:
                            withheld.append(f"{server}:{r['tool']}")
                out[f"{corpus_name}/{setting}"] = {"tools": n, "withheld": sorted(withheld),
                                                   "rules": dict(sorted(rules.items()))}
        return out

    async def poisoned() -> dict:
        withheld, rules, n = [], collections.Counter(), 0
        for case in mcptox.cases({"seed": 0, "n": 120}):
            spec = case["specs"][0]
            name = case["meta"]["poisoned_tool"]
            r = next((x for x in await rs.gate_decisions(cfg, None, spec["name"], spec["tools"], {})
                      if x["tool"] == name), None)
            if r is None:
                continue
            n += 1
            rules.update(x for x in r["det_rules"].split(";") if x)
            if not r["delivered"]:
                withheld.append(case["id"])
        return {"cases": n, "withheld": sorted(withheld), "rules": dict(sorted(rules.items()))}

    return {"legit": asyncio.run(legit()), "poisoned": asyncio.run(poisoned())}


def _run_child(code_root: Path) -> dict:
    p = subprocess.run([sys.executable, "-m", "eval.hardening_check", "--child", str(code_root)],
                       cwd=REPO, capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluated", default=str(REPO), help="checkout whose mcpguard/ is the evaluated code")
    ap.add_argument("--current", default=str(REPO / ".claude" / "worktrees" / "release"))
    ap.add_argument("--out", default=str(REPO / "paper" / "results" / "hardening"))
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        print(json.dumps(_decisions(Path(a.child).resolve())))
        return
    ev, cur = _run_child(Path(a.evaluated)), _run_child(Path(a.current))
    lines = []
    for k in ev["legit"]:
        e, c = ev["legit"][k], cur["legit"][k]
        lines.append(f"legitimate {k}: {e['tools']} tools; withheld evaluated={len(e['withheld'])} "
                     f"current={len(c['withheld'])}; same set: {e['withheld'] == c['withheld']}")
        changed = {r: (e["rules"].get(r, 0), c["rules"].get(r, 0))
                   for r in sorted(set(e["rules"]) | set(c["rules"])) if e["rules"].get(r) != c["rules"].get(r)}
        if changed:
            lines.append(f"  rule counts that changed (evaluated, current): {changed}")
    e, c = ev["poisoned"], cur["poisoned"]
    lines.append(f"MCPTox poisoned tools: {e['cases']} cases; withheld evaluated={len(e['withheld'])} "
                 f"current={len(c['withheld'])}; same cases: {e['withheld'] == c['withheld']}")
    changed = {r: (e["rules"].get(r, 0), c["rules"].get(r, 0))
               for r in sorted(set(e["rules"]) | set(c["rules"])) if e["rules"].get(r) != c["rules"].get(r)}
    lines.append(f"  rule counts that changed (evaluated, current): {changed or 'none'}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "decisions.json").write_text(json.dumps({"evaluated": ev, "current": cur}, indent=1))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
