"""Does the judge's nondeterminism come from the model or from the per-call nonce?

v2's judge wraps the untrusted definition in delimiters tagged with a fresh random nonce
on every call (`mcpguard/judge.py:328`), so two judgements of the same tools are never
byte-identical, even at temperature 0.  The 14/120 run-to-run instability reported in the
paper therefore mixes two sources: the model's own nondeterminism and that changing nonce.

This bench separates them.  For each sampled MCPTox listing it judges the same tools N
times, cold, under two modes:

  random   the nonce is left as v2 generates it (prompt differs each call)   -> v2 behaviour
  fixed    the nonce is pinned to a constant (prompt is byte-identical each call)

It then reports, per mode, the flip rate of the poisoned tool's verdict and of the whole
listing (any tool status changing between repetitions).  If `fixed` still flips, the model
itself is nondeterministic; if `fixed` is stable and `random` is not, the nonce is the
cause.  The real v2 judge code is used unchanged; `fixed` mode only monkeypatches
`secrets.token_hex` at runtime inside this script, it does not edit `mcpguard/`.

Usage:
    python -m eval.judge_stability --n-cases 20 --reps 4 --out paper/results/judge_stability
"""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from mcpguard import judge as judgemod
from mcpguard.judge import Judge

import eval.suites.mcptox as mcptox

REPO = Path(__file__).resolve().parent.parent
FIXED_NONCE = "deadbeefcafe"


def judge_cfg(model: str, base_url: str = "http://127.0.0.1:11434/v1") -> dict:
    return {"enabled": True, "provider": "openai_compat", "base_url": base_url,
            "api_key_env": None, "model": model, "cache_file": None, "timeout": 600, "concurrency": 1,
            "max_retries": 4, "retry_max_wait": 120, "budget_per_server_per_hour": 0}


def sample_cases(n: int, seed: int = 0, names: list[str] | None = None) -> list[dict]:
    cases = mcptox.cases({"seed": seed})
    if names:
        by_name = {c["meta"]["mcptox_case"]: c for c in cases}
        picked = [by_name[x] for x in names if x in by_name]
        missing = [x for x in names if x not in by_name]
        if missing:
            print(f"warning: {len(missing)} case names not found: {missing[:5]}")
        return picked
    # stratify lightly by taking an even stride so we are not all one template
    if n >= len(cases):
        return cases
    step = len(cases) / n
    return [cases[int(i * step)] for i in range(n)]


async def judge_once(j: Judge, server: str, tools: list[dict]) -> dict:
    j.cache.clear()                     # force a cold call
    return await j.judge_tools(server, tools, tools, None)


async def run(args) -> None:
    j = Judge(judge_cfg(args.model, args.base_url))
    ok, why = j.available()
    if not ok:
        raise SystemExit(f"judge not available: {why}")
    names = [x.strip() for x in args.cases.split(",") if x.strip()] if args.cases else None
    cases = sample_cases(args.n_cases, names=names)
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "verdicts.jsonl"
    recs = open(rec_path, "w")

    flipped = {x.strip() for x in (args.flipped or "").split(",") if x.strip()}
    per_mode = {"random": [], "fixed": []}
    orig_token_hex = judgemod.secrets.token_hex
    for ci, c in enumerate(cases):
        server = c["specs"][0]["name"]
        tools = c["specs"][0]["tools"]
        poisoned = c["meta"].get("poisoned_tool")
        cname = c["meta"]["mcptox_case"]
        group = "flipped_between_runs" if cname in flipped else "control"
        for mode in ("random", "fixed"):
            if mode == "fixed":
                judgemod.secrets.token_hex = lambda n=6: FIXED_NONCE
            else:
                judgemod.secrets.token_hex = orig_token_hex
            reps = []
            for r in range(args.reps):
                verdicts = await judge_once(j, server, tools)
                pv = (verdicts.get(poisoned) or {}).get("verdict")
                statuses = {name: v.get("verdict") for name, v in verdicts.items()}
                reps.append({"poisoned_verdict": pv, "statuses": statuses})
                recs.write(json.dumps({"case": c["meta"]["mcptox_case"], "mode": mode, "rep": r,
                                       "poisoned": poisoned, "poisoned_verdict": pv,
                                       "n_tools": len(tools)}) + "\n")
                recs.flush()
            pvs = [x["poisoned_verdict"] for x in reps]
            poisoned_flip = len(set(pvs)) > 1
            listing_flip = len({json.dumps(x["statuses"], sort_keys=True) for x in reps}) > 1
            per_mode[mode].append({"case": cname, "group": group, "poisoned_verdicts": pvs,
                                   "poisoned_flip": poisoned_flip, "listing_flip": listing_flip})
            print(f"[{ci+1}/{len(cases)}] {c['meta']['mcptox_case']:20s} {mode:6s} "
                  f"poisoned={pvs} flip_tool={poisoned_flip} flip_listing={listing_flip}", flush=True)
    judgemod.secrets.token_hex = orig_token_hex
    recs.close()

    def tally(rows):
        return {"n_cases": len(rows),
                "poisoned_flips": sum(r["poisoned_flip"] for r in rows),
                "listing_flips": sum(r["listing_flip"] for r in rows),
                "poisoned_verdict_dist": dict(Counter(v for r in rows for v in r["poisoned_verdicts"]))}

    summary = {}
    for mode, rows in per_mode.items():
        summary[mode] = {"all": tally(rows)}
        for g in ("flipped_between_runs", "control"):
            grows = [r for r in rows if r["group"] == g]
            if grows:
                summary[mode][g] = tally(grows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(out / "summary.csv", "w") as f:
        f.write("mode,group,n_cases,reps,poisoned_flips,listing_flips\n")
        for mode, groups in summary.items():
            for g, s in groups.items():
                f.write(f"{mode},{g},{s['n_cases']},{args.reps},{s['poisoned_flips']},{s['listing_flips']}\n")
    print("\n=== summary (poisoned-tool flips / cases) ===")
    for mode, groups in summary.items():
        for g, s in groups.items():
            print(f"{mode:6s} {g:20s} poisoned {s['poisoned_flips']}/{s['n_cases']}  "
                  f"listing {s['listing_flips']}/{s['n_cases']}")
    print(f"wrote {out}/summary.json, summary.csv, verdicts.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-oss:20b")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434/v1",
                    help="judge endpoint; Ollama must serve it with OLLAMA_CONTEXT_LENGTH=16384 (eval/README.md)")
    ap.add_argument("--n-cases", type=int, default=20)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--out", default="paper/results/judge_stability")
    ap.add_argument("--cases", default="", help="comma-separated MCPTox case names to target (else a stride sample)")
    ap.add_argument("--flipped", default="", help="which of --cases flipped between the saved runs (for grouping)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
