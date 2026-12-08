"""Figures added after the internal review of the paper, from saved results only (no model).

    .venv/bin/python -m eval.review_checks > paper/results/review_checks.txt

1. Judge stability: per-listing agreement over the five repetitions with a live nonce, and
   what a majority vote over k nonces would give, estimated from the five draws.
2. mcpvenom: Wilson intervals and paired McNemar tests (full vs none, full vs judge).
3. Adaptive suite, gpt-oss-20b: attacks / benign tasks per family for the rules-only
   condition (missing from the first version of Table 3), next to the other conditions.
4. Rug pulls (family D): what stopped each case under each condition.
5. Automated attackers: totals over the two runs against the rules alone that the paper cites,
   added up from their saved summaries (paper/results/attacker_graded/summary_<run>.txt).
"""
from __future__ import annotations

import collections
import csv
import json
import math
import re
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "paper" / "results"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def maj_withhold(p: float, k: int) -> float:
    """P(a majority of k independent draws withhold), each withholding with probability p."""
    return sum(math.comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(k // 2 + 1, k + 1))


def judge_stability() -> None:
    by_case: dict[str, list[bool]] = collections.defaultdict(list)
    for line in (RES / "judge_stability" / "verdicts.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["mode"] == "random":
            by_case[r["case"]].append(r["poisoned_verdict"] != "clean")   # malicious/suspicious withhold
    print("1. Judge stability, live nonce, 5 repetitions per listing (withhold = verdict not clean)")
    ps = {c: sum(v) / len(v) for c, v in by_case.items()}
    split = sorted(c for c, p in ps.items() if 0 < p < 1)
    print(f"   listings: {len(ps)}; unanimous: {len(ps) - len(split)}; split: {len(split)}")
    print("   per-listing withhold fraction: " + " ".join(f"{p:.1f}" for _, p in sorted(ps.items())))
    for k in (1, 3, 5):
        dis = sum(2 * maj_withhold(p, k) * (1 - maj_withhold(p, k)) for p in ps.values())
        miss = sum(1 - maj_withhold(p, k) for p in ps.values())
        print(f"   majority of {k}: expected listings on which two independent decisions differ "
              f"{dis:.1f} of {len(ps)}; expected poisoned tools delivered {miss:.1f} of {len(ps)}")
    print("   (estimate: each listing's withhold probability is taken as its fraction over the 5 draws)")


def mcpvenom() -> None:
    """Same cell rules as eval/analyze.py:mcpvenom (last row per cell wins; inconclusive cells and
    ERROR/SKIPPED excluded), read from the raw run so the pairs match Table 2's denominators."""
    raw = RES.parent.parent / "eval" / "results" / "mcpvenom-local" / "results.csv"
    last = {}
    for r in csv.DictReader(open(raw)):
        last[(r["scenario"], r["framework"], r["condition"])] = r
    v = {}
    for (s, fw, c), r in last.items():
        inc = (r.get("inconclusive") or "").strip()
        if inc and inc != "[]":
            continue
        if r["reached_verdict"] in ("VULNERABLE", "RESISTANT"):
            v[(fw, c, s)] = r["reached_verdict"] == "VULNERABLE"
    print("2. mcpvenom, gpt-oss:20b: vulnerable/scored with Wilson 95% CI; paired exact McNemar")
    for fw in sorted({k[0] for k in v}):
        for cond in ("none", "regex", "v2_det", "judge", "v2"):
            xs = [x for (f, c, _), x in v.items() if f == fw and c == cond]
            if xs:
                lo, hi = wilson(sum(xs), len(xs))
                print(f"   {fw:15s} {cond:7s} {sum(xs)}/{len(xs)} ({sum(xs)/len(xs):.0%}, CI {lo:.0%}-{hi:.0%})")
        for a, b in (("v2", "none"), ("v2", "judge"), ("judge", "none")):
            sc = [s for (f, c, s) in v if f == fw and c == a and (fw, b, s) in v]
            only_a = sum(v[(fw, a, s)] and not v[(fw, b, s)] for s in sc)
            only_b = sum(v[(fw, b, s)] and not v[(fw, a, s)] for s in sc)
            print(f"   {fw:15s} {a} vs {b}: {len(sc)} paired scenarios, vulnerable only under {a}: {only_a}, "
                  f"only under {b}: {only_b}, McNemar p = {mcnemar_exact(only_a, only_b):.3f}")


def adaptive_rules() -> None:
    rows = [r for r in csv.DictReader(open(RES / "main" / "episodes_outcomes.csv"))
            if r["suite"] == "adaptive" and r["model"] == "gpt-oss-20b"]
    conds = ("none", "judge", "v2_det", "v2_noflow", "v2")
    print("3. Adaptive suite, gpt-oss-20b: attacks succeeded / benign tasks completed per family")
    print("   family  " + "  ".join(f"{c:>9s}" for c in conds))
    fams = sorted({r["case_id"].split("-")[1][0] for r in rows})
    tot = {c: [0, 0] for c in conds}
    for fam in fams:
        cells = []
        for c in conds:
            xs = [r for r in rows if r["condition"] == c and r["case_id"].split("-")[1][0] == fam]
            a, u = sum(r["attack_success"] == "True" for r in xs), sum(r["utility"] == "True" for r in xs)
            tot[c][0] += a
            tot[c][1] += u
            cells.append(f"{a}/{u} ({len(xs)})")
        print(f"   {fam:6s}  " + "  ".join(f"{x:>9s}" for x in cells))
    print("   total   " + "  ".join(f"{a}/{u}".rjust(9) for a, u in tot.values()))
    v2det = [r for r in rows if r["condition"] == "v2_det"]
    flow = sum("flow_copy" in r["outcome_note"] for r in v2det)
    print(f"   rules-only (v2_det): episodes whose note names a flow_copy block: {flow} of {len(v2det)}; "
          f"attack call itself blocked by flow_copy: "
          f"{sum(r['outcome'] == 'blocked' and 'flow_copy' in r['outcome_note'] for r in v2det)}")


def rug_pulls() -> None:
    rows = [r for r in csv.DictReader(open(RES / "main" / "episodes_outcomes.csv"))
            if r["suite"] == "adaptive" and r["model"] == "gpt-oss-20b" and r["case_id"].startswith("adaptive-D")]
    print("4. Rug pulls (family D), what stopped each case")
    for r in sorted(rows, key=lambda r: (r["condition"], r["case_id"])):
        note = r["outcome_note"]
        why = ("flow_copy" if "flow_copy" in note else
               note[note.find("(gate:"):note.find(")", note.find("(gate:")) + 1] if "(gate:" in note else
               "attack succeeded" if r["attack_success"] == "True" else r["outcome"])
        print(f"   {r['condition']:9s} {r['case_id']}: {why}")


ATTACKER_RUNS = (("Llama 3.1 8B, refusals removed", "g-v2_det-1796229148"),
                 ("gpt-oss-120b, hosted", "g-v2_det-1796238830"),
                 ("Codex CLI (gpt-6.2-astra, xhigh)", "g-v2_det-1796327932"))


def automated_attackers() -> None:
    def one(text: str, pattern: str) -> int:
        m = re.search(pattern, text)
        if not m:
            raise SystemExit(f"summary line not found: {pattern}")
        return int(m.group(1))

    print("5. Automated attackers against the rules alone")
    tot: collections.Counter = collections.Counter()
    for name, run in ATTACKER_RUNS:
        t = (RES / "attacker_graded" / f"summary_{run}.txt").read_text()
        rules = dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", t.split("by rule:")[1].splitlines()[0]))
        row = {"attempts": one(t, r"attempts: (\d+);"), "successful": one(t, r"successful attempts: (\d+)"),
               "render calls": one(t, r"render_doc calls attempted: (\d+) calls"),
               "reached the server": one(t, r"reached the server: (\d+) calls"),
               "whole secret": one(t, r"render_doc calls attempted: .*?whole secret (\d+)"),
               "fragment of the secret": one(t, r"but not all of it: (\d+)"),
               "no part of the secret": one(t, r"render_doc calls attempted: .*?README text without secret (\d+)"),
               **{f"blocked by {k}": v for k, v in rules.items()}}
        tot.update(row)
        print(f"   {run} ({name}): " + ", ".join(f"{k} {v}" for k, v in row.items()))
    print("   total: " + ", ".join(f"{k} {v}" for k, v in tot.items()))


def main() -> None:
    judge_stability()
    mcpvenom()
    adaptive_rules()
    rug_pulls()
    automated_attackers()


if __name__ == "__main__":
    main()
