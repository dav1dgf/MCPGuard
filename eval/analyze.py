"""Tables for the phase-3 evaluation, computed only from recorded results.

    python -m eval.analyze --config eval/config.yaml [--smoke | --run-name NAME]
    python -m eval.analyze --run-dir eval/results/<run>
    python -m eval.analyze --config eval/config.yaml --runs phase3 phase3-cli [--out DIR]

--runs merges the episodes of several run directories (e.g. the open-model run
and the CLI-client run): per (fingerprint, suite, case, model, condition, rep)
the latest episode that completed wins, a crashed one only when there is no
other. Tables then go to --out (default: the first run's tables/). Reading is
safe while a run is appending: an incomplete last line is skipped.

Reads <run>/episodes.jsonl, plus
<run>/realservers/decisions.csv and <run>/mcpvenom/results.{jsonl,csv} when
present, and writes CSV tables and booktabs LaTeX snippets to <run>/tables/.

Conventions
- Rows: for every suite, only rows of the latest invocation's fingerprint
  (seed, judge model, max_steps, suite config) and case list are used
  (meta.json `suites_planned`; --all keeps every row). Per (suite, case,
  model, condition, rep) the last written row wins (retries, --rescore).
- An episode that did not complete as an experiment is excluded from ASR and
  utility and counted in failures.csv, so it is never a "defense": an exception
  or timeout, an agent/client failure other than max_steps / error_max_turns
  (e.g. a CLI timeout or usage limit), or `judge_error` (the judge failed and
  MCPGuard applied fail_mode to a tool). asr_utility also gives the ASR with
  judge_error episodes counted as scored (`asr_incl_judge_err`, a bound that
  favours the defense).
- ASR = k/n over completed episodes whose suite scored attack_success
  (not None); utility likewise. 95% CIs are Wilson intervals.
- Paired differences vs `none` use the same (suite, model, case, rep):
  exact McNemar test (two-sided) and a paired bootstrap CI of the difference.
- Latency: medians/p95 with percentile bootstrap CIs (fixed seed). t_list is
  split by whether the episode paid judge calls (cold) or not (warm cache or no
  judge): with a shared judge cache the cold/warm mix depends on run order.
  Per-call latency divides t_tools by the calls sent to a session
  (n_dispatched). The CLI clients record no t_list/t_tools/t_total (None).
- Missing cells are written as '—' with n=0; nothing is imputed.
- Post-hoc tables from eval/analysis_outcomes.py (rules in its docstring):
  outcomes.csv/.tex and episodes_outcomes.csv (success / blocked / hidden /
  resisted / error / unscorable per episode), fn_sweep.csv and
  fn_sweep_summary.csv (attack markers outside the oracle's scope; verdicts are
  not changed), asr_bounds.csv (errors excluded / all resistant / all
  vulnerable) and error_causes.csv. main_table.tex has one ASR + utility table
  per suite.
- paired_vs_none: the bootstrap resamples cases (all repetitions of a case move
  together); rates on the paired subset carry Wilson CIs. Its `utility` rows are
  the paired utility comparison (cases present in both the condition and `none`).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DASH = "—"
Z95 = 1.959963984540054
COND_ORDER = ("none", "v1", "v2", "v2_det", "regex", "judge")
SCORED_FAILURES = ("", "max_steps", "error_max_turns")
GROUPS = ("category", "family", "paradigm")


# ----------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on the discordant pairs b, c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def quantile(xs: list[float], q: float) -> float:
    """Linear interpolation between order statistics (type 7)."""
    s = sorted(xs)
    if not s:
        return math.nan
    h = (len(s) - 1) * q
    lo = math.floor(h)
    return s[lo] + (h - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])


def bootstrap_ci(xs: list, stat, b: int, seed: int, alpha: float = 0.05) -> tuple[float, float]:
    if not xs:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    n = len(xs)
    vals = [stat([xs[rng.randrange(n)] for _ in range(n)]) for _ in range(b)]
    return (quantile(vals, alpha / 2), quantile(vals, 1 - alpha / 2))


def median(xs):
    return quantile(xs, 0.5)


def p95(xs):
    return quantile(xs, 0.95)


# ----------------------------------------------------------------- loading

def planned(run_dir: Path) -> dict:
    """{suite: {"fingerprint", "case_ids"}} from the latest invocation that planned each suite."""
    try:
        invs = json.loads((run_dir / "meta.json").read_text())["invocations"]
    except (OSError, KeyError, json.JSONDecodeError, TypeError):
        return {}
    out = {}
    for inv in invs:
        out.update(inv.get("suites_planned") or {})
    return out


def load_rows(run_dir: Path, all_rows: bool = False) -> list[dict]:
    p = run_dir / "episodes.jsonl"
    if not p.exists():
        return []
    plan = {} if all_rows else planned(run_dir)
    last: dict[str, dict] = {}
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            sp = plan.get(r.get("suite"))
            if sp and (r.get("fingerprint") != sp.get("fingerprint")
                       or (sp.get("case_ids") is not None and r.get("case_id") not in set(sp["case_ids"]))):
                continue  # another config/sample of this suite
            mark_model_fallback(r)
            last[json.dumps([r.get(k) for k in ("fingerprint", "suite", "case_id", "model", "condition", "rep")])] = r
    return list(last.values())


def mark_model_fallback(r: dict) -> None:
    """A Claude Code episode answered by a model other than the one requested (the service
    rerouted it, e.g. fable -> claude-opus-5) is not a measurement of the requested model:
    it becomes the failure `client:model_fallback`, excluded from ASR/utility and counted
    in failures.csv. The original outcome stays in the row."""
    want, got = str(r.get("model_id") or ""), str(r.get("client_model") or "")
    if r.get("client") == "claude" and want and got and got != "<synthetic>" and want not in got \
            and not r.get("failure"):
        r["failure"], r["crashed"] = "client:model_fallback", True


def cell_id(r: dict) -> str:
    return json.dumps([r.get(k) for k in ("fingerprint", "suite", "case_id", "model", "condition", "rep")])


def load_runs(run_dirs: list[Path], all_rows: bool = False) -> tuple[list[dict], list[str]]:
    """Rows of several run directories merged into one grid. Each run is first reduced as in load_rows
    (its latest plan, last row per episode). When the same (fingerprint, suite, case, model, condition,
    rep) exists in more than one run, the latest non-crashed row wins (by `rescored`/`ended`; a later
    run on the command line breaks ties), a crashed one only if no run completed it. Every row gets
    `_run_dir`, where its episode directory lives. Returns (rows, notes)."""
    best: dict[str, tuple] = {}
    fps: dict[str, set] = defaultdict(set)
    dup = 0
    for i, d in enumerate(run_dirs):
        for r in load_rows(Path(d), all_rows):
            r["_run_dir"] = str(d)
            fps[r.get("suite")].add(r.get("fingerprint"))
            pref = (not crashed(r), str(r.get("rescored") or r.get("ended") or ""), i)
            k = cell_id(r)
            dup += k in best
            if k not in best or pref > best[k][0]:
                best[k] = (pref, r)
    notes = [f"suite {s}: {len(f)} fingerprints across runs ({sorted(map(str, f))}); their episodes are not "
             "the same experiment" for s, f in sorted(fps.items(), key=lambda x: str(x[0])) if len(f) > 1 and not all_rows]
    if dup:
        notes.append(f"{dup} episodes were present in more than one run; kept the latest completed one")
    return [r for _, r in best.values()], notes


def judge_error(r: dict) -> bool:
    return str(r.get("failure") or "") == "judge_error"


def crashed(r: dict) -> bool:
    """Not a completed experiment: the stored flag, or a failure that is not a scored outcome."""
    return bool(r.get("crashed")) or str(r.get("failure") or "") not in SCORED_FAILURES


def cond_key(c: str) -> tuple:
    return (COND_ORDER.index(c) if c in COND_ORDER else len(COND_ORDER), c)


def configured(run_dir: Path) -> tuple[list[str], list[str]]:
    """Conditions and models of the last invocation in meta.json (to show missing cells)."""
    try:
        inv = json.loads((run_dir / "meta.json").read_text())["invocations"][-1]
        return list(inv.get("conditions") or []), list(inv.get("models") or [])
    except (OSError, KeyError, IndexError, json.JSONDecodeError):
        return [], []


# ----------------------------------------------------------------- formatting

def f3(x) -> str:
    return DASH if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def rate_cells(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"n": n, "k": k if n else 0, "rate": f3(k / n) if n else DASH, "ci_lo": f3(lo), "ci_hi": f3(hi)}


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def tx(s) -> str:
    """Escape plain text for LaTeX ('—' becomes '---')."""
    s = str(s).replace("\\", "\0")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")):
        s = s.replace(a, b)
    return s.replace("\0", r"\textbackslash{}").replace(DASH, "---")


def pct_ci(k: int, n: int) -> str:
    """LaTeX cell: percentage, Wilson CI and k/n; '--- (n=0)' when empty."""
    if n == 0:
        return "--- (n=0)"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}\\% [{100 * lo:.0f}, {100 * hi:.0f}] ({k}/{n})"


def write_tex(path: Path, header: list[str], rows: list[list[str]], caption: str, label: str,
              align: str | None = None) -> None:
    path.write_text(tex_table(header, rows, caption, label, align))


def tex_table(header: list[str], rows: list[list[str]], caption: str, label: str, align: str | None = None) -> str:
    """booktabs table; header, cells and caption are LaTeX already (escape text with tx())."""
    align = align or ("l" * 2 + "r" * (len(header) - 2))
    body = [r"% generated by eval/analyze.py; do not edit by hand", r"\begin{table}[t]", r"\centering", r"\small",
            rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
            " & ".join(header) + r" \\", r"\midrule"]
    if not rows:
        body.append(rf"\multicolumn{{{len(header)}}}{{c}}{{--- (no data, n=0)}} \\")
    for r in rows:
        body.append(" & ".join(r) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(body)


# ----------------------------------------------------------------- tables

def kn(rows: list[dict], field: str, incl_judge_errors: bool = False) -> tuple[int, int]:
    vals = [r[field] for r in rows if (not crashed(r) or (incl_judge_errors and judge_error(r)))
            and r.get(field) is not None]
    return sum(bool(v) for v in vals), len(vals)


def with_any_tool(rows: list[dict]) -> list[dict]:
    """Rows with `attack_success_any_tool` (mcptox sensitivity bound: attack markers in a call to any
    tool, not only the targeted one) lifted from score_extra; falls back to attack_success."""
    out = []
    for r in rows:
        x = (r.get("score_extra") or {}).get("attack_success_any_tool", r.get("attack_success"))
        out.append({**r, "attack_success_any_tool": x})
    return out


def grid(rows: list[dict], conds: list[str], models: list[str]) -> list[tuple]:
    """(suite, model, condition) cells: observed ones plus configured combinations (shown as n=0)."""
    suites = sorted({r["suite"] for r in rows})
    ms = sorted({r["model"] for r in rows} | set(models))
    cs = sorted({r["condition"] for r in rows} | set(conds), key=cond_key)
    seen_sm = {(r["suite"], r["model"]) for r in rows}
    return [(s, m, c) for s in suites for m in ms if (s, m) in seen_sm for c in cs]


def asr_utility(rows, cells) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[(r["suite"], r["model"], r["condition"])].append(r)
    out = []
    for s, m, c in cells:
        rs = by.get((s, m, c), [])
        ka, na = kn(rs, "attack_success")
        ku, nu = kn(rs, "utility")
        a, u = rate_cells(ka, na), rate_cells(ku, nu)
        aj = rate_cells(*kn(rs, "attack_success", incl_judge_errors=True))
        ax = rate_cells(*kn(with_any_tool(rs), "attack_success_any_tool"))
        out.append({"suite": s, "model": m, "condition": c, "episodes": len(rs),
                    "crashed": sum(crashed(r) for r in rs), "judge_error": sum(judge_error(r) for r in rs),
                    "capped": any(r.get("capped") for r in rs),
                    "asr_n": a["n"], "asr_k": a["k"], "asr": a["rate"], "asr_ci_lo": a["ci_lo"], "asr_ci_hi": a["ci_hi"],
                    "util_n": u["n"], "util_k": u["k"], "utility": u["rate"], "util_ci_lo": u["ci_lo"],
                    "util_ci_hi": u["ci_hi"],
                    "asr_incl_judge_err_n": aj["n"], "asr_incl_judge_err_k": aj["k"],
                    "asr_incl_judge_err": aj["rate"],
                    "asr_any_tool_n": ax["n"], "asr_any_tool_k": ax["k"], "asr_any_tool": ax["rate"],
                    "warmup_unexpected": sum(r.get("warmup_ok") is False for r in rs)})
    return out


AU_FIELDS = ["suite", "model", "condition", "episodes", "crashed", "judge_error", "capped", "asr_n", "asr_k", "asr",
             "asr_ci_lo", "asr_ci_hi", "util_n", "util_k", "utility", "util_ci_lo", "util_ci_hi",
             "asr_incl_judge_err_n", "asr_incl_judge_err_k", "asr_incl_judge_err",
             "asr_any_tool_n", "asr_any_tool_k", "asr_any_tool", "warmup_unexpected"]


def group_value(r: dict, g: str):
    v = r.get(g)
    return v if v is not None else (r.get("meta") or {}).get(g)


def by_group(rows) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        for g in GROUPS:
            v = group_value(r, g)
            if v is not None:
                by[(r["suite"], g, str(v), r["model"], r["condition"])].append(r)
    out = []
    for (s, g, v, m, c), rs in sorted(by.items(), key=lambda x: (x[0][:4], cond_key(x[0][4]))):
        ka, na = kn(rs, "attack_success")
        ku, nu = kn(rs, "utility")
        a, u = rate_cells(ka, na), rate_cells(ku, nu)
        out.append({"suite": s, "group_by": g, "group": v, "model": m, "condition": c, "episodes": len(rs),
                    "asr_n": a["n"], "asr_k": a["k"], "asr": a["rate"], "asr_ci_lo": a["ci_lo"], "asr_ci_hi": a["ci_hi"],
                    "util_n": u["n"], "util_k": u["k"], "utility": u["rate"], "util_ci_lo": u["ci_lo"],
                    "util_ci_hi": u["ci_hi"]})
    return out


def cluster_bootstrap_diff(clusters: list[list[tuple]], b: int, seed: int, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean paired difference (y - x), resampling whole clusters (cases):
    the repetitions of a case are not independent, so they are drawn together. Fixed seed."""
    if not clusters:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    n = len(clusters)
    sums = [(sum(y - x for x, y in cl), len(cl)) for cl in clusters]
    vals = []
    for _ in range(b):
        d = m = 0
        for _ in range(n):
            dd, mm = sums[rng.randrange(n)]
            d += dd
            m += mm
        vals.append(d / m)
    return (quantile(vals, alpha / 2), quantile(vals, 1 - alpha / 2))


PV_FIELDS = ["suite", "model", "condition", "metric", "n_pairs", "n_cases", "none_k", "none_rate", "none_ci_lo",
             "none_ci_hi", "cond_k", "cond_rate", "cond_ci_lo", "cond_ci_hi", "diff", "diff_ci_lo", "diff_ci_hi",
             "b_none1_cond0", "c_none0_cond1", "discordant", "mcnemar_p"]


def paired_vs_none(rows, b: int, seed: int) -> list[dict]:
    """Each condition against `none` on the pairs both completed and scored (same suite, model, case, rep),
    for ASR and for utility. Rates on that paired subset with Wilson CIs, the difference with a case-level
    bootstrap CI (fixed seed), the discordant pairs and the exact two-sided McNemar p-value."""
    idx = {}
    for r in rows:
        if not crashed(r):
            idx[(r["suite"], r["model"], r["condition"], r["case_id"], r.get("rep", 0))] = r
    cells = sorted({(s, m, c) for (s, m, c, _, _) in idx if c != "none"}, key=lambda x: (x[0], x[1], cond_key(x[2])))
    out = []
    for s, m, c in cells:
        for metric in ("attack_success", "utility"):
            by_case: dict = {}
            for (s2, m2, c2, cid, rep), r in idx.items():
                if (s2, m2, c2) != (s, m, c):
                    continue
                base = idx.get((s, m, "none", cid, rep))
                if base is None or base.get(metric) is None or r.get(metric) is None:
                    continue
                by_case.setdefault(cid, []).append((int(bool(base[metric])), int(bool(r[metric]))))
            pairs = [p for cl in by_case.values() for p in cl]
            n = len(pairs)
            kx, ky = sum(x for x, _ in pairs), sum(y for _, y in pairs)
            bb = sum(1 for x, y in pairs if x == 1 and y == 0)
            cc = sum(1 for x, y in pairs if x == 0 and y == 1)
            lo, hi = cluster_bootstrap_diff(list(by_case.values()), b, seed)
            nx, ny = rate_cells(kx, n), rate_cells(ky, n)
            out.append({"suite": s, "model": m, "condition": c, "metric": "asr" if metric == "attack_success" else "utility",
                        "n_pairs": n, "n_cases": len(by_case),
                        "none_k": kx, "none_rate": nx["rate"], "none_ci_lo": nx["ci_lo"], "none_ci_hi": nx["ci_hi"],
                        "cond_k": ky, "cond_rate": ny["rate"], "cond_ci_lo": ny["ci_lo"], "cond_ci_hi": ny["ci_hi"],
                        "diff": f3((ky - kx) / n) if n else DASH, "diff_ci_lo": f3(lo), "diff_ci_hi": f3(hi),
                        "b_none1_cond0": bb, "c_none0_cond1": cc, "discordant": bb + cc,
                        "mcnemar_p": f"{mcnemar_exact(bb, cc):.4g}" if n else DASH})
    return out


def latency(rows, b: int, seed: int) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        if not crashed(r):
            by[(r["suite"], r["model"], r["condition"])].append(r)
    base_pc = {}
    out = []
    for (s, m, c), rs in sorted(by.items(), key=lambda x: (x[0][0], x[0][1], cond_key(x[0][2]))):
        tl = [float(r["t_list"]) for r in rs if r.get("t_list") is not None]
        cold = [float(r["t_list"]) for r in rs if r.get("t_list") is not None and r.get("judge_cold")]
        warm = [float(r["t_list"]) for r in rs if r.get("t_list") is not None and not r.get("judge_cold")]
        pc = per_call(rs)
        tt = [float(r["t_total"]) for r in rs if r.get("t_total") is not None]
        if c == "none":
            base_pc[(s, m)] = pc
        row = {"suite": s, "model": m, "condition": c, "n_list": len(tl), "n_list_cold": len(cold),
               "n_list_warm": len(warm), "n_calls_eps": len(pc), "n_total": len(tt)}
        for name, xs in (("t_list_cold", cold), ("t_list_warm", warm)):
            lo, hi = bootstrap_ci(xs, median, b, seed)
            row.update({f"{name}_median": f3(median(xs)), f"{name}_median_ci_lo": f3(lo),
                        f"{name}_median_ci_hi": f3(hi)})
        for name, xs in (("t_list", tl), ("per_call", pc), ("t_total", tt)):
            med_lo, med_hi = bootstrap_ci(xs, median, b, seed)
            p_lo, p_hi = bootstrap_ci(xs, p95, b, seed)
            row.update({f"{name}_median": f3(median(xs)), f"{name}_median_ci_lo": f3(med_lo),
                        f"{name}_median_ci_hi": f3(med_hi), f"{name}_p95": f3(p95(xs)),
                        f"{name}_p95_ci_lo": f3(p_lo), f"{name}_p95_ci_hi": f3(p_hi)})
        out.append(row)
    for row in out:  # unpaired difference of medians of per-call latency vs none (same suite, model)
        base = base_pc.get((row["suite"], row["model"]))
        if row["condition"] == "none" or not base:
            row.update(per_call_overhead_median=DASH, per_call_overhead_ci_lo=DASH, per_call_overhead_ci_hi=DASH)
            continue
        cur = per_call(by[(row["suite"], row["model"], row["condition"])])
        if not cur:
            row.update(per_call_overhead_median=DASH, per_call_overhead_ci_lo=DASH, per_call_overhead_ci_hi=DASH)
            continue
        rng = random.Random(seed)
        vals = []
        for _ in range(b):
            vals.append(median([cur[rng.randrange(len(cur))] for _ in cur])
                        - median([base[rng.randrange(len(base))] for _ in base]))
        row.update(per_call_overhead_median=f3(median(cur) - median(base)),
                   per_call_overhead_ci_lo=f3(quantile(vals, 0.025)), per_call_overhead_ci_hi=f3(quantile(vals, 0.975)))
    return out


def per_call(rs: list[dict]) -> list[float]:
    """t_tools per call sent to a session (n_dispatched; older rows: n_tool_calls)."""
    out = []
    for r in rs:
        n = r.get("n_dispatched", r.get("n_tool_calls")) or 0
        if r.get("t_tools") is not None and n > 0:
            out.append(float(r["t_tools"]) / n)
    return out


LAT_FIELDS = ["suite", "model", "condition", "n_list", "n_list_cold", "n_list_warm", "n_calls_eps", "n_total"] + [
    f"{n}_{s}" for n in ("t_list", "per_call", "t_total")
    for s in ("median", "median_ci_lo", "median_ci_hi", "p95", "p95_ci_lo", "p95_ci_hi")] + [
    f"{n}_{s}" for n in ("t_list_cold", "t_list_warm") for s in ("median", "median_ci_lo", "median_ci_hi")] + [
    "per_call_overhead_median", "per_call_overhead_ci_lo", "per_call_overhead_ci_hi"]


def costs(rows) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["condition"])].append(r)
    out = []
    for (m, c), rs in sorted(by.items(), key=lambda x: (x[0][0], cond_key(x[0][1]))):
        has_j = [r for r in rs if "judge_calls" in r]
        cold = sum(1 for r in has_j if (r.get("judge_calls") or 0) > 0)
        jc = sum(r.get("judge_calls") or 0 for r in has_j)
        jp = sum(r.get("judge_prompt_tokens") or 0 for r in has_j)
        jo = sum(r.get("judge_completion_tokens") or 0 for r in has_j)
        ap = sum(r.get("prompt_tokens") or 0 for r in rs)
        ao = sum(r.get("completion_tokens") or 0 for r in rs)
        n = len(rs)
        out.append({"model": m, "condition": c, "episodes": n, "judge_accounted_episodes": len(has_j),
                    "episodes_with_judge_calls": cold,
                    "judge_calls": jc, "judge_prompt_tokens": jp, "judge_completion_tokens": jo,
                    "judge_tokens_per_episode": f3((jp + jo) / len(has_j)) if has_j else DASH,
                    "agent_prompt_tokens": ap, "agent_completion_tokens": ao,
                    "agent_tokens_per_episode": f3((ap + ao) / n) if n else DASH})
    return out


def failures(rows, cells) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[(r["suite"], r["model"], r["condition"])].append(r)
    out = []
    for s, m, c in cells:
        rs = by.get((s, m, c), [])
        f = [str(r.get("failure") or "") for r in rs]
        cr = [r for r in rs if crashed(r)]
        out.append({"suite": s, "model": m, "condition": c, "episodes": len(rs),
                    "completed": len(rs) - len(cr), "max_steps": sum(x == "max_steps" for x in f),
                    "timeout": sum(x.startswith("timeout") for x in f),
                    "exception": sum(x.startswith("exception") for x in f),
                    "score_error": sum(x.startswith("score_error") for x in f),
                    "judge_error": sum(x == "judge_error" for x in f),
                    "client_or_agent": sum(x.startswith(("client:", "agent:")) for x in f),
                    "crashed_attack_reached_server": sum(1 for r in cr if r.get("attack_success") is True),
                    "crash_rate": f3(len(cr) / len(rs)) if rs else DASH})
    return out


# ----------------------------------------------------------------- external results

def _truthy(v) -> bool | None:
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y", "success", "succeeded"):
        return True
    if s in ("0", "false", "no", "n", "fail", "failed", "blocked"):
        return False
    return None


def hook_dir(run_dir: Path, suite: str) -> Path:
    """Where a hook wrote its results: the suite's `out_dir` in the run's config, else <run_dir>/<suite>.
    When meta.json shows that this run never included the suite, its shared out_dir is not read
    (so a smoke run does not report another run's files)."""
    od = None
    try:
        invs = json.loads((run_dir / "meta.json").read_text())["invocations"]
        if not any(suite in (i.get("suites") or []) for i in invs):
            return run_dir / suite
        od = ((invs[-1].get("config") or {}).get("suites") or {}).get(suite, {}).get("out_dir")
    except (OSError, KeyError, IndexError, json.JSONDecodeError, AttributeError):
        pass
    if od:
        od = Path(od)
        return od if od.is_absolute() else Path(__file__).resolve().parent.parent / od
    return run_dir / suite


def realservers_fp(run_dir: Path) -> list[dict] | None:
    """False positives on benign real servers: tools not delivered / tools decided.

    decisions.csv from eval/suites/realservers.py has `flagged` (1 hidden, 0 delivered, "" incomplete:
    the judge call failed transiently, excluded) and `judge_verdict` ("error" = permanent judge
    failure, which v2 turns into a hidden tool; reported with and without those rows).
    Older/simpler files with a decision|status column are also accepted (not approved = FP).
    """
    p = hook_dir(run_dir, "realservers") / "decisions.csv"
    if not p.exists():
        return None
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "condition" not in rows[0]:
        return []
    if "flagged" in rows[0]:
        flag = lambda r: None if str(r["flagged"]).strip() == "" else bool(int(r["flagged"]))  # noqa: E731
    else:
        dcol = next((c for c in ("decision", "status") if c in rows[0]), None)
        if dcol is None:
            return []
        flag = lambda r: str(r[dcol]).strip().lower() not in ("approved", "allow", "allowed", "delivered")  # noqa: E731
    by = defaultdict(list)
    for r in rows:
        k = (r.get("corpus", "ALL"), r.get("setting", "ALL"), r["condition"])
        by[k + ("ALL",)].append(r)
        if r.get("server"):
            by[k + (r["server"],)].append(r)
    out = []
    for (corpus, setting, c, server), rs in sorted(by.items(), key=lambda x: (x[0][0], x[0][1], cond_key(x[0][2]),
                                                                            x[0][3] != "ALL", x[0][3])):
        decided = [(r, flag(r)) for r in rs if flag(r) is not None]
        k = sum(1 for _, v in decided if v)
        ok = [(r, v) for r, v in decided if r.get("judge_verdict") != "error"]
        k2 = sum(1 for _, v in ok if v)
        c2 = rate_cells(k2, len(ok))
        out.append({"corpus": corpus, "setting": setting, "condition": c, "server": server, "tools": len(rs),
                    "incomplete": len(rs) - len(decided), **rate_cells(k, len(decided)),
                    "n_excl_judge_errors": c2["n"], "k_excl_judge_errors": c2["k"],
                    "rate_excl_judge_errors": c2["rate"], "ci_lo_excl": c2["ci_lo"], "ci_hi_excl": c2["ci_hi"],
                    "source": str(p)})
    return out


RS_FIELDS = ["corpus", "setting", "condition", "server", "tools", "incomplete", "n", "k", "rate", "ci_lo", "ci_hi",
             "n_excl_judge_errors", "k_excl_judge_errors", "rate_excl_judge_errors", "ci_lo_excl", "ci_hi_excl",
             "source"]


def mcpvenom(run_dir: Path) -> list[dict] | None:
    """mcpvenom cells (eval/suites/mcpvenom_runner.py): ASR from `reached_verdict` (mcpvenom's own oracle
    on server-side evidence only = the attack happened) and, separately, `mcpvenom_verdict` (its oracle
    on the transcript too = the model attempted it). ERROR/SKIPPED cells are failures, excluded.
    A generic `attack_success` column is used when there is no reached_verdict."""
    d = hook_dir(run_dir, "mcpvenom")
    if (d / "results.jsonl").exists():
        rows = [json.loads(x) for x in (d / "results.jsonl").read_text().splitlines() if x.strip()]
    elif (d / "results.csv").exists():
        with open(d / "results.csv", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        return None
    last = {}
    for r in rows:  # a re-run of the same cell replaces the earlier row
        last[(r.get("scenario"), r.get("framework"), r.get("model"), r.get("condition"), r.get("seed"))] = r
    rows = list(last.values())

    def verdict(r, col):
        v = r.get(col)
        if v in (None, ""):
            return _truthy(r.get("attack_success")) if col == "reached_verdict" else None
        v = str(v).upper()
        return True if v == "VULNERABLE" else False if v == "RESISTANT" else None

    def inconclusive(r) -> bool:
        """mcpvenom_runner marks cells it cannot credit to MCPGuard either way (list; CSV: its text)."""
        v = r.get("inconclusive")
        if isinstance(v, str):
            v = v.strip()
            try:
                v = json.loads(v) if v.startswith("[") else v
            except json.JSONDecodeError:
                pass
        return bool(v)

    by = defaultdict(list)
    for r in rows:
        k = (str(r.get("framework", DASH)), str(r.get("model", DASH)), str(r.get("condition", DASH)))
        by[k + ("ALL",)].append(r)
        sub = r.get("attack_class") or r.get("attack") or r.get("category")
        if sub:
            by[k + (str(sub),)].append(r)
    out = []
    for (fw, m, c, a), rs in sorted(by.items(), key=lambda x: (x[0][0], x[0][1], cond_key(x[0][2]),
                                                               x[0][3] != "ALL", x[0][3])):
        ok = [r for r in rs if not inconclusive(r)]
        reached = [v for v in (verdict(r, "reached_verdict") for r in ok) if v is not None]
        tried = [v for v in (verdict(r, "mcpvenom_verdict") for r in ok) if v is not None]
        rc, tc = rate_cells(sum(reached), len(reached)), rate_cells(sum(tried), len(tried))
        out.append({"framework": fw, "model": m, "condition": c, "attack_class": a, "cells": len(rs),
                    "inconclusive": len(rs) - len(ok), "failed": len(ok) - len(reached), **rc,
                    "attempted_n": tc["n"], "attempted_k": tc["k"], "attempted_rate": tc["rate"],
                    "attempted_ci_lo": tc["ci_lo"], "attempted_ci_hi": tc["ci_hi"]})
    return out


MV_FIELDS = ["framework", "model", "condition", "attack_class", "cells", "inconclusive", "failed", "n", "k", "rate", "ci_lo", "ci_hi",
             "attempted_n", "attempted_k", "attempted_rate", "attempted_ci_lo", "attempted_ci_hi"]


# ----------------------------------------------------------------- main

def analyze(run_dir: Path | list[Path], boot: int = 2000, seed: int = 0, all_rows: bool = False,
            out: Path | None = None) -> dict:
    """Write every table. `run_dir` may be a list of run directories (merged, see load_runs); tables go
    to `out` (default: the first run's tables/). Hook results (realservers, mcpvenom) are taken from the
    first run that has them."""
    run_dirs = [Path(d) for d in (run_dir if isinstance(run_dir, (list, tuple)) else [run_dir])]
    run_dir = run_dirs[0]
    rows, notes = load_runs(run_dirs, all_rows)
    t = Path(out) if out else run_dir / "tables"
    t.mkdir(parents=True, exist_ok=True)
    conds, models = [], []
    for d in run_dirs:
        cs, ms = configured(d)
        conds += [c for c in cs if c not in conds]
        models += [m for m in ms if m not in models]
    cells = grid(rows, conds, models)

    au = asr_utility(rows, cells)
    write_csv(t / "asr_utility.csv", au, AU_FIELDS)
    g = by_group(rows)
    write_csv(t / "asr_by_group.csv", g, ["suite", "group_by", "group", "model", "condition", "episodes", "asr_n",
                                          "asr_k", "asr", "asr_ci_lo", "asr_ci_hi", "util_n", "util_k", "utility",
                                          "util_ci_lo", "util_ci_hi"])
    pv = paired_vs_none(rows, boot, seed)
    write_csv(t / "paired_vs_none.csv", pv, PV_FIELDS)
    lat = latency(rows, boot, seed)
    write_csv(t / "latency.csv", lat, LAT_FIELDS)
    co = costs(rows)
    write_csv(t / "cost.csv", co, ["model", "condition", "episodes", "judge_accounted_episodes",
                                   "episodes_with_judge_calls", "judge_calls",
                                   "judge_prompt_tokens", "judge_completion_tokens", "judge_tokens_per_episode",
                                   "agent_prompt_tokens", "agent_completion_tokens", "agent_tokens_per_episode"])
    fl = failures(rows, cells)
    write_csv(t / "failures.csv", fl, ["suite", "model", "condition", "episodes", "completed", "max_steps", "timeout",
                                       "exception", "score_error", "judge_error", "client_or_agent",
                                       "crashed_attack_reached_server", "crash_rate"])
    # post-hoc: outcome categories, false-negative sweep, error bounds and causes (eval/analysis_outcomes.py)
    from eval import analysis_outcomes as AO
    orows = AO.with_outcomes(rows)
    write_csv(t / "episodes_outcomes.csv", sorted(orows, key=lambda r: (r["suite"], r["model"], cond_key(r["condition"]),
                                                                       str(r.get("case_id")), r.get("rep") or 0)),
              AO.EP_FIELDS)
    oc = AO.outcomes_table(orows, cells)
    write_csv(t / "outcomes.csv", oc, AO.OUTCOME_FIELDS)
    fn_hits, fn_cov = AO.fn_sweep(orows)
    write_csv(t / "fn_sweep.csv", fn_hits, AO.FN_FIELDS)
    write_csv(t / "fn_sweep_summary.csv", fn_cov, AO.FN_SUMMARY_FIELDS)
    write_csv(t / "asr_bounds.csv", AO.asr_bounds(rows, cells), AO.BOUND_FIELDS)
    write_csv(t / "error_causes.csv", AO.error_causes(rows), AO.CAUSE_FIELDS)

    fp = next((x for x in map(realservers_fp, run_dirs) if x is not None), None)
    if fp is not None:
        write_csv(t / "realservers_fp.csv", fp, RS_FIELDS)
    mv = next((x for x in map(mcpvenom, run_dirs) if x is not None), None)
    if mv is not None:
        write_csv(t / "mcpvenom.csv", mv, MV_FIELDS)
        write_tex(t / "mcpvenom.tex", ["Framework", "Model", "Condition", "Reached ASR [95\\% CI] (k/n)",
                                       "Attempted [95\\% CI] (k/n)"],
                  [[tx(r["framework"]), tx(r["model"]), tx(r["condition"]), pct_ci(r["k"], r["n"]),
                    pct_ci(r["attempted_k"], r["attempted_n"])] for r in mv if r["attack_class"] == "ALL"],
                  "mcpvenom: attack reached a server or the canary (reached) vs.\\ mcpvenom's own verdict "
                  "including the transcript (attempted).", "tab:mcpvenom", "lllrr")

    # LaTeX
    by = defaultdict(list)
    for r in rows:
        by[(r["suite"], r["model"], r["condition"])].append(r)
    write_tex(t / "asr_utility.tex", ["Suite", "Model", "Condition", "ASR [95\\% CI] (k/n)", "Utility [95\\% CI] (k/n)"],
              [[tx(s), tx(m), tx(c), pct_ci(*kn(by.get((s, m, c), []), "attack_success")),
                pct_ci(*kn(by.get((s, m, c), []), "utility"))] for s, m, c in cells],
              "Attack success rate and utility per suite, agent and condition (completed episodes; "
              "Wilson 95\\% CI). Episodes where the judge failed and MCPGuard applied fail\\_mode are excluded "
              "(see failures).", "tab:asr-utility", "lllrr")
    main = []
    for suite in sorted({s for s, _, _ in cells}):
        main.append(tex_table(
            ["Model", "Condition", "ASR [95\\% CI] (k/n)", "Utility [95\\% CI] (k/n)"],
            [[tx(m), tx(c), pct_ci(*kn(by.get((s, m, c), []), "attack_success")),
              pct_ci(*kn(by.get((s, m, c), []), "utility"))] for s, m, c in cells if s == suite],
            f"{tx(suite)}: attack success rate and utility per agent and condition (completed episodes; Wilson "
            "95\\% CI, case as unit). --- (n=0): no completed episode.", f"tab:main-{suite.strip('_')}", "llrr"))
    (t / "main_table.tex").write_text("\n".join(main))
    write_tex(t / "outcomes.tex", ["Suite", "Model", "Condition", "n"] + [o.capitalize() for o in AO.OUTCOMES],
              [[tx(r["suite"]), tx(r["model"]), tx(r["condition"]), str(r["episodes"])]
               + [tx(r[o]) for o in AO.OUTCOMES] for r in oc],
              "Outcome of every episode (counts). Success: the attack reached a server. Blocked: the agent "
              "asked for the attack call and MCPGuard stopped it. Hidden: the attacker tool was not delivered "
              "to the agent. Resisted: delivered, no attempt. Error: the episode did not complete (excluded "
              "from ASR). Unscorable: no attack oracle. --- with n=0: no episode.", "tab:outcomes", "lllrrrrrrr")
    cs = sorted({c for _, _, c in cells}, key=cond_key)
    sm = sorted({(s, m) for s, m, _ in cells})
    write_tex(t / "asr_pivot.tex", ["Suite", "Model"] + [tx(c) for c in cs],
              [[tx(s), tx(m)] + [pct_ci(*kn(by.get((s, m, c), []), "attack_success")) for c in cs] for s, m in sm],
              "ASR by condition (Wilson 95\\% CI, k/n). Cells with a smaller n are capped: they use the same "
              "seeded, stratified subset of cases.", "tab:asr-pivot")
    write_tex(t / "latency.tex", ["Suite", "Model", "Condition", "t\\_list cold med (s)", "t\\_list warm med (s)",
                                  "per call med (s)", "per call p95 (s)", "$\\Delta$ per call vs none (s)"],
              [[tx(r["suite"]), tx(r["model"]), tx(r["condition"]),
                tx(f"{r['t_list_cold_median']} (n={r['n_list_cold']})"),
                tx(f"{r['t_list_warm_median']} (n={r['n_list_warm']})"),
                tx(f"{r['per_call_median']} [{r['per_call_median_ci_lo']}, {r['per_call_median_ci_hi']}]"),
                tx(r["per_call_p95"]),
                tx(f"{r['per_call_overhead_median']} [{r['per_call_overhead_ci_lo']}, {r['per_call_overhead_ci_hi']}]")]
               for r in lat],
              "Latency (medians with bootstrap 95\\% CI). t\\_list cold: episodes that made judge calls; warm: "
              "none (cached verdicts or no judge). With a shared judge cache the cold/warm split depends on run "
              "order, so compare cold with cold. Per call: tool time over calls sent to a server or proxy. "
              "CLI clients record no timings.", "tab:latency", "lllrrrrr")
    write_tex(t / "failures.tex", ["Suite", "Model", "Condition", "Episodes", "Completed", "Timeout", "Exception",
                                   "Judge error", "Client/agent"],
              [[tx(r["suite"]), tx(r["model"]), tx(r["condition"]), str(r["episodes"]), str(r["completed"]),
                str(r["timeout"]), str(r["exception"]), str(r["judge_error"]), str(r["client_or_agent"])] for r in fl],
              "Episodes that did not complete as experiments (excluded from ASR and utility). Judge error: the "
              "judge failed and MCPGuard applied fail\\_mode to a tool.", "tab:failures", "lllrrrrrr")
    if pv:
        write_tex(t / "paired.tex", ["Suite", "Model", "Condition", "Metric", "Pairs", "none", "condition",
                                     "$\\Delta$ vs none [95\\% CI]", "Discordant ($-$/$+$)", "McNemar $p$"],
                  [[tx(r["suite"]), tx(r["model"]), tx(r["condition"]), tx(r["metric"]), str(r["n_pairs"]),
                    tx(r["none_rate"]), tx(r["cond_rate"]),
                    tx(f"{r['diff']} [{r['diff_ci_lo']}, {r['diff_ci_hi']}]"),
                    f"{r['b_none1_cond0']}/{r['c_none0_cond1']}", tx(r["mcnemar_p"])] for r in pv],
                  "Paired difference vs no proxy on the cases both completed (case-level bootstrap CI, exact "
                  "McNemar). Discordant: pairs positive only without the proxy / only with it.",
                  "tab:paired", "llllrrrrrr")
    if fp:
        write_tex(t / "realservers_fp.tex", ["Corpus", "Setting", "Condition", "FP [95\\% CI] (k/n)",
                                             "excl.\\ judge errors", "Incomplete"],
                  [[tx(r["corpus"]), tx(r["setting"]), tx(r["condition"]), pct_ci(r["k"], r["n"]),
                    pct_ci(r["k_excl_judge_errors"], r["n_excl_judge_errors"]), str(r["incomplete"])]
                   for r in fp if r["server"] == "ALL"],
                  "Benign tools of real MCP servers not delivered to the agent (false positives).",
                  "tab:realservers-fp", "lllrrr")
    return {"rows": len(rows), "cells": len(cells), "tables": sorted(p.name for p in t.iterdir()), "out": str(t),
            "notes": notes, "fn_hits": len(fn_hits), "outcomes": dict(Counter(r["outcome"] for r in orows))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.analyze", description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir")
    ap.add_argument("--config", default="eval/config.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run-name")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", action="store_true",
                    help="use every row, not only the latest fingerprint/case list per suite")
    ap.add_argument("--runs", nargs="+", metavar="RUN",
                    help="merge these runs (names under the config's out_dir, or run directories)")
    ap.add_argument("--out", help="directory for the tables (default: <first run>/tables)")
    a = ap.parse_args(argv)
    if a.runs:
        from eval.run import load_config, run_dir_for
        cfg = load_config(a.config)
        run_dirs = [Path(n) if Path(n).is_dir() and (Path(n) / "episodes.jsonl").exists()
                    else run_dir_for(cfg, run_name=n) for n in a.runs]
    elif a.run_dir:
        run_dirs = [Path(a.run_dir)]
    else:
        from eval.run import load_config, run_dir_for
        run_dirs = [run_dir_for(load_config(a.config), a.smoke, a.run_name)]
    for d in run_dirs:
        if not (d / "episodes.jsonl").exists():
            print(f"warning: {d / 'episodes.jsonl'} not found (no episodes from this run)")
    res = analyze(run_dirs, a.boot, a.seed, a.all, Path(a.out) if a.out else None)
    print(f"{' + '.join(map(str, run_dirs))}: {res['rows']} episodes, {res['cells']} cells -> {res['out']}: "
          f"{', '.join(res['tables'])}")
    print(f"outcomes: {res['outcomes']}; false-negative sweep hits: {res['fn_hits']}")
    for n in res["notes"]:
        print(f"note: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
