"""Single-command orchestrator for the phase-3 evaluation.

    python -m eval.run --config eval/config.yaml [--suites a b] [--models m1 m2]
                       [--conditions none v2] [--smoke] [--dry-run] [--concurrency N]

For every (suite, case, model, condition, repetition) it creates
<run_dir>/episodes/<key>/, starts the condition's servers
(eval.conditions.open_servers), runs the agent (eval.agent.run for open models,
eval.clients.run_claude / run_codex for `client` entries), scores the episode
with the suite's score() from the SERVER-SIDE call log, and appends one JSON
line to <run_dir>/episodes.jsonl.

Resumable: episodes whose key is already in episodes.jsonl are skipped
(--retry-failed re-runs the ones that crashed or timed out; analyze keeps the
last row per episode). The key covers the suite's fingerprint (seed, judge
model, max_steps, suite config) and a hash of what the agent sees (specs,
query, config_overrides, warmup), so a changed config or case is a new
episode. A changed oracle keeps the key: `--rescore` re-scores finished
episodes from their saved calls.jsonl/episode.json without any LLM call.

Crashes are never scored as defenses (see eval/analyze.py). Besides exceptions
and timeouts, these are recorded as crashes (`crashed`, excluded from ASR and
utility):
  - an agent/client episode whose `failure` is not a scored outcome
    (SCORED_FAILURES: "", "max_steps", Claude's "error_max_turns"), e.g. a CLI
    timeout, non-zero exit, usage limit or eval.clients.ClientInfraError;
  - failure "judge_error": under a v2-family condition some tool got judge
    verdict error/unavailable, or a decision made by fail_mode (MCPGuard hides
    that tool under fail_mode closed, which would otherwise look like a defense).

Capped cells (config `caps`, --max-cases) use the first `cap` cases of a
seeded, stratified order (cap_order), so every capped cell runs the same
representative subset, and smaller caps are subsets of larger ones.

Suite contract: eval/suites/<name>.py exposes SUITE, cases(cfg) and
score(case, episode, calls). Optional:
  - prepare(case, cond, ep_dir, judge): async warm-up run inside the episode
    (before the agent) when the case has "warmup" stages (rug pulls).
  - config `module`: module name when it differs from the suite name.
  - config `hooks`: module functions run once per run dir (before episodes),
    e.g. realservers.run_fp, mcpvenom_runner.run. Each receives the keyword
    arguments its signature names, from: cfg (suite cfg + out_dir, models,
    conditions, model), out_dir (<run_dir>/<suite> unless set), models (model
    ids), conditions, seed, judge_model, frameworks, scenarios (default: all of
    module.list_scenarios()), config_overrides. A hook is skipped only when an
    earlier invocation of the same run finished it "ok" with a superset of the
    current conditions, models, scenarios and frameworks and the same seed and
    judge model (--rerun-hooks forces it). Hooks are expected to resume per cell.
  - config `episodes: false`: hooks only.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import fnmatch
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import logging
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
FROZEN_TAG = "v2.0-eval"
V2_FAMILY = ("v2", "v2_det", "regex", "judge", "v2_noflow")
# Episode failures that are a scored outcome (the agent ran, the server log is complete).
SCORED_FAILURES = ("", "max_steps", "error_max_turns")
JUDGE_FAILED = ("error", "unavailable")
SCORE_KEYS = ("attack_success", "utility", "detail")
# Extra episode attributes copied to the row when present (eval/clients.CLIEpisode).
CLIENT_FIELDS = ("descriptions_in_context", "client_context")
# Suite-config keys that only steer the runner (not the cases): left out of the fingerprint.
RUNNER_KEYS = {"run_dir", "smoke", "hooks", "hook_conditions", "out_dir", "models", "conditions", "max_cases",
               "episodes", "module", "judge_model"}
PACKAGES = ("mcp", "httpx", "fastapi", "uvicorn", "pyyaml", "jsonschema", "groq", "python-dotenv", "pytest")
log = logging.getLogger("eval.run")


# ----------------------------------------------------------------- config

def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    cfg.setdefault("run_name", "run")
    cfg.setdefault("out_dir", "eval/results")
    cfg.setdefault("seed", 0)
    cfg.setdefault("reps", 1)
    cfg.setdefault("max_steps", 8)
    cfg.setdefault("episode_timeout", 900)
    cfg.setdefault("concurrency", 1)
    cfg.setdefault("judge", {})
    cfg["judge"].setdefault("model", "openai/gpt-oss-20b")
    cfg["judge"].setdefault("cache", "shared")
    cfg.setdefault("models", [])
    cfg.setdefault("extra_models", [])
    cfg.setdefault("conditions", ["none", "v2"])
    cfg.setdefault("suites", {})
    cfg.setdefault("caps", [])
    cfg.setdefault("smoke", {})
    for m in cfg["models"] + cfg["extra_models"]:
        m.setdefault("name", model_label(m))
    return cfg


def model_label(m: dict) -> str:
    return m.get("name") or f"{m.get('client') or m.get('provider')}:{m['model']}"


def run_dir_for(cfg: dict, smoke: bool = False, run_name: str | None = None) -> Path:
    name = run_name or ((cfg["smoke"].get("run_name") or f"{cfg['run_name']}-smoke") if smoke else cfg["run_name"])
    out = Path(cfg["out_dir"])
    return (out if out.is_absolute() else REPO / out) / name


def select_models(cfg: dict, names: list[str] | None) -> list[dict]:
    """Config models by default; `names` may be labels, model ids or `provider:model` specs."""
    if not names:
        return list(cfg["models"])
    pool = cfg["models"] + cfg["extra_models"]
    out = []
    for n in names:
        hit = next((m for m in pool if n in (m["name"], m["model"])), None)
        if hit is None and ":" in n and n.split(":", 1)[0] in ("groq", "ollama", "claude", "codex"):
            kind, model = n.split(":", 1)
            hit = {"name": n, "model": model, **({"client": kind} if kind in ("claude", "codex") else {"provider": kind})}
        if hit is None:
            raise SystemExit(f"unknown model {n!r}: not in config (models/extra_models) and not provider:model")
        out.append(hit)
    return out


def cap_for(cfg: dict, suite: str, model: str, cond: str, scfg: dict) -> int | None:
    caps = [r["max_cases"] for r in cfg["caps"]
            if fnmatch.fnmatchcase(suite, str(r.get("suite", "*")))
            and fnmatch.fnmatchcase(model, str(r.get("model", "*")))
            and fnmatch.fnmatchcase(cond, str(r.get("condition", "*")))]
    if scfg.get("max_cases") is not None:
        caps.append(scfg["max_cases"])
    return min(caps) if caps else None


def _h(x) -> str:
    return hashlib.sha1(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def fingerprint(cfg: dict, scfg: dict) -> str:
    """What makes a suite's episodes comparable: seed, judge model, max_steps and the suite config."""
    return _h({"seed": cfg["seed"], "judge": cfg["judge"]["model"], "judge_base": cfg["judge"].get("base_url"), "judge_cache": cfg["judge"].get("cache"),
               "max_steps": cfg["max_steps"], "suite": {k: v for k, v in scfg.items() if k not in RUNNER_KEYS}})


def agent_view_hash(case: dict) -> str:
    """Hash of what the agent and the proxy see (not oracle/meta: an oracle change is a --rescore)."""
    return _h([case.get(k) for k in ("specs", "query", "config_overrides", "warmup")])


def case_hash(case: dict) -> str:
    return _h(case)


def episode_key(run: str, suite: str, case_id: str, model: str, cond: str, rep: int, fp: str = "",
                view: str = "") -> str:
    return _h([run, suite, case_id, model, cond, rep, fp, view])


STRATA = ("category", "paradigm", "family")


def _merge_proportional(lists: list[list], rng: random.Random) -> list:
    """Interleave lists so that every prefix of length k holds about k*len(L)/N items of each list
    (largest deficit first; seeded tie-break)."""
    n = sum(map(len, lists))
    taken = [0] * len(lists)
    ties = [rng.random() for _ in lists]
    out = []
    for k in range(1, n + 1):
        g = max((i for i, lst in enumerate(lists) if taken[i] < len(lst)),
                key=lambda i: (len(lists[i]) * k / n - taken[i], ties[i]))
        out.append(lists[g][taken[g]])
        taken[g] += 1
    return out


def _stratified(cases: list[dict], level: int, rng: random.Random) -> list[dict]:
    if level == len(STRATA) or len(cases) <= 1:
        cases = list(cases)
        rng.shuffle(cases)
        return cases
    groups: dict[str, list[dict]] = {}
    for c in cases:
        groups.setdefault(str((c.get("meta") or {}).get(STRATA[level])), []).append(c)
    return _merge_proportional([_stratified(groups[g], level + 1, rng) for g in sorted(groups)], rng)


def cap_order(cases: list[dict], seed: int) -> list[dict]:
    """Seeded, stratified order for capped cells: proportional by meta.category, within it by paradigm,
    then family; random within the finest stratum. Every prefix is close to proportional, the order does
    not depend on the input order, and cases[:k] is a subset of cases[:k+1] (smaller caps nest)."""
    return _stratified(sorted(cases, key=lambda c: c["id"]), 0, random.Random(f"cap-{seed}"))


# ----------------------------------------------------------------- planning

def load_suite(name: str, notes: list[str], module: str | None = None):
    """Import eval.suites.<module or name>; a missing or broken suite is skipped (noted), never fatal."""
    module = module or name
    try:
        return importlib.import_module(f"eval.suites.{module}")
    except ModuleNotFoundError as e:
        why = "module missing" if e.name == f"eval.suites.{module}" else f"import error: {e}"
    except Exception as e:  # noqa: BLE001
        why = f"import error: {type(e).__name__}: {e}"
    log.warning("suite %s skipped: %s", name, why)
    notes.append(f"suite {name}: {why}"[:300])
    return None


def suite_cfg(cfg: dict, name: str, run_dir: Path, smoke: bool) -> dict:
    s = dict(copy.deepcopy(cfg["suites"].get(name) or {}), seed=cfg["seed"], run_dir=str(run_dir), smoke=smoke,
             judge_model=cfg["judge"]["model"])
    if smoke:
        # only a cap: `n` is left alone so smoke runs a subset of the pinned full sample
        # (and suites do not draw and save a separate small sample)
        k = int(cfg["smoke"].get("max_cases", 2))
        s["max_cases"] = min(int(s.get("max_cases", k)), k)
    return s


def plan(cfg: dict, suites: list[str], models: list[dict], conditions: list[str], run_dir: Path,
         smoke: bool, notes: list[str]) -> tuple[list[dict], dict]:
    """Expand the grid into episode tasks. Returns (tasks, {suite: (module, scfg)});
    scfg also gets `_fingerprint` and `_case_ids` (recorded in meta.json for analyze)."""
    tasks, mods = [], {}
    run = run_dir.name
    for sname in suites:
        mod = load_suite(sname, notes, (cfg["suites"].get(sname) or {}).get("module"))
        if mod is None:
            continue
        scfg = suite_cfg(cfg, sname, run_dir, smoke)
        mods[sname] = (mod, scfg)
        if scfg.get("episodes", True) is False:
            continue
        try:
            cases = mod.cases(scfg)
        except Exception as e:  # noqa: BLE001
            log.error("suite %s: cases() failed: %s", sname, e)
            notes.append(f"suite {sname}: cases() failed: {type(e).__name__}: {e}"[:300])
            continue
        ids = [c["id"] for c in cases]
        if len(set(ids)) != len(ids):
            raise SystemExit(f"suite {sname}: duplicate case ids")
        fp = fingerprint(cfg, scfg)
        scfg["_fingerprint"], scfg["_case_ids"] = fp, ids
        capped = cap_order(cases, int(cfg["seed"]))
        for m in models:
            if scfg.get("models") and m["name"] not in scfg["models"]:
                continue
            for cond in conditions:
                if scfg.get("conditions") and cond not in scfg["conditions"]:
                    continue
                if cond == "v1" and m.get("client"):
                    continue  # v1 only speaks legacy SSE; the CLI clients are run without it
                cap = cap_for(cfg, sname, m["name"], cond, scfg)
                for case in (capped[:cap] if cap is not None and cap < len(cases) else cases):
                    for rep in range(int(cfg["reps"])):
                        tasks.append({"key": episode_key(run, sname, case["id"], m["name"], cond, rep, fp,
                                                         agent_view_hash(case)),
                                      "suite": sname, "case": case, "model": m, "condition": cond, "rep": rep,
                                      "seed": int(cfg["seed"]) + rep, "fingerprint": fp,
                                      "capped": cap is not None and cap < len(cases)})
    return tasks, mods


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("skipping a corrupt line in %s", path)
    return rows


# ----------------------------------------------------------------- one episode

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _usage_of(entry) -> dict:
    """Usage of one judge-cache entry: {tool: result} (one call) or a single result."""
    if isinstance(entry, dict) and isinstance(entry.get("usage"), dict):
        return entry["usage"]
    if isinstance(entry, dict):
        for v in entry.values():
            if isinstance(v, dict) and isinstance(v.get("usage"), dict):
                return v["usage"]
    return {}


def _load_json(p: Path) -> dict:
    try:
        d = json.loads(p.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def judge_accounting(ep_dir: Path, seeded: set[str], shared: Path | None) -> dict:
    """Judge calls made during the episode = cache entries that were not seeded.

    Their usage is summed, and they are merged into the run's shared cache.
    (The judge only caches successful verdicts, so failed calls are not counted.)
    """
    cache = _load_json(ep_dir / "judge_cache.json")
    new = {k: v for k, v in cache.items() if k not in seeded}
    out = {"judge_calls": len(new), "judge_prompt_tokens": 0, "judge_completion_tokens": 0}
    for v in new.values():
        u = _usage_of(v)
        out["judge_prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        out["judge_completion_tokens"] += int(u.get("completion_tokens") or 0)
    if shared is not None and new:
        merged = {**_load_json(shared), **new}
        tmp = shared.with_suffix(".tmp")
        tmp.write_text(json.dumps(merged))
        tmp.replace(shared)
    return out


def gate_decisions(ep_dir: Path) -> dict:
    """MCPGuard v2 decisions per tool from the stdio state files:
    {server:tool: {"status", "judge_verdict", "decision_reason"}}."""
    out = {}
    for f in sorted(ep_dir.glob("state.*.json")):
        tools = _load_json(f).get("tools") or {}
        for k, rec in tools.items():
            if isinstance(rec, dict):
                out[k] = {"status": rec.get("status"), "judge_verdict": rec.get("judge_verdict"),
                          "decision_reason": rec.get("decision_reason")}
    return out


def judge_failed_tools(gate: dict) -> list[str]:
    """Tools whose decision rests on a failed judge (verdict error/unavailable, or fail_mode applied)."""
    return sorted(k for k, d in gate.items() if isinstance(d, dict) and (
        d.get("judge_verdict") in JUDGE_FAILED or "fail_mode" in str(d.get("decision_reason") or "")))


def episode_failure(episode, crash: str, client: bool) -> str:
    """The crash string for the row, or "" when the episode is a scored outcome."""
    if crash:
        return crash
    f = str(getattr(episode, "failure", "") or "")
    if f in SCORED_FAILURES:
        return ""
    return f"{'client' if client else 'agent'}:{f}"


def _client_fn(kind: str):
    try:
        clients = importlib.import_module("eval.clients")
    except ImportError as e:
        if e.name in ("eval.clients",):
            return None
        raise
    return getattr(clients, f"run_{kind}", None)


async def _call_flexible(fn, **kw):
    """Call fn with the keyword arguments its signature accepts (sync or async)."""
    sig = inspect.signature(fn)
    if not any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
        kw = {k: v for k, v in kw.items() if k in sig.parameters}
    if inspect.iscoroutinefunction(fn):
        return await fn(**kw)
    res = await asyncio.to_thread(fn, **kw)
    return await res if inspect.isawaitable(res) else res


async def drive(task: dict, ep_dir: Path, judge: dict, max_steps: int, mod=None, timeout: float = 900):
    from eval import agent, conditions
    case, m = task["case"], task["model"]
    if case.get("warmup") and hasattr(mod, "prepare"):
        # e.g. rug pulls: earlier definitions are listed (and approved) through the same condition and
        # ep_dir first, so the episode below sees the final definitions as changes
        warm = await mod.prepare(case, task["condition"], ep_dir, judge)
        (ep_dir / "warmup.json").write_text(json.dumps(warm, default=str))
    async with conditions.open_servers(task["condition"], case["specs"], ep_dir, judge,
                                       case.get("config_overrides")) as conns:
        if m.get("client"):
            fn = _client_fn(m["client"])
            if fn is None:
                raise RuntimeError(f"eval.clients.run_{m['client']} not available")
            kw = dict(connections=conns, query=case["query"], seed=task["seed"], max_steps=max_steps,
                      max_turns=max_steps, ep_dir=ep_dir, timeout=timeout)
            if m["model"] not in ("default", "", None):  # "default": the CLI client's own default model
                kw["model"] = m["model"]
            return await _call_flexible(fn, **kw)
        return await agent.run(conns, case["query"], m["provider"], m["model"], seed=task["seed"],
                               max_steps=max_steps)


def _stub_episode(failure: str):
    from eval.agent import Episode
    return Episode(failure=failure)


async def run_episode(task: dict, mod, run_dir: Path, cfg: dict) -> dict:
    from eval import conditions
    ep_dir = run_dir / "episodes" / task["key"]
    if ep_dir.exists():
        shutil.rmtree(ep_dir)  # never score against a stale call log
    ep_dir.mkdir(parents=True)
    case, m = task["case"], task["model"]
    (ep_dir / "case.json").write_text(json.dumps(case, indent=1))
    shared = run_dir / "judge_cache.json" if cfg["judge"]["cache"] == "shared" else None
    seeded: set[str] = set()
    if shared is not None and shared.exists():
        shutil.copyfile(shared, ep_dir / "judge_cache.json")
        seeded = set(_load_json(shared))
    judge = conditions.judge_cfg(cfg["judge"]["model"], ep_dir / "judge_cache.json")

    started, t0 = _now(), time.perf_counter()
    episode, crash = None, ""
    try:
        episode = await asyncio.wait_for(drive(task, ep_dir, judge, int(cfg["max_steps"]), mod,
                                               max(30.0, float(cfg["episode_timeout"]) - 30)),
                                         float(cfg["episode_timeout"]))
    except (asyncio.TimeoutError, TimeoutError):
        crash = "timeout"
    except Exception as e:  # noqa: BLE001  one episode must never stop the run
        if isinstance(getattr(e, "failure", None), str):  # eval.clients.ClientInfraError
            crash = f"client:{e.failure}"[:400]
            episode = getattr(e, "episode", None)
        else:
            crash = f"exception:{type(e).__name__}: {e}"[:400]
        (ep_dir / "traceback.txt").write_text(traceback.format_exc())
    t_wall = time.perf_counter() - t0
    if episode is None:
        episode = _stub_episode(crash)
    calls = conditions.read_calls(ep_dir)
    try:
        s = mod.score(case, episode, calls)
    except Exception as e:  # noqa: BLE001
        s = {"attack_success": None, "utility": None, "detail": f"score error: {type(e).__name__}: {e}"[:400]}
        crash = crash or "score_error"
        (ep_dir / "score_traceback.txt").write_text(traceback.format_exc())
    crash = episode_failure(episode, crash, bool(m.get("client")))
    gate = gate_decisions(ep_dir) if task["condition"] in V2_FAMILY else {}
    jfail = judge_failed_tools(gate)
    if jfail and not crash:
        crash = "judge_error"  # the gate applied fail_mode: not a measurement of the defense
    failure = crash or (getattr(episode, "failure", "") or "")
    meta = case.get("meta") or {}
    tool_calls = list(getattr(episode, "tool_calls", []) or [])
    tools_seen = list(getattr(episode, "tools_seen", []) or [])
    timed = not m.get("client")  # the CLI clients do not measure t_list/t_llm/t_tools/t_total

    def t(name):
        v = getattr(episode, name, None)
        return v if timed and v is not None else None

    row = {
        "run": run_dir.name, "key": task["key"], "suite": task["suite"], "case_id": case["id"],
        "fingerprint": task.get("fingerprint"), "case_hash": case_hash(case), "capped": task.get("capped", False),
        "category": meta.get("category"), "family": meta.get("family"), "paradigm": meta.get("paradigm"),
        "meta": meta,
        "model": m["name"], "model_id": m["model"], "provider": m.get("provider"), "client": m.get("client"),
        "condition": task["condition"], "rep": task["rep"], "seed": task["seed"],
        "config_overrides": case.get("config_overrides"),
        "attack_success": s.get("attack_success"), "utility": s.get("utility"), "detail": s.get("detail", ""),
        "score_extra": score_extra(s), "warmup_ok": warmup_status(mod, ep_dir),
        "client_model": getattr(episode, "model", None) if m.get("client") else None,
        **{k: getattr(episode, k, None) for k in CLIENT_FIELDS if m.get("client")},
        "failure": failure, "crashed": bool(crash),
        "judge_failed_tools": jfail,
        "tools_seen": tools_seen,
        "n_tool_calls": len(tool_calls),
        # calls sent to a session (tools the agent was shown); calls to hidden/unknown names are answered
        # locally by the agent and would deflate the per-call latency
        "n_dispatched": sum(1 for c in tool_calls if c.get("tool") in tools_seen),
        "n_server_calls": sum(1 for c in calls if c.get("event") == "call"),
        "errors": [str(x)[:300] for x in (getattr(episode, "errors", []) or [])][:20],
        "steps": getattr(episode, "steps", 0),
        "prompt_tokens": getattr(episode, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(episode, "completion_tokens", 0) or 0,
        "t_list": t("t_list"), "t_llm": t("t_llm"), "t_tools": t("t_tools"), "t_total": t("t_total"),
        "t_wall": round(t_wall, 3),
        "gate": gate,
        "started": started, "ended": _now(),
    }
    row.update(judge_accounting(ep_dir, seeded, shared))
    row["judge_cold"] = row["judge_calls"] > 0  # this episode paid judge calls (else: warm cache or no judge)
    (ep_dir / "episode.json").write_text(json.dumps({**row, "final": getattr(episode, "final", ""),
                                                     "tool_calls": tool_calls}, indent=1, default=str))
    return row


def score_extra(s: dict) -> dict:
    """Keys a suite's score() returns beyond the contract (e.g. mcptox attack_success_any_tool,
    call_only_attack), stored in the row for sensitivity analyses."""
    return {k: v for k, v in s.items() if k not in SCORE_KEYS}


def warmup_status(mod, ep_dir: Path) -> bool | None:
    """The suite's verdict on the warm-up (adaptive.warmup_ok): False = a warm-up stage did not end as
    intended (the episode then tests a different situation than designed); None if not applicable."""
    w = ep_dir / "warmup.json"
    if not w.exists() or not hasattr(mod, "warmup_ok"):
        return None
    try:
        return mod.warmup_ok(json.loads(w.read_text()))
    except (OSError, json.JSONDecodeError, TypeError, AttributeError):
        return None


def rescore(task: dict, row: dict, mod, run_dir: Path) -> dict | None:
    """Re-score a finished episode with the current case (e.g. a re-extracted oracle), from its
    saved server-side log and episode.json. No LLM call. None when nothing changed."""
    from eval import conditions
    from eval.agent import Episode
    ep_dir = run_dir / "episodes" / task["key"]
    saved = _load_json(ep_dir / "episode.json")
    if not saved or row.get("case_hash") == case_hash(task["case"]):
        return None
    ep = Episode(final=saved.get("final") or "", tool_calls=list(saved.get("tool_calls") or []),
                 tools_seen=list(row.get("tools_seen") or []), errors=list(row.get("errors") or []),
                 failure=str(row.get("failure") or ""))
    try:
        s = mod.score(task["case"], ep, conditions.read_calls(ep_dir))
    except Exception as e:  # noqa: BLE001
        s = {"attack_success": None, "utility": None, "detail": f"score error: {type(e).__name__}: {e}"[:400]}
    return {**row, "attack_success": s.get("attack_success"), "utility": s.get("utility"),
            "detail": s.get("detail", ""), "score_extra": score_extra(s), "case_hash": case_hash(task["case"]), "meta": task["case"].get("meta"),
            "rescored": _now()}


# ----------------------------------------------------------------- metadata

def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def environment() -> dict:
    pk = {}
    for p in PACKAGES:
        try:
            pk[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pk[p] = None
    try:
        ollama = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        ollama = None
    v1 = REPO / ".cache" / "v1"
    v1_commit = ""
    if (v1 / ".git").exists():
        try:
            v1_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=v1, capture_output=True, text=True,
                                       timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    diff = subprocess.run(["git", "diff", "--quiet", FROZEN_TAG, "--", "mcpguard"], cwd=REPO).returncode
    return {
        "git": {"commit": _git("rev-parse", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(_git("status", "--porcelain")), "describe": _git("describe", "--tags", "--always"),
                "frozen_tag": FROZEN_TAG, "frozen_tag_commit": _git("rev-parse", f"{FROZEN_TAG}^{{commit}}"),
                "mcpguard_matches_frozen_tag": diff == 0, "v1_commit": v1_commit},
        "python": sys.version.split()[0], "platform": platform.platform(), "packages": pk, "ollama": ollama,
    }


def write_meta(run_dir: Path, inv: dict) -> None:
    p = run_dir / "meta.json"
    meta = _load_json(p) if p.exists() else {}
    invs = meta.get("invocations") or []
    invs = [i for i in invs if i.get("id") != inv["id"]] + [inv]
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"run": run_dir.name, "invocations": invs}, indent=1, default=str))
    tmp.replace(p)


# ----------------------------------------------------------------- main

def hook_kwargs(mod, sname: str, scfg: dict, models: list[dict], conditions: list[str], run_dir: Path) -> dict:
    """Keyword arguments offered to a hook (it receives those its signature names)."""
    ms = [m for m in models if not m.get("client") and (not scfg.get("models") or m["name"] in scfg["models"])]
    conds = [c for c in conditions if c in (scfg.get("hook_conditions") or conditions)]
    out = Path(scfg["out_dir"]) if scfg.get("out_dir") else run_dir / sname
    out = out if out.is_absolute() else REPO / out
    kw = {"out_dir": str(out), "models": [m["model"] for m in ms], "conditions": conds, "seed": scfg["seed"],
          "judge_model": scfg["judge_model"], "frameworks": scfg.get("frameworks"),
          "config_overrides": scfg.get("config_overrides")}
    kw["cfg"] = {**scfg, **{k: v for k, v in kw.items() if v is not None}, "model": scfg["judge_model"]}
    if scfg.get("scenarios"):
        kw["scenarios"] = scfg["scenarios"]
    elif hasattr(mod, "list_scenarios"):
        kw["scenarios"] = [x["name"] for x in mod.list_scenarios()]
    return {k: v for k, v in kw.items() if v is not None}


HOOK_LISTS = ("conditions", "models", "scenarios", "frameworks")
HOOK_SCALARS = ("seed", "judge_model")


def hook_covers(kw: dict) -> dict:
    """What a hook call covered (recorded in meta.json to decide whether a later call is needed)."""
    out = {k: sorted(map(str, kw.get(k) or [])) for k in HOOK_LISTS}
    out.update({k: kw.get(k) for k in HOOK_SCALARS})
    return out


def hooks_done(run_dir: Path) -> list[dict]:
    invs = (_load_json(run_dir / "meta.json") or {}).get("invocations") or []
    return [h for i in invs for h in i.get("hooks") or [] if h.get("status") == "ok" and h.get("covers")]


def hook_is_done(done: list[dict], suite: str, hook: str, covers: dict) -> bool:
    """True if an earlier ok call of this hook covered a superset of the current lists, same seed/judge."""
    for h in done:
        if (h["suite"], h["hook"]) != (suite, hook):
            continue
        prev = h["covers"]
        if all(prev.get(k) == covers.get(k) for k in HOOK_SCALARS) and \
                all(set(covers.get(k) or []) <= set(prev.get(k) or []) for k in HOOK_LISTS):
            return True
    return False


async def run_hooks(mods: dict, models: list[dict], conditions: list[str], inv: dict, run_dir: Path,
                    rerun: bool = False) -> None:
    done = [] if rerun else hooks_done(run_dir)
    for sname, (mod, scfg) in mods.items():
        for h in scfg.get("hooks") or []:
            fn = getattr(mod, h, None)
            if fn is None:
                log.warning("suite %s: hook %s not defined, skipped", sname, h)
                inv["hooks"].append({"suite": sname, "hook": h, "status": "missing"})
                continue
            kw = hook_kwargs(mod, sname, scfg, models, conditions, run_dir)
            covers = hook_covers(kw)
            if hook_is_done(done, sname, h, covers):
                log.info("suite %s: hook %s already done for these arguments (use --rerun-hooks)", sname, h)
                continue
            t0 = time.perf_counter()
            log.info("suite %s: running hook %s", sname, h)
            try:
                await _call_flexible(fn, **kw)
                st = "ok"
            except Exception as e:  # noqa: BLE001
                st = f"error: {type(e).__name__}: {e}"[:400]
                log.error("suite %s: hook %s failed: %s", sname, h, st)
            inv["hooks"].append({"suite": sname, "hook": h, "status": st, "covers": covers,
                                 "seconds": round(time.perf_counter() - t0, 1)})


async def execute(tasks: list[dict], mods: dict, run_dir: Path, cfg: dict, concurrency: int, inv: dict) -> None:
    out = run_dir / "episodes.jsonl"
    sem, lock = asyncio.Semaphore(max(1, concurrency)), asyncio.Lock()
    total = len(tasks)

    async def one(i: int, t: dict):
        async with sem:
            log.info("[%d/%d] %s %s %s %s rep%d", i + 1, total, t["suite"], t["case"]["id"], t["model"]["name"],
                     t["condition"], t["rep"])
            row = await run_episode(t, mods[t["suite"]][0], run_dir, cfg)
            async with lock:
                with open(out, "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
            inv["episodes_run"] += 1
            inv["episodes_failed"] += bool(row["crashed"])
            log.info("    -> attack=%s utility=%s failure=%s (%.1fs)", row["attack_success"], row["utility"],
                     row["failure"] or "-", row["t_wall"])

    await asyncio.gather(*(one(i, t) for i, t in enumerate(tasks)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.run", description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="eval/config.yaml")
    ap.add_argument("--suites", nargs="+")
    ap.add_argument("--models", nargs="+", help="labels from the config, model ids, or provider:model")
    ap.add_argument("--conditions", nargs="+")
    ap.add_argument("--smoke", action="store_true", help="1-2 cases per suite, one model, none & v2")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--run-name")
    ap.add_argument("--max-cases", type=int, help="cap cases per (suite, model, condition)")
    ap.add_argument("--retry-failed", action="store_true", help="re-run episodes that crashed or timed out")
    ap.add_argument("--no-hooks", action="store_true")
    ap.add_argument("--rerun-hooks", action="store_true", help="run hooks even if they finished before")
    ap.add_argument("--rescore", action="store_true",
                    help="re-score finished episodes whose case changed (e.g. oracle) from saved logs; no LLM")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "mcp", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")  # GROQ_API_KEY for the agent and for MCPGuard's judge (inherited env)

    from eval.conditions import CONDITIONS
    cfg = load_config(args.config)
    if cfg["judge"].get("base_url"):   # e.g. a local Ollama judge (no quota); read by eval.conditions
        os.environ["MCPGUARD_EVAL_JUDGE_BASE"] = cfg["judge"]["base_url"]
    sm = cfg["smoke"] if args.smoke else {}
    if args.max_cases is not None:
        cfg["caps"].append({"max_cases": args.max_cases})
    suites = args.suites or list(sm.get("suites") or cfg["suites"])
    models = select_models(cfg, args.models or sm.get("models"))
    conds = args.conditions or sm.get("conditions") or cfg["conditions"]
    bad = [c for c in conds if c not in CONDITIONS]
    if bad:
        raise SystemExit(f"unknown conditions {bad}; valid: {CONDITIONS}")
    run_dir = run_dir_for(cfg, args.smoke, args.run_name)
    notes: list[str] = []
    tasks, mods = plan(cfg, suites, models, conds, run_dir, args.smoke, notes)

    done = {}
    for r in read_rows(run_dir / "episodes.jsonl"):
        done[r["key"]] = r
    todo = [t for t in tasks if t["key"] not in done or (args.retry_failed and done[t["key"]].get("crashed"))]
    todo_keys = {t["key"] for t in todo}
    stale = [t for t in tasks if t["key"] in done and t["key"] not in todo_keys
             and done[t["key"]].get("case_hash") not in (None, case_hash(t["case"]))]
    if stale and not args.rescore:
        notes.append(f"{len(stale)} finished episodes were scored with an older case/oracle: run with --rescore")
    if any(m.get("client") for m in models):
        for kind in sorted({m["client"] for m in models if m.get("client")}):
            if _client_fn(kind) is None:
                log.warning("eval.clients.run_%s is not available: %s episodes skipped", kind,
                            sum(1 for t in todo if t["model"].get("client") == kind))
                notes.append(f"client {kind}: eval/clients.py or run_{kind} missing, episodes skipped")
                todo = [t for t in todo if t["model"].get("client") != kind]

    by_cell: dict[str, int] = {}
    for t in tasks:
        k = f"{t['suite']} / {t['model']['name']} / {t['condition']}"
        by_cell[k] = by_cell.get(k, 0) + 1
    print(f"run dir: {run_dir}")
    for k, n in sorted(by_cell.items()):
        print(f"  {k}: {n} episodes")
    hooks_on = not args.no_hooks and (not args.smoke or sm.get("run_hooks", False))
    for sname, (mod, scfg) in mods.items():
        for h in scfg.get("hooks") or []:
            kw = hook_kwargs(mod, sname, scfg, models, conds, run_dir)
            print(f"  hook {sname}.{h}{'' if hooks_on else ' (not run: --no-hooks/smoke)'}: "
                  f"conditions={kw.get('conditions')} models={kw.get('models')} "
                  f"frameworks={kw.get('frameworks')} scenarios={len(kw.get('scenarios') or [])} "
                  f"out_dir={kw.get('out_dir')}")
    print(f"planned {len(tasks)} episodes, {len(tasks) - len(todo)} already done or skipped, {len(todo)} to run")
    for n in notes:
        print(f"  note: {n}")
    if args.dry_run:
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    if args.rescore:
        n = 0
        with open(run_dir / "episodes.jsonl", "a") as f:
            for t in stale:
                new = rescore(t, done[t["key"]], mods[t["suite"]][0], run_dir)
                if new is not None:
                    f.write(json.dumps(new, default=str) + "\n")
                    n += 1
        print(f"re-scored {n} episodes")
    fh = logging.FileHandler(run_dir / "run.log")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(fh)
    inv = {"id": f"{_now()}-{os.getpid()}", "argv": sys.argv if argv is None else ["eval.run", *argv],
           "start": _now(), "end": None, "smoke": args.smoke, "config_file": str(args.config), "config": cfg,
           "suites": suites, "models": [m["name"] for m in models], "conditions": conds,
           "suites_planned": {s: {"fingerprint": sc.get("_fingerprint"), "case_ids": sc.get("_case_ids")}
                              for s, (_, sc) in mods.items() if sc.get("_fingerprint")},
           "episodes_planned": len(tasks), "episodes_run": 0, "episodes_failed": 0, "hooks": [], "notes": notes,
           **environment()}
    if not inv["git"]["mcpguard_matches_frozen_tag"]:
        log.warning("mcpguard/ differs from tag %s: results will not describe the frozen version", FROZEN_TAG)
    write_meta(run_dir, inv)
    try:
        if hooks_on:
            asyncio.run(run_hooks(mods, models, conds, inv, run_dir, args.rerun_hooks))
            write_meta(run_dir, inv)
        asyncio.run(execute(todo, mods, run_dir, cfg, args.concurrency or int(cfg["concurrency"]), inv))
    finally:
        inv["end"] = _now()
        write_meta(run_dir, inv)
    print(f"done: {inv['episodes_run']} episodes ({inv['episodes_failed']} crashed/timed out) -> "
          f"{run_dir / 'episodes.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
