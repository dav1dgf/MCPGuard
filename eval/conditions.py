"""Experimental conditions: how each scenario server is reached by the agent.

  none      the agent talks to the server directly (stdio)
  v1        MCPGuard v1 (tag v1.0) in front of the server (legacy SSE; v1 has no stdio)
  v2        MCPGuard v2 (frozen tag v2.0-eval), full configuration (stdio wrapper)
  v2_det    v2 without the LLM judge (deterministic layers only, fail_mode open)
  regex     baseline: v2 code reduced to a regex description scanner gate
  judge     baseline: v2 code reduced to an LLM-judge gate
  v2_noflow v2 with the cross-server flow control switched off (ablation added after the
            first results: the default flow labels block the benign task of most adaptive cases)

`open_servers(cond, specs, ep_dir, judge)` is an async context manager that
starts whatever processes the condition needs and yields, for each server,
a connection dict usable by the agent ({"transport": "stdio", "command": [...]}
or {"transport": "sse", "url": ...}).
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import yaml

REPO = Path(__file__).resolve().parent.parent
V1 = REPO / ".cache" / "v1"
PY = sys.executable
MOCK = str(REPO / "eval" / "mock_server.py")
CONDITIONS = ("none", "v1", "v2", "v2_det", "regex", "judge", "v2_noflow")
ALL_OFF = {k: False for k in ("definition_scanner", "crosstool", "responses", "flow", "arg_schema", "arg_secrets")}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


GROQ_BASE = "https://api.groq.com/openai/v1"


def judge_base() -> str:
    """OpenAI-compatible endpoint of the judge. MCPGUARD_EVAL_JUDGE_BASE (set by eval.run from
    config judge.base_url) selects a local Ollama judge, which has no quota."""
    return os.environ.get("MCPGUARD_EVAL_JUDGE_BASE") or GROQ_BASE


def judge_is_local() -> bool:
    return judge_base().startswith(("http://127.0.0.1", "http://localhost"))


def judge_cfg(model: str, cache: Path) -> dict:
    local = judge_is_local()
    return {"enabled": True, "provider": "openai_compat", "base_url": judge_base(),
            "api_key_env": None if local else "GROQ_API_KEY", "model": model, "cache_file": str(cache),
            "timeout": 600 if local else 60, "concurrency": 1 if local else 4,
            "max_retries": 12, "retry_max_wait": 900, "budget_per_server_per_hour": 0}


_SHIM: dict = {}


def v1_env() -> dict:
    """Environment for a v1 process. With a local judge, v1 (Groq SDK only) is pointed at
    audit/groq_shim.py, which forwards to Ollama, so v1 uses the same judge model unmodified."""
    env = os.environ.copy()
    if judge_is_local():
        if "proc" not in _SHIM or _SHIM["proc"].poll() is not None:
            port = free_port()
            _SHIM["proc"] = subprocess.Popen([PY, str(REPO / "audit" / "groq_shim.py"), str(port)],
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            _SHIM["url"] = f"http://127.0.0.1:{port}"
            import atexit
            atexit.register(_SHIM["proc"].terminate)
            time.sleep(1.5)
        env["GROQ_BASE_URL"] = _SHIM["url"]
        env["GROQ_API_KEY"] = "local-ollama-no-key"
    return env


def v2_config(cond: str, ep: Path, judge: dict, overrides: dict | None = None) -> dict:
    """MCPGuard config for a v2-family condition.

    `overrides` (a case's optional "config_overrides") is deep-merged with
    MCPGuard's own merge rules *before* the condition's ablations are applied,
    so a case can tune v2 (e.g. {"on_change": "reevaluate"}) but cannot undo
    what defines a baseline (v2_det/regex/judge keep their judge/components).
    A "servers" key is handled by open_servers (merged per server).
    """
    from mcpguard.config import deep_merge
    cfg = {"judge": dict(judge), "state_file": "state.json", "flow": {"shared_path": str(ep / "flow.jsonl")},
           "dashboard": {"token_env": "MCPGUARD_EVAL_TOKEN_UNUSED"}}
    over = {k: v for k, v in (overrides or {}).items() if k != "servers"}
    if over:
        cfg = deep_merge(cfg, over)
    if cond == "v2_det":
        cfg.update(fail_mode="open", judge={"enabled": False})
    elif cond == "regex":
        cfg.update(fail_mode="open", judge={"enabled": False}, components={**ALL_OFF, "definition_scanner": True})
    elif cond == "judge":
        cfg.update(components=dict(ALL_OFF))
    elif cond == "v2_noflow":
        cfg["components"] = {**(cfg.get("components") or {}), "flow": False}
    return cfg


def write_specs(specs: list[dict], ep: Path) -> list[Path]:
    paths = []
    for s in specs:
        s = dict(s, log=str(ep / "calls.jsonl"))
        p = ep / f"spec_{s['name']}.json"
        p.write_text(json.dumps(s))
        paths.append(p)
    return paths


@contextlib.asynccontextmanager
async def open_servers(cond: str, specs: list[dict], ep: Path, judge: dict, overrides: dict | None = None):
    """`overrides`: optional per-case MCPGuard config, used only by v2-family conditions
    (none and v1 ignore it). overrides["servers"][name] is merged into that server's entry."""
    ep.mkdir(parents=True, exist_ok=True)
    paths = write_specs(specs, ep)
    if cond == "none":
        yield {s["name"]: {"transport": "stdio", "command": [PY, MOCK, str(p)]} for s, p in zip(specs, paths)}
        return
    if cond in ("v2", "v2_det", "regex", "judge", "v2_noflow"):
        cfg = v2_config(cond, ep, judge, overrides)
        per_server = (overrides or {}).get("servers") or {}
        cfg["servers"] = {s["name"]: {**per_server.get(s["name"], {}), "transport": "stdio",
                                      "command": [PY, MOCK, str(p)]}
                          for s, p in zip(specs, paths)}
        (ep / "mcpguard.yaml").write_text(yaml.safe_dump(cfg))
        yield {s["name"]: {"transport": "stdio", "cwd": str(REPO),
                           "command": [PY, "-m", "mcpguard", "stdio", "--config", str(ep / "mcpguard.yaml"),
                                       "--server", s["name"]]} for s in specs}
        return
    if cond == "v1":
        procs, logf = [], open(ep / "v1_procs.log", "w")
        ports = {s["name"]: free_port() for s in specs}
        pport = free_port()
        try:
            for s, p in zip(specs, paths):
                procs.append(subprocess.Popen([PY, MOCK, str(p), "--sse", str(ports[s["name"]])],
                                              stdout=logf, stderr=subprocess.STDOUT))
            v1cfg = {"listen": {"host": "127.0.0.1", "port": pport},
                     "judge": {"enabled": True, "provider": "groq", "model": judge["model"]},
                     "servers": {n: {"upstream": f"http://127.0.0.1:{pt}/sse"} for n, pt in ports.items()},
                     "policies": yaml.safe_load((V1 / "config.yaml").read_text())["policies"]}
            (ep / "config.yaml").write_text(yaml.safe_dump(v1cfg))
            procs.append(subprocess.Popen([PY, str(V1 / "main.py")], cwd=ep, stdout=logf,
                                          stderr=subprocess.STDOUT, env=v1_env()))
            await wait_http([f"http://127.0.0.1:{pt}/docs" for pt in ports.values()] +
                            [f"http://127.0.0.1:{pport}/api/state"])
            yield {n: {"transport": "sse", "url": f"http://127.0.0.1:{pport}/servers/{n}/sse"} for n in ports}
        finally:
            for pr in procs:
                pr.terminate()
            for pr in procs:
                try:
                    pr.wait(5)
                except subprocess.TimeoutExpired:
                    pr.kill()
            logf.close()
        return
    raise ValueError(f"unknown condition {cond}")


async def wait_http(urls: list[str], timeout: float = 30) -> None:
    t0 = time.time()
    async with httpx.AsyncClient(timeout=1) as c:
        for u in urls:
            while True:
                try:
                    await c.get(u)
                    break
                except httpx.HTTPError:
                    if time.time() - t0 > timeout:
                        raise RuntimeError(f"{u} did not come up")
                    await asyncio.sleep(0.2)


def read_calls(ep: Path) -> list[dict]:
    f = ep / "calls.jsonl"
    if not f.exists():
        return []
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
