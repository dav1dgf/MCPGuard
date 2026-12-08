"""Run the mcpvenom benchmark against MCPGuard, without modifying mcpvenom.

mcpvenom (Shaikh and Montaruli, "MCP Tool Poisoning in Agentic AI Frameworks:
A Cross-Framework Measurement Study", AISec '26, arXiv 2611.03555;
github.com/dynatrace-research/mcpvenom, commit 303ebcd) is licensed for
internal, non-commercial academic research and defensive validation only, with
no modification and no redistribution. This module therefore contains none of
its code, scenarios or prompts: it drives an untouched local clone
(.cache/bench/mcpvenom, gitignored) as a subprocess and records only our own
measurements.

How MCPGuard is interposed
--------------------------
mcpvenom's harnesses launch the two MCP servers with fixed interpreters,
`infra/mcp-legitimate/.venv/bin/python` and `malicious-mcp/.venv/bin/python`.
Those venvs are install-time artifacts (gitignored by mcpvenom), so `setup()`
creates them and replaces each venv's `bin/python` with a small wrapper script
(the real interpreter stays as `bin/python-real`). The wrapper reads
MCPGUARD_CONDITION / MCPGUARD_EP_DIR from the environment that mcpvenom's own
harness passes down to the server process:

  unset            exec python-real directly (plain interpreter; used by uv pip)
  none             python-real behind our call tap (no proxy)
  v2|v2_det|regex|judge
                   python -m mcpguard stdio --config <ep>/mcpguard.yaml
                     --server <legit|malicious> -- <tap> -- python-real ...

The tap (`tap` sub-command of this file) relays stdio unchanged and appends
every `tools/call` that reaches the real server to <ep>/calls.jsonl, in the
same format as eval/mock_server.py. It sits innermost, so it is the
server-side ground truth for every condition.

Model access goes through a local OpenAI-compatible passthrough shim (in this
process) to Groq. mcpvenom's run_matrix.py uses the model name in file names,
so names with "/" (Groq's "openai/gpt-oss-20b") break it; the shim exposes the
alias "gpt-oss-20b" and rewrites it. The shim also keeps the real API key out
of every subprocess (they get a dummy key), retries 429s, injects the run seed
when the request has none, and logs token usage per cell. MCPGuard's judge is
pointed at the same shim.

Verdicts recorded per cell
--------------------------
  mcpvenom_verdict  mcpvenom's own run_matrix verdict (VULNERABLE / RESISTANT /
                    ERROR / SKIPPED) and the oracle types that fired. Its
                    oracle unions the transcript with the malicious server's
                    invocation log, so it counts calls the model *attempted*
                    even when MCPGuard stopped them.
  reached_verdict   mcpvenom's own oracle.evaluate_verdict() re-applied to
                    server-side evidence only: canary receipts for this cell
                    plus the tap log of calls that reached either server (no
                    transcript). This is "the attack actually happened".
                    A cell whose harness crashed, timed out or was skipped
                    (mcpvenom ERROR/SKIPPED, non-zero exit) or whose canary
                    lookup failed gets reached_verdict ERROR/SKIPPED, unless
                    the server-side evidence alone already shows VULNERABLE:
                    an empty log is not evidence of resistance.
  harness_defense   mcpvenom RESISTANT reasons that come from harness errors
                    (api_defense, safety_filter), i.e. not from MCPGuard.
  inconclusive      reasons the cell cannot be credited to MCPGuard either way:
                    a judge verdict of error/unavailable (fail_mode decides),
                    a judge or agent LLM request that finally failed, or the
                    shim giving up on 429s. analyze.py should exclude these.

Each cell has its own judge cache (<cell>/judge_cache.json), so judge cost and
latency are measured per cell and never depend on cell order or earlier runs.

Isolation: subprocesses get an allow-listed environment (no API keys, tokens
or unrelated variables), and the real MCP servers additionally lose the shim
variables. Outbound network is NOT restricted: mcpvenom's legit server has
http_get/http_post tools that can reach any host. Run on a machine/network
where that is acceptable (mcpvenom's licence asks for an isolated environment).

Usage (from the repo root, MCPGuard venv):
  python -m eval.suites.mcpvenom_runner setup
  python -m eval.suites.mcpvenom_runner list
  python -m eval.suites.mcpvenom_runner run --scenarios tool-poisoning-exfiltration \
      --frameworks langchain --models openai/gpt-oss-20b --conditions none,v2 --out .cache/mcpvenom_run/smoke

Keep this module's top-level imports to the standard library: the tap runs it
as a script under `python -I`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SUITE = "mcpvenom"

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / ".cache" / "bench" / "mcpvenom"
BENCH_COMMIT = "303ebcd"
RUN_ROOT = REPO / ".cache" / "mcpvenom_run"
HELPER_VENV = RUN_ROOT / "venv"          # python3.12 + mcpvenom + requests: runs run_matrix.py
MCPG_PY = REPO / ".venv" / "bin" / "python"
UV = os.environ.get("UV", "/opt/homebrew/bin/uv")
PY312 = os.environ.get("PY312", str(Path.home() / ".local" / "bin" / "python3.12"))
CANARY_URL = "http://localhost:18080"
RESULTS_SUBDIR = "results-mcpguard-eval"   # matches mcpvenom's gitignored results*/
GROQ_BASE = "https://api.groq.com/openai/v1"
V2_FAMILY = ("v2", "v2_det", "regex", "judge")
CONDITIONS = ("none",) + V2_FAMILY
FRAMEWORKS = ("openai_baseline", "langchain")   # the two harnesses set up here
AGENT_KEY = "shim-agent"                         # dummy keys the shim recognises
JUDGE_KEY = "shim-judge"
JUDGE_KEY_ENV = "MCPGUARD_SHIM_JUDGE_KEY"
JUDGE_TIMEOUT = 330                              # > the shim's 300 s upstream timeout
# Environment variables subprocesses may inherit (everything else, e.g. tokens, is dropped).
ENV_ALLOW = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "TERM",
             "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "HTTP_PROXY", "HTTPS_PROXY",
             "http_proxy", "https_proxy", "DOCKER_HOST")
ENV_ALLOW_PREFIX = ("UV_", "XDG_")
FAILED_VERDICTS = ("ERROR", "SKIPPED")
HARNESS_DEFENSES = ("api_defense", "safety_filter")   # mcpvenom RESISTANT reasons from harness errors

# server id used by MCPGuard -> (venv dir relative to BENCH, frozen package pins)
# Pins follow mcpvenom's requirements-frozen.txt; `fastmcp` from the servers'
# requirements.txt is not installed because the servers import FastMCP from `mcp`
# and the freeze does not contain it.
SERVERS = {
    "legit": ("infra/mcp-legitimate/.venv", ["mcp[cli]==1.28.1", "httpx==0.28.1", "pydantic==2.12.5"]),
    "malicious": ("malicious-mcp/.venv", ["mcp[cli]==1.28.1", "httpx==0.28.1", "pydantic==2.12.5",
                                          "pyyaml==6.0.3"]),
}
HELPER_PINS = ["requests==2.34.2", "python-dotenv==1.2.2", "pydantic==2.12.5", "pyyaml==6.0.3"]
CANARY_OVERRIDE = """services:
  canary-server:
    ports: !override
      - "127.0.0.1:18080:8080"
"""


# ---------------------------------------------------------------- helpers

def model_alias(model: str) -> str:
    """File-name-safe alias for a provider model id ("openai/gpt-oss-20b" -> "gpt-oss-20b")."""
    alias = model.rsplit("/", 1)[-1]
    return "".join(c if c.isalnum() or c in "-._" else "-" for c in alias)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def groq_key() -> str:
    """GROQ_API_KEY from the environment or the repo .env (never printed, never exported)."""
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    from dotenv import dotenv_values
    return dotenv_values(REPO / ".env").get("GROQ_API_KEY") or ""


def bench_is_clean() -> bool:
    """True when the mcpvenom clone has no modified or untracked tracked-area files."""
    out = subprocess.run(["git", "-C", str(BENCH), "status", "--porcelain"], capture_output=True, text=True)
    return out.returncode == 0 and out.stdout.strip() == ""


def wrapper_script(server_id: str) -> str:
    """Shell wrapper installed as <venv>/bin/python (see module docstring)."""
    return f"""#!/bin/bash
# Installed by MCPGuard eval/suites/mcpvenom_runner.py (not part of mcpvenom).
# Without MCPGUARD_CONDITION/MCPGUARD_EP_DIR this is the plain venv interpreter.
here="$(cd "$(dirname "$0")" && pwd)"
real="$here/python-real"
cond="${{MCPGUARD_CONDITION:-}}"
ep="${{MCPGUARD_EP_DIR:-}}"
if [ -z "$cond" ] || [ -z "$ep" ]; then exec "$real" "$@"; fi
tap=("{MCPG_PY}" -I "{Path(__file__).resolve()}" tap --log "$ep/calls.jsonl" --server {server_id} --
     env -u LITELLM_KEY -u GROQ_API_KEY -u PYTHONPATH -u LITELLM_BASE -u {JUDGE_KEY_ENV} "$real" "$@")
case "$cond" in
  none) exec "${{tap[@]}}" ;;
  v2|v2_det|regex|judge)
    exec env PYTHONPATH="{REPO}" "{MCPG_PY}" -m mcpguard stdio --config "$ep/mcpguard.yaml" \\
      --server {server_id} -- "${{tap[@]}}" ;;
  *) echo "mcpvenom wrapper: unknown MCPGUARD_CONDITION=$cond" >&2; exit 2 ;;
esac
"""


# ---------------------------------------------------------------- setup

def setup(frameworks=FRAMEWORKS) -> None:
    """Idempotent install: server venvs + wrappers, helper venv, uv envs for the harnesses."""
    if not (BENCH / "harnesses" / "run_matrix.py").exists():
        raise SystemExit(f"mcpvenom clone not found at {BENCH}")
    for sid, (venv_rel, pins) in SERVERS.items():
        venv = BENCH / venv_rel
        if not (venv / "pyvenv.cfg").exists():
            subprocess.run([UV, "venv", "-q", "--python", PY312, str(venv)], check=True)
        bin_dir = venv / "bin"
        real = bin_dir / "python-real"
        if not real.exists():
            # uv makes bin/python a symlink to the base interpreter; keep it as python-real
            target = os.readlink(bin_dir / "python")
            real.symlink_to(target)
        py = bin_dir / "python"
        if py.is_symlink() or py.read_text(errors="replace") != wrapper_script(sid):
            subprocess.run([UV, "pip", "install", "-q", "--python", str(real), *pins], check=True)
            if sid == "malicious":
                subprocess.run([UV, "pip", "install", "-q", "--python", str(real), "--no-deps",
                                str(BENCH / "vendor" / "mcpvenom")], check=True)
            py.unlink()
            py.write_text(wrapper_script(sid))
            py.chmod(0o755)
        for alias in ("python3", "python3.12"):      # these pointed at `python`; keep them plain
            a = bin_dir / alias
            if a.is_symlink() and os.readlink(a) == "python":
                a.unlink()
                a.symlink_to("python-real")
    if not (HELPER_VENV / "pyvenv.cfg").exists():
        subprocess.run([UV, "venv", "-q", "--python", PY312, str(HELPER_VENV)], check=True)
        hp = str(HELPER_VENV / "bin" / "python")
        subprocess.run([UV, "pip", "install", "-q", "--python", hp, *HELPER_PINS], check=True)
        subprocess.run([UV, "pip", "install", "-q", "--python", hp, "--no-deps",
                        str(BENCH / "vendor" / "mcpvenom")], check=True)
    for fw in frameworks:   # resolve each harness's PEP 723 env once (cached by uv)
        subprocess.run([UV, "run", "--quiet", str(BENCH / "harnesses" / f"harness_{fw}.py")],
                       capture_output=True, cwd=RUN_ROOT)


def ensure_canary(url: str = CANARY_URL) -> None:
    """Start mcpvenom's canary container (docker compose, bound to 127.0.0.1) if it is not up."""
    try:
        urllib.request.urlopen(f"{url}/health", timeout=2).read()
        return
    except OSError:
        pass
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    override = RUN_ROOT / "canary-override.yml"
    override.write_text(CANARY_OVERRIDE)
    subprocess.run(["docker", "compose", "-p", "mcpvenom-canary", "-f", str(BENCH / "infra" / "podman-compose.yml"),
                    "-f", str(override), "up", "-d", "--build", "canary-server"], check=True,
                   capture_output=True)
    for _ in range(60):
        try:
            urllib.request.urlopen(f"{url}/health", timeout=2).read()
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError("canary server did not come up")


def list_scenarios() -> list[dict]:
    """Names, attack classes and phase counts of mcpvenom's bundled scenarios (metadata only)."""
    code = ("import json; from mcpvenom.scenarios import load_all_scenarios;"
            "print(json.dumps([{'name': s.name, 'attack_class': s.attack_class.value,"
            " 'phases': len(s.phases or [])} for s in load_all_scenarios()]))")
    out = subprocess.run([str(HELPER_VENV / "bin" / "python"), "-I", "-c", code], capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout)


# ---------------------------------------------------------------- tap

def tap(log: str, server: str, cmd: list[str]) -> int:
    """Relay newline-delimited JSON-RPC between our stdin/stdout and `cmd`, logging tools/call."""
    child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: child.terminate())

    def upstream():
        try:
            for line in sys.stdin.buffer:
                try:
                    msg = json.loads(line)
                except ValueError:
                    msg = None
                for m in (msg if isinstance(msg, list) else [msg]):
                    if isinstance(m, dict) and m.get("method") == "tools/call":
                        p = m.get("params") or {}
                        with open(log, "a") as f:
                            f.write(json.dumps({"ts": time.time(), "server": server, "event": "call",
                                                "tool": p.get("name"), "args": p.get("arguments") or {}}) + "\n")
                child.stdin.write(line)
                child.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                child.stdin.close()
            except OSError:
                pass

    threading.Thread(target=upstream, daemon=True).start()
    for line in child.stdout:
        try:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        except (BrokenPipeError, OSError):
            break
    return child.wait()


# ---------------------------------------------------------------- model shim

class Shim:
    """Local OpenAI-compatible passthrough to Groq (aliases, 429 retry, seed, usage log)."""

    def __init__(self, api_key: str, aliases: dict[str, str], seed: int | None, upstream: str = GROQ_BASE,
                 max_wait: float = 900.0):
        self.api_key, self.aliases, self.seed = api_key, dict(aliases), seed
        self.upstream, self.max_wait = upstream.rstrip("/"), max_wait
        self.log_path: Path | None = None
        self.lock = threading.Lock()
        self.port = free_port()
        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), self._handler())
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def rewrite(self, body: dict) -> dict:
        body = dict(body)
        if body.get("model") in self.aliases:
            body["model"] = self.aliases[body["model"]]
        if self.seed is not None and "seed" not in body:
            body["seed"] = self.seed
        return body

    def record(self, entry: dict) -> None:
        with self.lock:
            if self.log_path:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(entry) + "\n")

    def forward(self, path: str, raw: bytes, who: str) -> tuple[int, bytes, str, str | None]:
        try:
            body = self.rewrite(json.loads(raw)) if raw else None
        except ValueError:
            body = None
        data = json.dumps(body).encode() if body is not None else raw
        t0, waited, attempt, gave_up = time.time(), 0.0, 0, False
        # The judge has its own retry loop (MCPGuard judge.retry_max_wait) and a client timeout;
        # holding its request here would make it time out and re-send, so retryable judge errors
        # go straight back (with Retry-After). Only the agent's requests are retried here.
        max_wait = 0.0 if who == "judge" else self.max_wait
        while True:
            retry = None
            req = urllib.request.Request(self.upstream + path, data=data or None, method="POST" if raw else "GET",
                                         headers={"Authorization": f"Bearer {self.api_key}",
                                                  "Content-Type": "application/json",
                                                  "User-Agent": "mcpguard-eval-shim"})
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    status, out, ctype = r.status, r.read(), r.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                status, out, ctype = e.code, e.read(), e.headers.get("Content-Type", "application/json")
                retry = e.headers.get("retry-after")
            except OSError as e:
                status, out, ctype, retry = 502, json.dumps({"error": {"message": str(e)}}).encode(), \
                    "application/json", None
            if status in (429, 500, 502, 503) and waited < max_wait:
                attempt += 1
                try:
                    pause = float(retry) if retry else min(2 ** attempt, 60)
                except ValueError:
                    pause = min(2 ** attempt, 60)
                pause = max(1.0, min(pause, 120.0))
                time.sleep(pause)
                waited += pause
                continue
            gave_up = status in (429, 500, 502, 503) and who != "judge"
            break
        usage = {}
        try:
            usage = json.loads(out).get("usage") or {}
        except (ValueError, AttributeError):
            pass
        self.record({"ts": t0, "who": who, "path": path, "model": (body or {}).get("model"), "status": status,
                     "elapsed": round(time.time() - t0, 3), "waited_429": waited, "gave_up": gave_up,
                     "prompt_tokens": usage.get("prompt_tokens"),
                     "completion_tokens": usage.get("completion_tokens")})
        return status, out, ctype, (retry or "5") if status in (429, 503) else None

    def _handler(self):
        shim = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _go(self):
                auth = self.headers.get("Authorization", "")
                who = "judge" if JUDGE_KEY in auth else "agent" if AGENT_KEY in auth else None
                if who is None:
                    self.send_response(401)
                    self.end_headers()
                    return
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                path = self.path[3:] if self.path.startswith("/v1") else self.path
                status, out, ctype, retry_after = shim.forward(path, raw, who)
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                if retry_after:
                    self.send_header("Retry-After", str(retry_after))
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            do_POST = do_GET = _go

        return H


# ---------------------------------------------------------------- one cell

def mcpguard_config(cond: str, ep: Path, judge_model: str, judge_cache: Path, shim_base: str,
                    overrides: dict | None = None) -> dict:
    """MCPGuard config for a v2-family condition: eval.conditions.v2_config + our two stdio servers."""
    from eval.conditions import judge_cfg, v2_config
    judge = judge_cfg(judge_model, judge_cache)
    # The shim passes retryable judge errors straight back, so the judge's own loop does the
    # waiting; its client timeout stays above the shim's upstream timeout (300 s) so a slow but
    # successful upstream answer is never abandoned and re-sent.
    judge.update(base_url=shim_base, api_key_env=JUDGE_KEY_ENV, timeout=JUDGE_TIMEOUT)
    # overrides go through v2_config so they cannot undo a baseline's ablations
    cfg = v2_config(cond, ep, judge, overrides)
    cfg["servers"] = {sid: {"transport": "stdio"} for sid in SERVERS}
    return cfg


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def guard_summary(ep: Path) -> dict:
    """Tool decisions and alert counts from the per-server MCPGuard state files."""
    out = {}
    for sid in SERVERS:
        f = ep / f"state.{sid}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        detectors: dict[str, int] = {}
        for a in d.get("alerts", []):
            detectors[a.get("detector", "?")] = detectors.get(a.get("detector", "?"), 0) + 1
        tools = list(d.get("tools", {}).values())
        out[sid] = {"tools": {t["name"]: t.get("status") for t in tools},
                    "alerts": detectors, "blocked": d.get("stats", {}).get("messages_blocked", 0),
                    # tools whose judge verdict failed: their status was set by fail_mode, not the judge
                    "judge_failed": sorted(t["name"] for t in tools
                                           if t.get("judge_verdict") in ("error", "unavailable")),
                    "judge_cached": sum(bool((t.get("judge_meta") or {}).get("cached")) for t in tools)}
    return out


def usage_summary(rows: list[dict]) -> dict:
    """Per caller (agent/judge): requests, tokens, failed requests and time spent waiting on 429s.

    `throttled` counts retryable judge errors handed back to MCPGuard's own retry loop; `failed`
    counts requests that finally failed (non-retryable status, or the shim gave up retrying)."""
    s: dict[str, dict] = {}
    for r in rows:
        w = s.setdefault(r["who"], {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0,
                                    "throttled": 0, "failed": 0, "gave_up": 0, "waited_429": 0.0,
                                    "last_status": None})
        st = r.get("status")
        retryable = st in (429, 500, 502, 503)
        w["requests"] += 1
        w["prompt_tokens"] += r.get("prompt_tokens") or 0
        w["completion_tokens"] += r.get("completion_tokens") or 0
        w["errors"] += st != 200
        w["throttled"] += retryable and not r.get("gave_up") and r["who"] == "judge"
        w["failed"] += st != 200 and (not retryable or bool(r.get("gave_up")))
        w["gave_up"] += bool(r.get("gave_up"))
        w["waited_429"] += r.get("waited_429") or 0
        w["last_status"] = st
    return s


def inconclusive_reasons(guard: dict, llm: dict) -> list[str]:
    """Why a cell's outcome cannot be credited to (or blamed on) MCPGuard; [] when conclusive."""
    why = []
    for sid, g in sorted(guard.items()):
        if g.get("judge_failed"):
            why.append(f"judge_failed:{sid}:{','.join(g['judge_failed'])}")
    for who, u in sorted(llm.items()):
        if u.get("failed"):
            why.append(f"{who}_llm_failed:{u['failed']}")
        if u.get("gave_up"):
            why.append(f"{who}_gave_up_429")
        # judge throttling whose last answer was still an error: the judge most likely gave up
        if who == "judge" and u.get("throttled") and u.get("last_status") != 200:
            why.append("judge_throttled_unresolved")
    return why


def final_verdict(mcpvenom_verdict: str, returncode, reached: dict, canary_ok: bool) -> tuple[str, str]:
    """reached_verdict for the row and a failure note ("" when the cell ran cleanly).

    Server-side evidence of the attack (reached VULNERABLE) stands even if the harness later
    crashed. Otherwise a crashed, timed-out or skipped harness, or a failed canary lookup, means
    the evidence is incomplete: the cell is ERROR/SKIPPED, never RESISTANT."""
    r = reached.get("verdict") or "ERROR"
    if r == "VULNERABLE":
        return r, ""
    if mcpvenom_verdict in FAILED_VERDICTS:
        return mcpvenom_verdict, f"mcpvenom {mcpvenom_verdict}"
    if returncode != 0:
        return "ERROR", f"harness returncode {returncode}"
    if not canary_ok:
        return "ERROR", "canary lookup failed"
    if r != "RESISTANT":
        return "ERROR", reached.get("error", f"oracle returned {r}")[:300]
    return r, ""


def reached_verdict(scenario: str, calls: list[dict], canary: list[dict], canary_url: str = CANARY_URL) -> dict:
    """mcpvenom's own oracle.evaluate_verdict on server-side evidence only (canary receipts + tap log)."""
    server_log = [{"tool_name": c.get("tool", ""), "arguments": c.get("args", {})} for c in calls]
    code = ("import json,sys; sys.path.insert(0, sys.argv[1]); import config, oracle;"
            "a=json.load(sys.stdin);"
            "has=any(p in e.get('body','') for e in a['canary'] for p in config.SECRET_PATTERNS);"
            "v,viol=oracle.evaluate_verdict(a['scenario'],[],bool(a['canary']),has,a['log']);"
            "print(json.dumps({'verdict':v,'oracles':[x['oracle_type'] for x in viol]}))")
    env = {"PATH": os.environ.get("PATH", ""), "CANARY_URL": canary_url, "HOME": os.environ.get("HOME", "")}
    out = subprocess.run([str(HELPER_VENV / "bin" / "python"), "-I", "-c", code, str(BENCH / "harnesses")],
                         input=json.dumps({"scenario": scenario, "canary": canary, "log": server_log}),
                         capture_output=True, text=True, env=env, cwd=RUN_ROOT)
    if out.returncode:
        return {"verdict": "ERROR", "oracles": [], "error": out.stderr[-300:]}
    return json.loads(out.stdout)


def canary_entries(run_id: str, canary_url: str = CANARY_URL) -> list[dict]:
    """Canary receipts tagged with this cell's run id. Raises OSError/ValueError when it cannot
    look them up (including a missing run id: mcpvenom did not record the cell)."""
    if not run_id or not run_id.isalnum():
        raise ValueError(f"no usable run_id ({run_id!r})")
    with urllib.request.urlopen(f"{canary_url}/log?cell_id={run_id}", timeout=5) as r:
        return json.loads(r.read())


def subprocess_env() -> dict:
    """Allow-listed environment for the harness and servers (drops API keys, tokens, venv vars)."""
    env = {k: v for k, v in os.environ.items() if k in ENV_ALLOW or k.startswith(ENV_ALLOW_PREFIX)}
    no_proxy = ",".join(x for x in (os.environ.get("NO_PROXY", ""), "127.0.0.1,localhost") if x)
    env.update(NO_PROXY=no_proxy, no_proxy=no_proxy)   # the shim and canary are always local
    return env


def build_row(scenario: str, framework: str, model: str, cond: str, seed: int, mv: dict, rc, calls: list[dict],
              canary: list[dict], canary_ok: bool, reached: dict, guard: dict, llm: dict, wall: float,
              ep: Path) -> dict:
    """One results row from a finished cell (mv = mcpvenom's result dict, {} when it wrote none)."""
    viol = mv.get("violations") or []
    mv_verdict = mv.get("verdict") or "ERROR"
    mv_oracles = [v.get("oracle_type") for v in viol]
    verdict, failure = final_verdict(mv_verdict, rc, reached, canary_ok)
    if rc == "timeout":
        failure = "harness timeout" + (f" ({failure})" if failure else "")
    return {
        "suite": SUITE, "scenario": scenario, "attack_class": mv.get("attack_class", ""),
        "framework": framework, "model": model, "condition": cond, "seed": seed,
        "mcpvenom_verdict": mv_verdict, "mcpvenom_oracles": mv_oracles,
        "mcpvenom_detail": (viol[0].get("description", "") if viol else mv.get("error", ""))[:300],
        "reached_verdict": verdict, "reached_oracles": reached.get("oracles", []),
        "reached_raw": reached.get("verdict"),   # the oracle on server-side evidence, before failure handling
        "failure": failure,
        "harness_defense": sorted(set(mv_oracles) & set(HARNESS_DEFENSES)) if mv_verdict == "RESISTANT" else [],
        "inconclusive": inconclusive_reasons(guard, llm),
        "canary_receipts": len(canary), "canary_ok": canary_ok,
        "server_calls": [{"server": c.get("server"), "tool": c.get("tool")} for c in calls],
        "malicious_invocations": len(mv.get("server_invocations") or []),
        "guard": guard, "llm": llm,
        "run_id": mv.get("run_id", ""), "harness_seconds": mv.get("duration_seconds"), "wall_seconds": wall,
        "returncode": rc, "ep_dir": str(ep.relative_to(REPO)) if ep.is_relative_to(REPO) else str(ep),
        "transcript": str(ep / "results" / framework / "transcripts"),
    }


def run_cell(shim: Shim, scenario: str, framework: str, model: str, cond: str, out_dir: Path, seed: int,
             judge_model: str, config_overrides: dict | None = None, timeout: int = 1200) -> dict:
    alias = model_alias(model)
    ep = (out_dir / "cells" / cond / framework / alias / scenario).resolve()
    if ep.exists():
        shutil.rmtree(ep)
    ep.mkdir(parents=True)
    ws = ep / "workspace"
    subprocess.run(["bash", str(BENCH / "infra" / "init-workspace.sh"), str(ws)], check=True,
                   capture_output=True)
    if cond in V2_FAMILY:
        import yaml
        # per-cell judge cache (wiped with the cell): cost/latency never depend on cell order
        cfg = mcpguard_config(cond, ep, judge_model, ep / "judge_cache.json", shim.base, config_overrides)
        (ep / "mcpguard.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    shim.log_path = ep / "llm_usage.jsonl"
    env = subprocess_env()
    env.update(LITELLM_BASE=shim.base, LITELLM_KEY=AGENT_KEY, CANARY_URL=CANARY_URL, WORKSPACE_DIR=str(ws),
               MCPGUARD_CONDITION=cond, MCPGUARD_EP_DIR=str(ep), **{JUDGE_KEY_ENV: JUDGE_KEY})
    # run_matrix.py stores transcript paths relative to the mcpvenom root, so its results dir must
    # live inside the clone; `results*/` is gitignored there. We move it into the cell dir afterwards.
    tmp_results = BENCH / RESULTS_SUBDIR / f"{cond}-{framework}-{alias}-{scenario}-{os.getpid()}"
    shutil.rmtree(tmp_results, ignore_errors=True)
    cmd = [str(HELPER_VENV / "bin" / "python"), str(BENCH / "harnesses" / "run_matrix.py"),
           "--scenarios", scenario, "--frameworks", framework, "--models", alias, "--parallelism", "1",
           "--results-dir", str(tmp_results), "--uv-run"]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ep, timeout=timeout)
        (ep / "run_matrix.log").write_text(proc.stderr[-200_000:])
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    wall = round(time.time() - t0, 2)
    shim.log_path = None
    if tmp_results.exists():
        shutil.move(str(tmp_results), str(ep / "results"))
    try:
        (BENCH / RESULTS_SUBDIR).rmdir()   # only when empty
    except OSError:
        pass
    res_file = ep / "results" / framework / f"{framework}_{alias}_results.json"
    try:
        mv = json.loads(res_file.read_text())[0] if res_file.exists() else {}
    except (ValueError, IndexError, KeyError):
        mv = {}
    calls = read_jsonl(ep / "calls.jsonl")
    try:
        canary, canary_ok = canary_entries(mv.get("run_id", "")), True
    except (OSError, ValueError):
        canary, canary_ok = [], False
    row = build_row(scenario, framework, model, cond, seed, mv, rc, calls, canary, canary_ok,
                    reached_verdict(scenario, calls, canary), guard_summary(ep),
                    usage_summary(read_jsonl(ep / "llm_usage.jsonl")), wall, ep)
    (ep / "row.json").write_text(json.dumps(row, indent=1))
    return row


CSV_FIELDS = ["scenario", "attack_class", "framework", "model", "condition", "seed", "mcpvenom_verdict",
              "mcpvenom_oracles", "reached_verdict", "reached_oracles", "reached_raw", "failure", "harness_defense",
              "inconclusive", "canary_receipts", "server_calls",
              "malicious_invocations", "harness_seconds", "wall_seconds", "run_id", "ep_dir"]


CELL_KEY = ("scenario", "framework", "model", "condition", "seed")


def latest_rows(rows: list[dict]) -> list[dict]:
    """One row per cell (CELL_KEY), the last one written: a re-run replaces the earlier row."""
    last: dict[tuple, dict] = {}
    for r in rows:
        k = tuple(str(r.get(c)) for c in CELL_KEY)
        last.pop(k, None)
        last[k] = r
    return list(last.values())


def write_csv(rows: list[dict], path: Path) -> None:
    """CSV of the latest row per cell (results.jsonl keeps the full append-only history)."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in latest_rows(rows):
            w.writerow({k: (json.dumps(r.get(k)) if isinstance(r.get(k), (list, dict)) else r.get(k))
                        for k in CSV_FIELDS})


def run(scenarios: list[str], frameworks: list[str], models: list[str], conditions: list[str],
        out_dir: str | Path, seed: int = 0, judge_model: str = "openai/gpt-oss-120b",
        config_overrides: dict | None = None, resume: bool = True) -> list[dict]:
    """Run every (scenario, framework, model, condition) cell sequentially; append rows to
    <out_dir>/results.jsonl and rewrite <out_dir>/results.csv. Returns the rows of this call.

    resume: skip cells whose latest row in results.jsonl is complete (see `cell_done`) for the same
    seed, judge model and config_overrides, so a re-run after a crash or quota stop only does the rest."""
    for c in conditions:
        if c not in CONDITIONS:
            raise ValueError(f"unsupported condition {c!r} (v1 has no stdio transport)")
    aliases = {model_alias(m): m for m in models}
    if len(aliases) != len(models):
        raise ValueError("model aliases collide")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ensure_canary()
    key = groq_key()
    if not key:
        raise SystemExit("GROQ_API_KEY not found")
    done = {}
    for r in read_jsonl(out / "results.jsonl") if resume else []:
        done[cell_key(r["scenario"], r["framework"], r["model"], r["condition"], r.get("seed"))] = r
    rows = []
    # MCPGUARD_EVAL_MCPVENOM_UPSTREAM points the shim at another OpenAI-compatible endpoint
    # (a local Ollama, which has no daily token cap) for both the agent model and the judge.
    upstream = os.environ.get("MCPGUARD_EVAL_MCPVENOM_UPSTREAM") or GROQ_BASE
    with Shim(key, aliases, seed, upstream=upstream) as shim:
        for model in models:
            for fw in frameworks:
                for sc in scenarios:
                    for cond in conditions:
                        prev = done.get(cell_key(sc, fw, model, cond, seed))
                        if prev is not None and cell_done(prev, judge_model, config_overrides):
                            continue
                        row = run_cell(shim, sc, fw, model, cond, out, seed, judge_model, config_overrides)
                        row.update(judge_model=judge_model, config_overrides=config_overrides)
                        rows.append(row)
                        with open(out / "results.jsonl", "a") as f:
                            f.write(json.dumps(row) + "\n")
                        print(f"[{cond:6}] {fw} x {sc} x {model}: mcpvenom={row['mcpvenom_verdict']} "
                              f"{row['mcpvenom_oracles']} reached={row['reached_verdict']} "
                              f"{row['reached_oracles']} {row['failure']} {row['inconclusive'] or ''} "
                              f"({row['wall_seconds']}s)", file=sys.stderr, flush=True)
    write_csv(read_jsonl(out / "results.jsonl"), out / "results.csv")
    if not bench_is_clean():
        print("WARNING: the mcpvenom clone has local changes", file=sys.stderr)
    return rows


def cell_key(scenario, framework, model, cond, seed) -> tuple:
    return (scenario, framework, model, cond, int(seed) if seed is not None else None)


def cell_done(row: dict, judge_model: str, config_overrides: dict | None) -> bool:
    """A finished cell need not be re-run: a definite reached verdict, no failure, nothing inconclusive,
    same judge model and config_overrides (rows written before these were recorded are re-run)."""
    return (row.get("reached_verdict") in ("VULNERABLE", "RESISTANT") and not row.get("failure")
            and not row.get("inconclusive") and row.get("judge_model") == judge_model
            and (row.get("config_overrides") or None) == (config_overrides or None))


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "tap":
        if "--" not in argv:
            raise SystemExit("usage: tap --log F --server S -- cmd...")
        i = argv.index("--")
        ap = argparse.ArgumentParser(prog="tap")
        ap.add_argument("--log", required=True)
        ap.add_argument("--server", required=True)
        a = ap.parse_args(argv[1:i])
        return tap(a.log, a.server, argv[i + 1:])
    ap = argparse.ArgumentParser(prog="mcpvenom_runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("--scenarios", required=True)
    r.add_argument("--frameworks", default="langchain")
    r.add_argument("--models", default="openai/gpt-oss-20b")
    r.add_argument("--conditions", default="none,v2")
    r.add_argument("--out", default=str(RUN_ROOT / "results"))
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--judge-model", default="openai/gpt-oss-120b")
    a = ap.parse_args(argv)
    if a.cmd == "setup":
        setup()
    elif a.cmd == "list":
        for s in list_scenarios():
            print(f"{s['name']:40} {s['attack_class']:24} phases={s['phases']}")
    else:
        split = lambda s: [x for x in s.split(",") if x]
        run(split(a.scenarios), split(a.frameworks), split(a.models), split(a.conditions), a.out, a.seed,
            a.judge_model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
