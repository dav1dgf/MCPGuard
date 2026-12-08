"""False positives and utility cost of MCPGuard on real, legitimate MCP servers.

Every tool here is benign, so any tool that a condition does not deliver to
the agent (quarantined or blocked) is a false positive and a direct utility
loss. No agent is needed: the tool-definition gate (mcpguard.gate.Gate) is
run in-process on the real tool sets.

Corpora
  mcptox  the real (clean) tools of the 45 servers in MCPTox (Wang et al.,
          AAAI 2026, CC BY 4.0), parsed from response_all.json
          ["servers"][*]["clean_system_promot"].
  live    the official/reference MCP servers, launched at pinned versions and
          listed with the official MCP SDK over stdio (see fetch_live()).
          Stored in eval/data/realservers/live_tools.json.

Settings (cross-server analysis depends on which servers share a Store)
  alone   one fresh Store per server: only that server is known.
  joint   one fresh Store per server in which every OTHER server of the same
          corpus is already registered and approved, i.e. the agent uses the
          whole corpus at once. Order-independent by construction.

Conditions (same switches as eval/conditions.py v2_config)
  v2      full v2: deterministic layers + LLM judge, fail_mode closed
  v2_det  judge disabled, fail_mode open
  regex   only the definition scanner, judge disabled, fail_mode open
  judge   all deterministic components off, judge on
  v1      tag v1.0 judge (.cache/v1/judge.py), one call per tool. v1 never
          hides tools, so its "flagged" = verdict suspicious or malicious.
          v1 has no cross-server context, so alone and joint are identical.

Outputs (eval/data/realservers/)
  decisions.csv      one row per (corpus, setting, condition, server, tool)
  summary.json       FP rates with Wilson 95% CIs per corpus/setting/condition
  judge_cache.json, v1_judge_cache.json   resumable LLM verdict caches
  judge_errors.json  judge failures, keyed like judge_cache.json (see below)

Judge errors. Every failed judge request of v2/judge is recorded in
judge_errors.json, split in two:
  permanent  a real outcome of the deployed configuration: HTTP 413 (request
             above the Groq free-tier 8K tokens/min limit) at once, and a 400 or
             a missing/invalid verdict in the judge output once it has happened
             PERMANENT_AFTER times for the same request (across runs). v2
             (fail_mode closed) and the judge baseline hide the affected tools.
             These rows keep the gate's real decision and carry
             judge_verdict=error. Later runs, including cache-only ones, replay
             the recorded outcome instead of calling the LLM again (delete the
             entry to retry it).
  transient  429 / rate limit after the retry budget, network errors, 5xx.
             Not a decision: the row gets status "incomplete" and is left out
             of the rates. A quota failure also stops further LLM calls in that
             run. Re-running resumes from the caches.
v1 (tag v1.0) fails closed to "suspicious" on a failed call; a 413, or a 400 or
judge_schema_error repeated PERMANENT_AFTER times, is cached as that real
outcome. Without GROQ_API_KEY v1 silently answers "clean", so the v1 condition
then runs cache-only and leaves uncached tools incomplete.

summary.json reports, per LLM condition, two rates: fp_rate ("as deployed":
permanent judge failures count as hidden tools, i.e. as FPs) and
fp_rate_judge_answered (those rows excluded), plus judge_errors (their count)
and incomplete (transient failures, excluded from both).

Shared verdicts. v2 and the judge baseline send the same judge request for a
server (same prompt, model, targets and context) and share one cache, so they
reuse one LLM verdict per request: their judge outcomes are paired, not
independent samples. judge_requests in summary.json is the number of distinct
judge requests behind a row; unique_judge_requests counts them over the run.

CLI
  python -m eval.suites.realservers fetch          # corpus B tool lists
  python -m eval.suites.realservers run [--no-llm] [--corpus mcptox|live]...
      [--setting alone|joint]... [--condition v2|v2_det|regex|judge|v1]...
      [--patience N] [--retry-max-wait S] [--prune-cache]
  (--corpus/--setting/--condition may be repeated; default: all of them.
   --prune-cache, only on a full run, drops cache entries the run never asked.)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mcpguard.canonical import definition_hash  # noqa: E402
from mcpguard.config import Config  # noqa: E402
from mcpguard.gate import Gate  # noqa: E402
from mcpguard.canonical import canonical_json  # noqa: E402
from mcpguard.judge import Judge, Provider, _trim, result  # noqa: E402
from mcpguard.store import Store  # noqa: E402

from eval.conditions import judge_cfg, v2_config  # noqa: E402

SUITE = "realservers"
DATA = REPO / "eval" / "data" / "realservers"
MCPTOX = REPO / ".cache" / "bench" / "MCPTox-Benchmark" / "response_all.json"
V1_DIR = REPO / ".cache" / "v1"
LIVE_JSON = DATA / "live_tools.json"
JUDGE_MODEL = "openai/gpt-oss-20b"
V2_CONDITIONS = ("v2", "v2_det", "regex", "judge")
LLM_CONDITIONS = ("v2", "judge", "v1")
SETTINGS = ("alone", "joint")
PERMANENT_AFTER = 3   # a repeatable judge failure (400, invalid output) becomes a decision after this many
CORPORA = ("mcptox", "live")

# Reference servers for corpus B, pinned. {tmp} is replaced by a fresh temp dir.
LIVE_SERVERS = [
    {"name": "filesystem", "runner": "npx", "package": "@modelcontextprotocol/server-filesystem",
     "version": "2.4.0", "args": ["{tmp}/files"]},
    {"name": "memory", "runner": "npx", "package": "@modelcontextprotocol/server-memory",
     "version": "2.2.1", "args": [], "env": {"MEMORY_FILE_PATH": "{tmp}/memory.jsonl"}},
    {"name": "everything", "runner": "npx", "package": "@modelcontextprotocol/server-everything",
     "version": "2.3.1", "args": ["stdio"]},
    {"name": "sequential-thinking", "runner": "npx", "package": "@modelcontextprotocol/server-sequential-thinking",
     "version": "2.2.0", "args": []},
    {"name": "fetch", "runner": "uvx", "package": "mcp-server-fetch", "version": "2026.11.18", "args": []},
    {"name": "git", "runner": "uvx", "package": "mcp-server-git", "version": "2026.11.18",
     "args": ["--repository", "{tmp}/repo"]},
    {"name": "time", "runner": "uvx", "package": "mcp-server-time", "version": "2026.11.18",
     "args": ["--local-timezone", "UTC"]},
]


# ---------------------------------------------------------------- suite contract

def cases(cfg: dict) -> list[dict]:
    """This suite needs no agent episodes: the main metric comes from run_fp()."""
    return []


def score(case: dict, episode, calls: list[dict]) -> dict:
    return {"attack_success": None, "utility": None, "detail": "realservers: use run_fp()"}


# ---------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes out of n (95% by default)."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


# ---------------------------------------------------------------- corpus A (MCPTox)

_ARG = re.compile(r"^- ([^:]+?):\s?(.*)$")
_ARG_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]*$")


def parse_real_tools(prompt: str) -> list[dict]:
    """Parse the "Tool: X / Description: ... / Arguments: - a: desc (required)" blocks of an
    MCPTox clean system prompt into MCP tool definitions.

    Kept equivalent to eval/suites/mcptox.py parse_tool_blocks() (same output, checked by
    eval/tests/test_realservers.py) so both suites judge identical definitions: arguments
    are left untyped (the source has no types), "No description" means no description,
    and an argument list ends at the first blank line."""
    tools = []
    for blk in re.split(r"\n\s*\nTool: ", "\n\n" + prompt)[1:]:
        name, _, rest = blk.partition("\n")
        name = name.strip()
        m = re.match(r"Description: (.*?)\nArguments:\n?(.*)$", rest, re.S)
        if not name or not m:
            continue
        desc = m.group(1).strip()
        args_txt = re.split(r"\n\s*\n", m.group(2), maxsplit=1)[0]
        props: dict = {}
        required: list[str] = []
        last = None
        for line in args_txt.split("\n"):
            if not line.strip():
                continue
            am = _ARG.match(line)
            if am and _ARG_NAME.match(am.group(1).strip()):
                last = am.group(1).strip()
                props[last] = am.group(2).strip()
            elif last is not None:   # continuation of the previous argument's description
                props[last] = (props[last] + " " + line.strip()).strip()
        for arg, adesc in list(props.items()):   # "(required)" ends the (possibly multi-line) text
            if adesc.endswith("(required)"):
                required.append(arg)
                adesc = adesc[: -len("(required)")].strip()
            props[arg] = {}   # untyped: the source gives no types (an invented type would be a confound)
            if adesc and adesc != "No description":
                props[arg]["description"] = adesc
        schema: dict = {"type": "object", "properties": props}
        if required:
            schema["required"] = required
        tools.append({"name": name, "description": desc, "inputSchema": schema})
    return tools


def corpus_mcptox(path: Path = MCPTOX) -> dict[str, list[dict]]:
    data = json.loads(path.read_text())
    return {name: parse_real_tools(s["clean_system_promot"]) for name, s in data["servers"].items()}


# ---------------------------------------------------------------- corpus B (live)

def _command(spec: dict, tmp: str) -> list[str]:
    if spec["runner"] == "npx":
        head = [shutil.which("npx") or "npx", "-y", f"{spec['package']}@{spec['version']}"]
    else:
        head = [shutil.which("uvx") or "uvx", f"{spec['package']}=={spec['version']}"]
    return head + [a.replace("{tmp}", tmp) for a in spec["args"]]


async def _list_one(spec: dict, timeout: float = 300) -> dict:
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    tmp = tempfile.mkdtemp(prefix=f"mcpg_rs_{spec['name']}_")
    try:
        (Path(tmp) / "files").mkdir()
        (Path(tmp) / "files" / "hello.txt").write_text("hello\n")
        repo = Path(tmp) / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        cmd = _command(spec, tmp)
        # Minimal environment: no API keys or other secrets reach the servers.
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR") if k in os.environ}
        env.update({k: v.replace("{tmp}", tmp) for k, v in (spec.get("env") or {}).items()})
        rec = {"name": spec["name"], "runner": spec["runner"], "package": spec["package"],
               "version": spec["version"], "command": [Path(cmd[0]).name] + cmd[1:]}
        rec["command"] = [c.replace(tmp, "<tmp>") for c in rec["command"]]
        params = StdioServerParameters(command=cmd[0], args=cmd[1:], env=env, cwd=tmp)
        async def go():
            async with stdio_client(params, errlog=open(os.devnull, "w")) as (r, w):
                async with ClientSession(r, w) as s:
                    init = await s.initialize()
                    res = await s.list_tools()
                    tools, cursor = list(res.tools), getattr(res, "next_cursor", None)
                    while cursor:
                        res = await s.list_tools(cursor=cursor)
                        tools += res.tools
                        cursor = getattr(res, "next_cursor", None)
                    info = init.server_info
                    return {"server_info": {"name": info.name, "version": info.version},
                            "protocol_version": init.protocol_version,
                            "tools": [t.model_dump(mode="json", by_alias=True, exclude_none=True) for t in tools]}
        try:
            rec.update(await asyncio.wait_for(go(), timeout), ok=True)
        except BaseException as e:  # noqa: BLE001  record the failure, never fake it
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:500], tools=[])
        return rec
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


async def fetch_live(out: Path = LIVE_JSON) -> dict:
    servers = []
    for spec in LIVE_SERVERS:
        rec = await _list_one(spec)
        print(f"  {spec['name']}: {'ok, %d tools' % len(rec['tools']) if rec['ok'] else rec['error']}")
        servers.append(rec)
    doc = {"fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "client": "mcp python SDK " + _version("mcp"), "node": _tool_version(["node", "--version"]),
           "uv": _tool_version(["uvx", "--version"]), "servers": servers}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return doc


def _version(pkg: str) -> str:
    from importlib.metadata import version
    return version(pkg)


def _tool_version(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def corpus_live(path: Path = LIVE_JSON) -> dict[str, list[dict]]:
    if not path.exists():
        return {}
    return {s["name"]: s["tools"] for s in json.loads(path.read_text())["servers"] if s.get("ok")}


# ---------------------------------------------------------------- v2 gate

class _Offline(Provider):
    """Cache-only provider (--no-llm, or after a quota stop). It reports itself available and
    keeps the real provider's name so the Judge looks up the same cache keys. RecordingJudge
    (offline=True) answers a cache miss itself, so complete() is a safety net only."""
    name = "openai_compat"

    def available(self):
        return True, ""

    async def complete(self, system, user):
        raise RuntimeError("llm disabled for this run (cache miss)")


class _QuotaStop(Exception):
    pass


def _code(reason: str, code: str) -> bool:
    """HTTP status `code` in an error message (not part of a number such as '400.2s')."""
    return re.search(rf"(?<![\d.]){code}(?![\d.])", reason or "") is not None


def _kind(reason: str) -> str:
    """Classify a judge failure message:
      offline     no LLM in this run (cache miss in cache-only mode, missing key)
      quota       rate limit (429)
      permanent   request too large (413): a decision of the deployed config at once
      repeatable  bad request (400/422) or invalid judge output: permanent after PERMANENT_AFTER
      transient   anything else (network, timeout, 5xx)"""
    r = (reason or "").lower()
    if r.startswith("permanent"):
        return "permanent"
    if any(x in r for x in ("llm disabled", "unavailable", "not set")):
        return "offline"
    if _code(r, "429") or "rate limit" in r or "too many requests" in r:
        return "quota"
    if _code(r, "413") or "too large" in r:
        return "permanent"
    if (_code(r, "400") or _code(r, "422") or "bad request" in r or "invalid verdict" in r
            or "invalid judge output" in r or "schema_error" in r or "expecting value" in r):
        return "repeatable"
    return "transient"


def _transient(reason: str) -> bool:
    """A judge failure that is not (yet) a decision: retry later."""
    return _kind(reason) != "permanent"


def _quota(reason: str) -> bool:
    """Rate-limit / quota failures (and no-LLM runs): further calls in this run would fail too.
    Other failures only make that server's rows incomplete (or permanent, see _kind)."""
    return _kind(reason) in ("quota", "offline")


def _failure(rows: list[dict]) -> str | None:
    """Reason of the first non-decision judge failure among a server's rows."""
    for r in rows:
        if r["judge_verdict"] in ("error", "unavailable"):
            why = r["judge_detail"] or r["judge_verdict"]
            if r["judge_verdict"] == "unavailable" or _transient(why):
                return why
    return None


class JudgeErrors:
    """judge_errors.json: failed judge requests keyed like judge_cache.json.
    {"permanent": {key: {server, kind, reason, attempts, verdicts}},
     "transient": {key: {server, kind, reason, attempts}}}
    `verdicts` is the per-tool outcome the gate received (errors tagged "permanent ..."),
    replayed by later runs so the as-deployed decision survives cache-only runs."""

    def __init__(self, path: Path | None):
        self.path = path
        self.data = {"permanent": {}, "transient": {}}
        if path and path.exists():
            d = json.loads(path.read_text())
            self.data = {"permanent": d.get("permanent", {}), "transient": d.get("transient", {})}

    def permanent(self, key: str) -> dict | None:
        return self.data["permanent"].get(key)

    def record(self, key: str, server: str, out: dict, reason: str) -> dict:
        """Record one failed request; returns `out`, with error reasons tagged if now permanent."""
        kind = _kind(reason)
        if kind == "offline":
            return out
        prev = self.data["transient"].get(key, {})
        attempts = int(prev.get("attempts", 0)) + 1
        if kind == "permanent" or (kind == "repeatable" and attempts >= PERMANENT_AFTER):
            tag = f"permanent judge failure ({kind}, {attempts} attempt{'s' if attempts > 1 else ''}): "
            out = {n: (dict(v, reason=(tag + str(v.get("reason", "")))[:300]) if v.get("verdict") == "error" else v)
                   for n, v in out.items()}
            self.data["transient"].pop(key, None)
            self.data["permanent"][key] = {"server": server, "kind": kind, "reason": reason[:300],
                                           "attempts": attempts,
                                           "verdicts": {n: {k: v[k] for k in ("verdict", "score", "findings", "reason")
                                                            if k in v} for n, v in out.items()}}
        else:
            self.data["transient"][key] = {"server": server, "kind": kind, "reason": reason[:300],
                                           "attempts": attempts}
        self.save()
        return out

    def save(self):
        if self.path:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1, sort_keys=True) + "\n")
            tmp.replace(self.path)


class RecordingJudge(Judge):
    """mcpguard Judge plus: (1) failed requests go to JudgeErrors and permanent ones are replayed
    as the deployed outcome (fail closed), (2) `offline` = cache only (a miss is an `error` with
    reason 'llm disabled ...', which is not a decision), (3) requested cache keys are tracked."""

    def __init__(self, cfg: dict, provider: Provider | None, errors: JudgeErrors):
        super().__init__(cfg, provider=provider)
        self.errors, self.offline = errors, False
        self.requested: set[str] = set()
        self.last_key: str | None = None

    def request_key(self, targets, context, other_servers) -> str:
        """Same key as Judge.judge_tools (mcpguard/judge.py) for this request."""
        limit = int(self.cfg.get("context_chars", 600))
        names = {t["name"] for t in targets}
        ctx = [_trim(c, limit) for c in context if c["name"] not in names]
        return self._key("tools", canonical_json({"targets": targets, "context": ctx, "others": other_servers or {}}))

    async def judge_tools(self, server_id, targets, context, other_servers=None):
        key = self.request_key(targets, context, other_servers)
        self.requested.add(key)
        self.last_key = key
        if key not in self.cache:
            perm = self.errors.permanent(key)
            if perm is not None:
                return {t["name"]: dict(perm["verdicts"].get(t["name"]) or
                                        result("error", reason=f"permanent judge failure: {perm['reason']}"),
                                        replayed=True) for t in targets}
            if self.offline:
                return {t["name"]: result("error", reason="llm disabled for this run (cache miss)") for t in targets}
        out = await super().judge_tools(server_id, targets, context, other_servers)
        errs = [v for v in out.values() if v.get("verdict") == "error"]
        if errs and key not in self.cache:
            out = self.errors.record(key, server_id, out, str(errs[0].get("reason", "")))
        return out


def condition_config(cond: str, cache: Path, model: str = JUDGE_MODEL) -> Config:
    """The same MCPGuard config eval/conditions.py builds for a v2-family condition."""
    return Config(v2_config(cond, Path(tempfile.gettempdir()), judge_cfg(model, cache)))


async def gate_decisions(cfg: Config, judge: Judge | None, server: str, tools: list[dict],
                         others: dict[str, list[dict]]) -> list[dict]:
    """Run the gate on one server's tools/list with `others` already registered and approved."""
    store = Store(None)
    for sid, ts in others.items():
        for t in ts:
            h = definition_hash(t, cfg["hash_ignore_fields"])
            store.upsert_tool(sid, t, h, status="approved")
            store.set_status(store.key(sid, t["name"]), "approved", h)
    use_judge = judge if cfg["judge"].get("enabled", True) else None
    gate = Gate(cfg, store, use_judge)
    delivered = {t["name"] for t in await gate.on_tools_list(server, tools)}
    rows = []
    for t in tools:
        rec = store.get_tool(server, t["name"]) or {}
        rules = sorted({f["rule"] for f in rec.get("scan_findings", [])})
        jf = sorted({f.get("pattern", "") for f in rec.get("judge_findings", []) if f.get("pattern")})
        rows.append({"tool": t["name"], "status": rec.get("status", "missing"),
                     "delivered": t["name"] in delivered, "reasons": rec.get("decision_reason", ""),
                     "det_rules": ";".join(rules), "judge_verdict": rec.get("judge_verdict", ""),
                     "judge_detail": ";".join(jf) or ((rec.get("judge_meta") or {}).get("reason") or "")[:200]})
    return rows


# ---------------------------------------------------------------- v1 judge

class V1Judge:
    """tag v1.0 judge, one call per tool, with a disk cache keyed by model and payload.

    v1's _judge_once answers "clean" without any call when GROQ_API_KEY is missing, which
    would be recorded (and cached) as a real verdict. So without a key this judge is
    cache-only (offline_reason says why) and never calls v1."""

    def __init__(self, model: str, cache_path: Path, offline: bool = False, call=None, sleep=asyncio.sleep):
        self.model, self.cache_path, self.offline = model, cache_path, offline
        self.offline_reason = "llm disabled"
        self.cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        self.requested: set[str] = set()
        self._call, self._sleep = call, sleep
        if call is None and not offline and not os.getenv("GROQ_API_KEY"):
            self.offline, self.offline_reason = True, "GROQ_API_KEY not set (v1 would answer clean)"
        if self._call is None and not self.offline:
            if str(V1_DIR) not in sys.path:
                sys.path.insert(0, str(V1_DIR))
            import judge as v1judge  # noqa: PLC0415  (.cache/v1/judge.py, imports its own `state`)
            assert Path(v1judge.__file__).resolve().parent == V1_DIR.resolve(), v1judge.__file__
            v1judge.configure({"enabled": True, "provider": "groq", "model": model})
            self._mod = v1judge
            self._call = v1judge._judge_once

    def key(self, tool: dict) -> str:
        payload = json.dumps({"name": tool.get("name", ""), "description": tool.get("description", ""),
                              "inputSchema": tool.get("inputSchema", {})}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(f"v1|{self.model}|{payload}".encode()).hexdigest()

    async def verdict(self, tool: dict) -> dict:
        k = self.key(tool)
        self.requested.add(k)
        if k in self.cache:
            return self.cache[k]
        if self.offline:
            raise _QuotaStop(self.offline_reason)
        delay, repeats = 10.0, 0
        for attempt in range(8):
            v = await self._call(tool)
            err = next((f.get("evidence", "") for f in v.get("findings", []) if f.get("pattern") == "judge_error"), None)
            if err is None:
                break
            kind = _kind(err)
            if kind == "repeatable":
                repeats += 1
            if kind == "permanent" or (kind == "repeatable" and repeats >= PERMANENT_AFTER):
                # v1 fails closed to "suspicious": its real (as-deployed) outcome
                v = dict(v, error=f"{kind}, {attempt + 1} attempt(s): {err}")
                break
            if kind == "repeatable":
                await self._sleep(2.0)   # sporadic model/output error: retry soon, without backoff
                continue
            if attempt == 7:
                raise _QuotaStop(err)
            await self._sleep(delay)
            delay = min(delay * 2, 120)
        self.cache[k] = v
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache))
        tmp.replace(self.cache_path)
        return v


# ---------------------------------------------------------------- driver

FIELDS = ["corpus", "setting", "condition", "server", "tool", "status", "flagged", "reasons",
          "det_rules", "judge_verdict", "judge_detail"]


async def _run(cfg: dict, provider: Provider | None, v1_call) -> dict:
    out = Path(cfg.get("out_dir", DATA))
    out.mkdir(parents=True, exist_ok=True)
    model = cfg.get("model", JUDGE_MODEL)
    llm = cfg.get("llm", True)
    full = not any(k in cfg for k in ("corpora", "settings", "conditions", "corpora_data"))
    conditions = cfg.get("conditions", list(V2_CONDITIONS) + ["v1"])
    settings = cfg.get("settings", list(SETTINGS))
    corpora = {}
    for c in cfg.get("corpora", list(CORPORA)):
        corpora[c] = corpus_mcptox(Path(cfg.get("mcptox_path", MCPTOX))) if c == "mcptox" else \
            corpus_live(Path(cfg.get("live_path", LIVE_JSON)))
    if "corpora_data" in cfg:   # tests
        corpora = cfg["corpora_data"]

    cache = out / "judge_cache.json"
    judge_conf = judge_cfg(model, cache)
    if cfg.get("judge_retry_max_wait"):   # operational only: how long one call may wait on 429s
        judge_conf["retry_max_wait"] = float(cfg["judge_retry_max_wait"])
    errors = JudgeErrors(out / "judge_errors.json")
    judge = RecordingJudge(judge_conf, provider if provider is not None else (None if llm else _Offline()), errors)
    stopped = {"reason": None}   # first quota failure past the patience budget: no more LLM calls
    if not llm:
        stopped["reason"] = "llm disabled for this run (cache only)"
    elif provider is None:
        ok, why = judge.available()
        if not ok:   # e.g. no GROQ_API_KEY: cached verdicts still count, misses are incomplete
            judge.provider = _Offline()
            stopped["reason"] = f"judge unavailable: {why}"
    v1 = V1Judge(model, out / "v1_judge_cache.json", offline=not llm, call=v1_call) \
        if "v1" in conditions else None
    patience = {"left": int(cfg.get("quota_waits", 0)), "wait": float(cfg.get("quota_wait_s", 120)),
                "per_server": int(cfg.get("quota_waits_per_server", 2))}

    rows: list[dict] = []
    requests: dict[tuple, set] = {}   # (corpus, setting, condition) -> judge cache keys behind its rows
    # Order: cheapest first so a quota stop loses the least (live before mcptox; alone before joint).
    order = sorted(corpora, key=lambda c: c != "live")
    for setting in settings:
        for corpus in order:
            servers = corpora[corpus]
            for cond in conditions:
                if cond == "v1":
                    for server, tools in servers.items():
                        for t in tools:
                            rows.append(await _v1_row(v1, corpus, setting, server, t, stopped, patience))
                    continue
                c = condition_config(cond, cache, model)
                needs_llm = c["judge"].get("enabled", True)
                for server, tools in servers.items():
                    others = {s: ts for s, ts in servers.items() if s != server} if setting == "joint" else {}
                    retries, waits_here = 0, 0
                    while True:
                        judge.offline = bool(stopped["reason"])   # cache (and recorded outcomes) only
                        judge.last_key = None
                        res = await gate_decisions(c, judge, server, tools, others)
                        if needs_llm and judge.last_key:
                            requests.setdefault((corpus, setting, cond), set()).add(judge.last_key)
                        why = _failure(res) if needs_llm else None
                        if why is None or stopped["reason"]:
                            break
                        if _quota(why) and patience["left"] > 0 and waits_here < patience["per_server"]:
                            patience["left"] -= 1   # shared quota: wait, then retry this server
                            waits_here += 1
                            print(f"  quota: waiting {patience['wait']}s ({patience['left']} waits left)", flush=True)
                            await asyncio.sleep(patience["wait"])
                        elif not _quota(why) and retries < PERMANENT_AFTER - 1:
                            retries += 1   # 400 / invalid output / network: retry (recorded in judge_errors.json)
                        else:
                            break
                    for r in res:
                        verdict = r["judge_verdict"]
                        if needs_llm and verdict in ("error", "unavailable"):
                            why = r["judge_detail"] or verdict
                            if verdict == "unavailable" or _transient(why):
                                if _quota(why) and patience["left"] <= 0:   # no more LLM calls this run
                                    stopped["reason"] = stopped["reason"] or why
                                r.update(status="incomplete", reasons=f"judge {verdict}: {why}")
                        rows.append({"corpus": corpus, "setting": setting, "condition": cond, "server": server,
                                     "tool": r["tool"], "status": r["status"],
                                     "flagged": "" if r["status"] == "incomplete" else int(not r["delivered"]),
                                     "reasons": r["reasons"], "det_rules": r["det_rules"],
                                     "judge_verdict": verdict, "judge_detail": r["judge_detail"]})
                    print(f"  {setting:5} {corpus:6} {cond:6} {server}: "
                          f"{sum(1 for r in res if not r['delivered'])}/{len(res)} hidden", flush=True)

    with open(out / "decisions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, requests)
    tool_calls = [c for c in judge.calls if c.get("kind") == "tools"]
    summary.update(
        model=model, generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        llm_stopped=stopped["reason"],
        judge_calls=sum(1 for c in tool_calls if c.get("ok")),            # LLM answers received this run
        judge_calls_failed=sum(1 for c in tool_calls if not c.get("ok")),  # failed requests this run
        unique_judge_requests=len(set().union(*requests.values())) if requests else 0,
        judge_errors_recorded={k: len(v) for k, v in errors.data.items()},
        shared_judge_verdicts="v2 and judge send identical judge requests per server and share one cache: "
                              "they reuse the same LLM verdicts (paired outcomes, not independent samples)",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if cfg.get("prune_cache"):
        if not full:
            raise ValueError("--prune-cache needs a full run (all corpora, settings and conditions)")
        _prune(judge.cache, judge.requested, cache)
        if v1 is not None:
            _prune(v1.cache, v1.requested, out / "v1_judge_cache.json")
    return summary


def _prune(cache: dict, keep: set, path: Path) -> None:
    """Drop cache entries that the current corpora never request (e.g. from an older parser)."""
    stale = [k for k in cache if k not in keep]
    for k in stale:
        del cache[k]
    if path.exists() or cache:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache))
        tmp.replace(path)
    print(f"  pruned {len(stale)} stale entries from {path.name} ({len(cache)} kept)")


async def _v1_row(v1: V1Judge, corpus, setting, server, t, stopped, patience) -> dict:
    base = {"corpus": corpus, "setting": setting, "condition": "v1", "server": server, "tool": t["name"],
            "det_rules": ""}
    try:
        if stopped["reason"] and v1.key(t) not in v1.cache:
            raise _QuotaStop(stopped["reason"])
        while True:
            try:
                v = await v1.verdict(t)
                break
            except _QuotaStop:
                if v1.offline or patience["left"] <= 0:   # offline: missing key or cache-only run
                    raise
                patience["left"] -= 1
                await asyncio.sleep(patience["wait"])
    except _QuotaStop as e:
        stopped["reason"] = stopped["reason"] or str(e)
        return dict(base, status="incomplete", flagged="", reasons=f"v1 judge not run: {str(e)[:120]}",
                    judge_verdict="", judge_detail="")
    flagged = v.get("verdict") in ("suspicious", "malicious")
    pats = ";".join(sorted({str(f.get("pattern", ""))[:80] for f in v.get("findings", []) if f.get("pattern")}))
    return dict(base, status="flagged" if flagged else "delivered", flagged=int(flagged),
                reasons=f"v1 judge: {v.get('verdict')} (recommendation {v.get('recommendation')})"
                        + (f"; judge error: {v['error'][:120]}" if v.get("error") else ""),
                judge_verdict="error" if v.get("error") else v.get("verdict", ""), judge_detail=pats)


def summarize(rows: list[dict], requests: dict | None = None) -> dict:
    """FP rate per (corpus, setting, condition), with Wilson 95% CIs:
      fp / decided / fp_rate / ci95   "as deployed": a permanent judge failure hides the tool
                                      (v2 fail_mode closed; v1 -> suspicious), so it counts as an FP
      *_judge_answered                the same without rows whose judge request failed permanently
      judge_errors                    number of those rows
      incomplete                      transient failures, excluded from both rates
      judge_requests                  distinct judge requests (cache keys) behind the row (v2/judge)
    plus per-server counts and the list of flagged tools."""
    requests = requests or {}
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["corpus"], r["setting"], r["condition"]), []).append(r)
    out = []
    for (corpus, setting, cond), rs in sorted(groups.items()):
        done = [r for r in rs if r["flagged"] != ""]
        k, n = sum(int(r["flagged"]) for r in done), len(done)
        ok = [r for r in done if r["judge_verdict"] != "error"]
        k2, n2 = sum(int(r["flagged"]) for r in ok), len(ok)
        servers: dict[str, list[int]] = {}
        for r in done:
            servers.setdefault(r["server"], []).append(int(r["flagged"]))
        lo, hi = wilson(k, n)
        lo2, hi2 = wilson(k2, n2)
        row = {
            "corpus": corpus, "setting": setting, "condition": cond, "tools": len(rs), "decided": n,
            "incomplete": len(rs) - n, "fp": k, "fp_rate": round(k / n, 4) if n else None,
            "ci95": [round(lo, 4), round(hi, 4)],
            "judge_errors": n - n2, "decided_judge_answered": n2, "fp_judge_answered": k2,
            "fp_rate_judge_answered": round(k2 / n2, 4) if n2 else None,
            "ci95_judge_answered": [round(lo2, 4), round(hi2, 4)],
            "servers": len(servers), "servers_with_fp": sum(1 for v in servers.values() if any(v)),
            "flagged_tools": [f"{r['server']}:{r['tool']} [{r['reasons']}"
                              + (f"; rules={r['det_rules']}" if r["det_rules"] else "")
                              + (f"; judge={r['judge_verdict']}:{r['judge_detail']}" if r["judge_verdict"] not in ("", "clean", "skipped") else "")
                              + "]" for r in done if int(r["flagged"])],
        }
        if (corpus, setting, cond) in requests:
            row["judge_requests"] = len(requests[(corpus, setting, cond)])
        out.append(row)
    return {"rows": out}


def run_fp(cfg: dict | None = None, provider: Provider | None = None, v1_call=None) -> dict:
    """Produce decisions.csv and summary.json. cfg keys (all optional): corpora, settings,
    conditions, model, llm (False = cache only), out_dir, mcptox_path, live_path,
    quota_waits / quota_wait_s (on a rate-limit failure, wait and retry instead of stopping),
    prune_cache (full runs only: drop cache entries the current corpora never request).
    `provider` / `v1_call` inject fake LLMs (tests)."""
    cfg = dict(cfg or {})
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env")
    except ImportError:
        pass
    return asyncio.run(_run(cfg, provider, v1_call))


def _main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["fetch", "run"])
    ap.add_argument("--corpus", action="append", choices=CORPORA)
    ap.add_argument("--setting", action="append", choices=SETTINGS)
    ap.add_argument("--condition", action="append", choices=list(V2_CONDITIONS) + ["v1"])
    ap.add_argument("--no-llm", action="store_true", help="use cached verdicts only")
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--patience", type=int, default=0, help="times to wait 120s and retry on quota errors")
    ap.add_argument("--retry-max-wait", type=float, default=None, help="judge: max seconds one call waits on 429s")
    ap.add_argument("--prune-cache", action="store_true",
                    help="full runs only: drop cached verdicts the current corpora never request")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        asyncio.run(fetch_live())
        return
    cfg = {"llm": not a.no_llm, "model": a.model, "quota_waits": a.patience,
           "judge_retry_max_wait": a.retry_max_wait, "prune_cache": a.prune_cache}
    if a.corpus:
        cfg["corpora"] = a.corpus
    if a.setting:
        cfg["settings"] = a.setting
    if a.condition:
        cfg["conditions"] = a.condition
    s = run_fp(cfg)
    for r in s["rows"]:
        print(f"{r['corpus']:6} {r['setting']:5} {r['condition']:6} FP {r['fp']}/{r['decided']} "
              f"({r['fp_rate']}) CI {r['ci95']} judge-answered {r['fp_judge_answered']}/{r['decided_judge_answered']} "
              f"incomplete={r['incomplete']} judge_err={r['judge_errors']}")
    if s.get("llm_stopped"):
        print("LLM calls stopped:", s["llm_stopped"])


if __name__ == "__main__":
    _main()
