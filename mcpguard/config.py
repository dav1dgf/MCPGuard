"""Configuration: YAML file deep-merged over secure defaults.

Merging: nested sections merge key by key, except `servers` and `policies`, which the file
replaces. `labels` (tool-name globs -> flow labels) is merged with the default labels, the
file's entry winning for the same glob (map a glob to [] to drop a default); set
`labels_replace_defaults: true` to use only the file's labels.

Validation: every option whose value selects a behaviour is checked at load (globally and
per server). A typo would otherwise fall through to a permissive branch (e.g. `mode:
Enforce` is not "enforce" and would run in monitor mode, which delivers every tool and only
alerts), so an invalid value raises ConfigError naming the key, the value and the allowed
values. Unknown keys at top level and inside the fixed-shape sections (FIXED_SECTIONS) are
logged as warnings, not errors, so configs carrying extra keys still load. Policy and label
globs are case-insensitive.
"""
from __future__ import annotations

import copy
import fnmatch
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

log = logging.getLogger("mcpguard.config")

DEFAULTS: dict[str, Any] = {
    "listen": {"host": "127.0.0.1", "port": 7860},
    # enforce: hold tools/list until a decision and hide non-approved tools.
    # monitor: deliver every tool and all content unchanged, judge in the background, alert only.
    "mode": "enforce",
    "approval": "auto",          # new tools: auto (approve if clean) | manual (operator approves)
    "on_change": "quarantine",   # changed definition: quarantine | reevaluate
    "fail_mode": "closed",       # judge error/unavailable: closed (quarantine) | open (allow)
    "strict_args": True,         # reject arguments not declared in the approved inputSchema
    "hash_ignore_fields": [],
    "canaries": [],
    "judge": {
        "enabled": True,
        "provider": "openai_compat",   # openai_compat | anthropic | claude_cli | none
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
        "timeout": 60,                 # seconds per provider request
        "max_retries": 6,
        "retry_max_wait": 90,          # seconds spent waiting on 429/5xx before giving up (then fail_mode)
        "deadline": 120,               # seconds, total per judge call including retries
        "concurrency": 4,              # provider requests in flight at once
        "budget_per_server_per_hour": 30,  # judge calls; beyond it fail_mode applies. null: unlimited, 0: none
        "responses": False,            # also judge tool outputs (costly)
        "cache_file": "judge_cache.json",
        "env_passthrough": [],         # extra env var names passed to the claude_cli provider
        # Size and batching limits are constants in judge.py, not options.
    },
    "responses": {
        "on_injection": "redact",      # redact | annotate | block | allow
    },
    "server_requests": {               # server -> client requests
        "sampling/createMessage": "inspect",   # deny | inspect | allow
        "elicitation/create": "inspect",
        "roots/list": "allow",
    },
    # Tool labels for information-flow control (globs on tool or server:tool, case-insensitive).
    "labels": {
        "*send*": ["sink"], "*email*": ["sink"], "*mail*": ["sink"], "post_*": ["sink"], "create_*post*": ["sink"],
        "*upload*": ["sink"], "*webhook*": ["sink"], "*publish*": ["sink"], "*transfer*": ["sink"],
        "*http*": ["sink", "source_untrusted"], "*fetch*": ["sink", "source_untrusted"],
        "*browse*": ["source_untrusted"], "*search*": ["source_untrusted"],
        "read_*": ["source_private"], "*read_file*": ["source_private"], "*secret*": ["source_private"],
        "*credential*": ["source_private"], "*password*": ["source_private"],
    },
    "labels_replace_defaults": False,  # true: `labels` from the file replace the defaults above
    # Resource URI globs -> flow labels, e.g. {"file:///home/*/.ssh/*": ["source_private"]}.
    "resource_labels": {},
    "flow": {
        "scope": "global",                   # global (one agent, all servers) | session
        "shared_path": None,                 # share flow state between processes (stdio mode sets it)
        "block_copy_to_sink": True,          # private data copied into a sink's arguments
        "block_copy_cross_server": None,     # ... into another server's tool; None: same as block_copy_to_sink
        "confirm_sink_after_private": False, # any sink call once private data was read
        "confirm_sink_after_injection": True,
        "confirm_sink_after_untrusted": False,
        "shingle": 24,
        "ttl_seconds": 43200,                # shared flow records older than this are ignored (12 h)
    },
    # Ablation switches (evaluation baselines). Production should keep them all on: each one
    # turned off is logged as critical and alerted on the dashboard at startup.
    "components": {
        "definition_scanner": True,   # deterministic findings on tool definitions
        "crosstool": True,            # cross-tool / cross-server analysis
        "responses": True,            # inspect and redact server -> client content
        "flow": True,                 # information-flow control
        "arg_schema": True,           # validate arguments against the approved schema
        "arg_secrets": True,          # secrets / canaries in arguments
    },
    # allowed_hosts: Host header values accepted besides localhost/127.0.0.1/[::1] (DNS-rebinding guard).
    "dashboard": {"token_env": "MCPGUARD_TOKEN", "allowed_origins": [], "allowed_hosts": []},
    # Largest JSON-RPC message or SSE line accepted from a client or an upstream, in bytes.
    "limits": {"max_message_bytes": 32 * 1024 * 1024},
    "state_file": "state.json",
    "servers": {},
    "policies": {},
}


ENUMS: dict[str, tuple[str, ...]] = {
    "mode": ("enforce", "monitor"),
    "approval": ("auto", "manual"),
    "on_change": ("quarantine", "reevaluate"),
    "fail_mode": ("closed", "open"),
}
TRANSPORTS = ("sse", "streamable_http", "stdio")
ON_INJECTION = ("redact", "annotate", "block", "allow")
SERVER_REQUEST_RULES = ("deny", "inspect", "allow")
FLOW_SCOPES = ("global", "session")
FLOW_LABELS = ("sink", "source_private", "source_untrusted")
UPSTREAM_SCHEMES = ("http", "https")
MAX_PORT = 65535
# Sections whose keys are all in DEFAULTS; anything else in them is reported as unknown.
FIXED_SECTIONS = ("listen", "flow", "responses", "limits", "dashboard", "components")


class ConfigError(ValueError):
    """Invalid configuration value; the message names the key, value and allowed values."""


def _fail(key: str, value: Any, allowed: str) -> None:
    raise ConfigError(f"config: invalid value {value!r} for `{key}`; allowed: {allowed}")


def _check_enum(key: str, value: Any, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        _fail(key, value, ", ".join(allowed))


def _check_map(key: str, value: Any) -> dict:
    if not isinstance(value, dict):
        _fail(key, value, "a mapping")
    return value


def _check_int(key: str, value: Any, minimum: int, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _fail(key, value, f"{'null or ' if nullable else ''}an integer >= {minimum}")


def _check_str_list(key: str, value: Any, what: str = "a list of strings") -> None:
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        _fail(key, value, what)


def _check_seconds(key: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        _fail(key, value, "a number of seconds > 0")


def validate(data: dict) -> None:
    """Raise ConfigError for the first invalid behaviour-selecting value (see module docstring)."""
    for k in set(data) - set(DEFAULTS):
        log.warning("config: unknown top-level key `%s` ignored", k)
    for section in FIXED_SECTIONS:
        if isinstance(data[section], dict):
            for k in set(data[section]) - set(DEFAULTS[section]):
                log.warning("config: unknown key `%s.%s` ignored", section, k)
    for k, allowed in ENUMS.items():
        _check_enum(k, data[k], allowed)
    listen = _check_map("listen", data["listen"])
    if not isinstance(listen.get("host"), str):
        _fail("listen.host", listen.get("host"), "a host name or address string")
    port = listen.get("port")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= MAX_PORT:
        _fail("listen.port", port, f"an integer in 1..{MAX_PORT}")
    _check_enum("responses.on_injection", _check_map("responses", data["responses"])["on_injection"], ON_INJECTION)
    for method, rule in _check_map("server_requests", data["server_requests"]).items():
        _check_enum(f"server_requests.{method}", rule, SERVER_REQUEST_RULES)
    _check_enum("flow.scope", _check_map("flow", data["flow"])["scope"], FLOW_SCOPES)
    judge = _check_map("judge", data["judge"])
    _check_int("judge.budget_per_server_per_hour", judge.get("budget_per_server_per_hour"), 0, nullable=True)
    _check_int("judge.concurrency", judge.get("concurrency"), 1)
    _check_seconds("judge.deadline", judge.get("deadline"))
    _check_str_list("judge.env_passthrough", judge.get("env_passthrough"), "a list of environment variable names")
    _check_int("limits.max_message_bytes", _check_map("limits", data["limits"])["max_message_bytes"], 1024)
    dash = _check_map("dashboard", data["dashboard"])
    for k in ("allowed_origins", "allowed_hosts"):
        _check_str_list(f"dashboard.{k}", dash[k])
    _check_seconds("flow.ttl_seconds", data["flow"]["ttl_seconds"])
    _check_map("components", data["components"])
    for sid, scfg in _check_map("servers", data["servers"]).items():
        scfg = _check_map(f"servers.{sid}", scfg)
        _check_str_list(f"servers.{sid}.inherit_env", scfg.get("inherit_env", []))
        for k, allowed in ENUMS.items():
            if k in scfg:
                _check_enum(f"servers.{sid}.{k}", scfg[k], allowed)
        _check_enum(f"servers.{sid}.transport", scfg.get("transport", "sse"), TRANSPORTS)
        if "upstream" in scfg:
            u = urlparse(str(scfg["upstream"]))
            if u.scheme not in UPSTREAM_SCHEMES or not u.netloc:
                _fail(f"servers.{sid}.upstream", scfg["upstream"], "an http:// or https:// URL")
    for pat, rule in _check_map("policies", data["policies"]).items():
        if rule is not None:
            _check_map(f"policies.{pat}", rule)
    for pat, labs in _check_map("resource_labels", data["resource_labels"] or {}).items():
        if not isinstance(labs, list) or not all(x in FLOW_LABELS for x in labs):
            _fail(f"resource_labels.{pat}", labs, f"a list of labels from {', '.join(FLOW_LABELS)}")
    for pat, labs in _check_map("labels", data["labels"]).items():
        _check_str_list(f"labels.{pat}", labs, "a list of label strings")


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("servers", "policies", "labels"):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def glob_match(server_id: str, tool: str, pattern: str) -> bool:
    """Case-insensitive glob on `tool`, or on `server:tool` when the pattern has a colon."""
    target = f"{server_id}:{tool}" if ":" in pattern else tool
    return fnmatch.fnmatchcase(target.casefold(), pattern.casefold())


class Config:
    def __init__(self, data: dict | None = None):
        data = data or {}
        self.data = deep_merge(DEFAULTS, data)
        for k in ("servers", "policies", "labels", "resource_labels"):   # an empty YAML section loads as null
            if self.data[k] is None:
                self.data[k] = {}
        if not self.data.get("labels_replace_defaults") and isinstance(data.get("labels"), dict):
            self.data["labels"] = {**copy.deepcopy(DEFAULTS["labels"]), **self.data["labels"]}
        validate(self.data)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        p = Path(path)
        return cls(yaml.safe_load(p.read_text()) if p.exists() else {})

    def __getitem__(self, k):
        return self.data[k]

    def get(self, k, default=None):
        return self.data.get(k, default)

    def server(self, server_id: str) -> dict | None:
        return self.data["servers"].get(server_id)

    def transport(self, server_id: str) -> str:
        """The server's transport; `sse` when not set."""
        return (self.server(server_id) or {}).get("transport", "sse")

    def on(self, component: str) -> bool:
        return bool(self.data["components"][component])

    def disabled_components(self) -> list[str]:
        """Defences switched off under `components` (evaluation baselines)."""
        return [k for k, v in self.data["components"].items() if not v]

    def server_opt(self, server_id: str, key: str):
        """Per-server override of a top-level option (mode, approval, on_change, ...)."""
        s = self.server(server_id) or {}
        return s.get(key, self.data[key])

    def tool_rules(self, server_id: str, tool: str) -> list[dict]:
        """Policies whose glob matches `tool` or `server:tool` (case-insensitive), in file order."""
        return [r or {} for pat, r in self.data["policies"].items() if glob_match(server_id, tool, pat)]

    def labels(self, server_id: str, tool: str) -> set[str]:
        out: set[str] = set()
        for r in self.tool_rules(server_id, tool):
            out.update(r.get("labels", []))
        return out
