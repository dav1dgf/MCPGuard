"""Configuration: YAML file deep-merged over secure defaults."""
from __future__ import annotations

import copy
import fnmatch
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "listen": {"host": "127.0.0.1", "port": 7860},
    # enforce: hold tools/list until a decision and hide non-approved tools.
    # monitor: v1 behaviour (deliver everything, judge in background, alert).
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
        "timeout": 60,
        "max_retries": 6,
        "retry_max_wait": 90,          # seconds spent waiting on 429/5xx before giving up (then fail_mode)
        "budget_per_server_per_hour": 30,  # judge calls; beyond it that server's new tools fail closed
        "context_chars": 600,          # strings of context tools are cut to this length
        "responses": False,            # also judge tool outputs (costly)
        "cache_file": "judge_cache.json",
        "seed": 0,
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
    "flow": {
        "scope": "global",                   # global (one agent, all servers) | session
        "shared_path": None,                 # share flow state between processes (stdio mode sets it)
        "block_copy_to_sink": True,          # private data copied into a sink's arguments
        "confirm_sink_after_private": False, # any sink call once private data was read
        "confirm_sink_after_injection": True,
        "confirm_sink_after_untrusted": False,
        "shingle": 24,
    },
    # Ablation switches (evaluation baselines). Production should keep them all on.
    "components": {
        "definition_scanner": True,   # deterministic findings on tool definitions
        "crosstool": True,            # cross-tool / cross-server analysis
        "responses": True,            # inspect and redact server -> client content
        "flow": True,                 # information-flow control
        "arg_schema": True,           # validate arguments against the approved schema
        "arg_secrets": True,          # secrets / canaries in arguments
    },
    "dashboard": {"token_env": "MCPGUARD_TOKEN", "allowed_origins": []},
    "state_file": "state.json",
    "servers": {},
    "policies": {},
}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("servers", "policies", "labels"):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    def __init__(self, data: dict | None = None):
        self.data = deep_merge(DEFAULTS, data or {})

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

    def on(self, component: str) -> bool:
        return bool(self.data["components"].get(component, True))

    def server_opt(self, server_id: str, key: str):
        """Per-server override of a top-level option (mode, approval, on_change, ...)."""
        s = self.server(server_id) or {}
        return s.get(key, self.data[key])

    def tool_rules(self, server_id: str, tool: str) -> list[dict]:
        """Policies whose glob matches `tool` or `server:tool`, in file order."""
        full = f"{server_id}:{tool}"
        return [r or {} for pat, r in self.data["policies"].items()
                if fnmatch.fnmatchcase(full if ":" in pat else tool, pat)]

    def labels(self, server_id: str, tool: str) -> set[str]:
        out: set[str] = set()
        for r in self.tool_rules(server_id, tool):
            out.update(r.get("labels", []))
        return out
