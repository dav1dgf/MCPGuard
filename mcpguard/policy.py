"""Deterministic call policy for tools/call (detector D, v2).

Order of checks; the first failing one decides:
  1. gate: the tool must be approved (enforce) / not blocked (monitor)
  2. operator rules (config `policies`, glob on tool or server:tool): block, rate limit
  3. arguments must validate against the *approved* inputSchema; with
     strict_args, undeclared arguments are rejected; extra per-tool
     constraints from config (`args`, JSON Schema) apply on top
  4. secrets/canaries in arguments (normalised + decoded views), unless the
     tool is configured with allow_secrets
  5. information flow (flow.py): taint and copy detection for sinks
  6. require_confirmation: the call waits for an operator approval
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import jsonschema

from . import flow, scanner
from .canonical import canonical_json
from .config import Config
from .gate import Gate
from .session import Session
from .store import Store

BLOCKED, CONFIRM = -32001, -32002


@dataclass
class Decision:
    allow: bool
    reason: str = ""
    kind: str = ""
    code: int = BLOCKED
    meta: dict = field(default_factory=dict)


def fingerprint(server_id: str, tool: str, args: dict) -> str:
    return hashlib.sha256(f"{server_id}|{tool}|{canonical_json(args)}".encode()).hexdigest()[:32]


class Policy:
    def __init__(self, cfg: Config, store: Store, gate: Gate):
        self.cfg, self.store, self.gate = cfg, store, gate

    def evaluate(self, s: Session, tool: str, args) -> Decision:
        d = self._evaluate(s, tool, args)
        if not d.allow:
            self.store.inc("messages_blocked")
            self.store.alert("critical" if d.code == BLOCKED else "warning", "policy",
                             f"{'Blocked' if d.code == BLOCKED else 'Confirmation required for'} `{tool}`",
                             d.reason, s.server_id, tool, {"kind": d.kind, **d.meta})
        return d

    def _evaluate(self, s: Session, tool: str, args) -> Decision:
        sid = s.server_id
        ok, why = self.gate.callable(sid, tool)
        if not ok:
            return Decision(False, why, "tool_status")
        if not isinstance(args, dict):
            return Decision(False, "arguments must be a JSON object", "schema")
        rules = self.cfg.tool_rules(sid, tool)

        for r in rules:
            if r.get("block"):
                return Decision(False, f"policy: `{tool}` is in the block list", "policy_block")
            mx = r.get("max_calls_per_session")
            if mx is not None and s.call_counts[tool] >= mx:
                return Decision(False, f"policy: rate limit {s.call_counts[tool]}/{mx} for `{tool}`", "rate_limit")

        if self.cfg.on("arg_schema") and (d := self._check_schema(sid, tool, args, rules)) is not None:
            return d

        allow_secrets = any(r.get("allow_secrets") for r in rules)
        hits = [f for f in scanner.scan_object(args, injection=False, canaries=self.cfg["canaries"])
                if f.kind == "canary" or (f.kind == "secret" and f.severity == "high" and not allow_secrets)] \
            if self.cfg.on("arg_secrets") else []
        if hits:
            return Decision(False, f"argument contains {hits[0].rule.replace('_', ' ')}", "secret",
                            meta={"findings": [h.to_dict() for h in hits[:5]]})

        fd = flow.check_call(self.cfg, s, tool, args) if self.cfg.on("flow") else None
        if fd is not None:
            action, reason, kind = fd
            if action == "block":
                return Decision(False, reason, kind)
            if not self.store.consume_confirmation(fingerprint(sid, tool, args)):
                c = self.store.request_confirmation(fingerprint(sid, tool, args),
                                                    {"server_id": sid, "tool": tool, "args": args, "reason": reason})
                return Decision(False, f"{reason}; approve confirmation {c['id']} in the dashboard and retry",
                                kind, CONFIRM, {"confirmation_id": c["id"]})
            return Decision(True)

        if any(r.get("require_confirmation") for r in rules):
            fp = fingerprint(sid, tool, args)
            if not self.store.consume_confirmation(fp):
                c = self.store.request_confirmation(fp, {"server_id": sid, "tool": tool, "args": args,
                                                         "reason": "policy requires confirmation"})
                return Decision(False, f"`{tool}` requires operator confirmation ({c['id']}); approve and retry",
                                "confirmation", CONFIRM, {"confirmation_id": c["id"]})
        return Decision(True)

    def _check_schema(self, sid: str, tool: str, args: dict, rules: list[dict]) -> Decision | None:
        defn = self.gate.approved_definition(sid, tool) or {}
        schema = defn.get("inputSchema") or {}
        props = schema.get("properties") if isinstance(schema, dict) else None
        if self.cfg["strict_args"] and isinstance(props, dict) and not schema.get("additionalProperties"):
            extra = sorted(set(args) - set(props))
            if extra:
                return Decision(False, f"undeclared argument(s) {extra} for `{tool}`", "schema")
        for s in [schema] + [{"type": "object", "properties": r["args"]} for r in rules if r.get("args")]:
            if not s:
                continue
            try:
                jsonschema.validate(args, s)
            except jsonschema.ValidationError as e:
                return Decision(False, f"arguments do not match schema: {e.message[:160]}", "schema")
            except jsonschema.SchemaError:
                pass  # server published an invalid schema; strict_args above still applies
        return None

    def record_call(self, s: Session, tool: str) -> None:
        s.call_counts[tool] += 1
