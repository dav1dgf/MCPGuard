"""Deterministic call policy for tools/call.

Order of checks; the first failing one decides:
  1. gate: the tool must be approved (enforce) / not blocked or quarantined (monitor)
  2. arguments are a JSON object and bounded (depth, bytes, array length)
  3. operator rules (config `policies`, glob on tool or server:tool): block, rate limit
  4. arguments must validate against the *approved* inputSchema; with strict_args,
     undeclared arguments are rejected; extra per-tool constraints from config
     (`args`, JSON Schema) apply on top
  5. secrets/canaries in arguments (normalised + decoded views); secrets are allowed
     for a tool configured with allow_secrets, canaries never
  6. information flow (flow.py): copy detection blocks, taint asks for confirmation
  7. require_confirmation: the call waits for an operator approval (a flow
     confirmation of step 6 stands for it)
"""
from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import dataclass, field
from typing import Callable

import jsonschema
import referencing
import referencing.jsonschema
from referencing.exceptions import Unresolvable  # installed with jsonschema >= 4.18

from . import flow, scanner
from .canonical import MAX_DEPTH, iter_containers, too_deep
from .config import Config
from .gate import Gate
from .session import Session
from .store import Store

BLOCKED, CONFIRM = -32001, -32002
SERVER_VALIDATOR_CACHE = 256  # compiled server-schema validators (check_schema is costly per call)


@dataclass
class Decision:
    allow: bool
    reason: str = ""
    kind: str = ""
    code: int = BLOCKED
    meta: dict = field(default_factory=dict)


# Arguments are bounded before any schema or scanner work: both are at least linear in the
# input and some keywords (enum/const on large objects) are worse.
MAX_ARG_BYTES = 1 << 20   # 1 MiB of JSON: far above real tool inputs (use a file/resource for more)
MAX_ARRAY_LEN = 10_000    # elements per array: bounds per-element schema work


def _exact_json(args) -> bytes:
    """Byte-exact serialisation of arguments (key order is the only freedom)."""
    return json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8", "surrogatepass")


def fingerprint(server_id: str, tool: str, args: dict) -> str:
    """Identity of a call for operator confirmation. Exact: an approval never covers arguments
    that differ in whitespace, Unicode form or null-valued keys."""
    h = hashlib.sha256(f"{server_id}|{tool}|".encode("utf-8", "surrogatepass") + _exact_json(args))
    return h.hexdigest()[:32]


def _longest_array(obj) -> int:
    return max((len(o) for o, _, _ in iter_containers(obj, paths=False) if isinstance(o, list)), default=0)


# ---------------------------------------------------------------- server schemas
# A server's inputSchema is attacker-controlled. Validating against it must not run the
# server's regular expressions (Python's engine backtracks: one catastrophic pattern stalls
# the event loop) nor quadratic keywords. Instead of rewriting the schema, the validator
# class itself is changed, so no path through the schema ($ref, unknown keywords, draft-07
# `dependencies`, ...) can reach a regex:
#   pattern, patternProperties, uniqueItems   no-ops (only loosen the server's own constraints)
#   additionalProperties, unevaluatedProperties
#                                             names matched only by patternProperties count as
#                                             additional (stricter); unevaluatedProperties only
#                                             counts the schema's own `properties` (stricter)
# jsonschema picks the validator class of a subschema from its `$schema` and always adds the
# official metaschemas to the resolver; both would bring the stock (regex-running) classes
# back. So nested `$schema` keys are removed and references resolve inside the server's
# document only (a reference to anything else is unresolvable: the call is denied).

def _no_op(validator, value, instance, schema):
    return None


def _not_listed(validator, value, instance, schema):
    """additionalProperties / unevaluatedProperties against `properties` only."""
    if not validator.is_type(instance, "object"):
        return
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    extras = [k for k in instance if k not in props]
    if isinstance(value, dict):
        for k in extras:
            yield from validator.descend(instance[k], value, path=k)
    elif value is False and extras:
        yield jsonschema.ValidationError(f"undeclared properties are not allowed {sorted(extras)[:5]!r}")


_SAFE_OVERRIDES = {"pattern": _no_op, "patternProperties": _no_op, "uniqueItems": _no_op,
                   "additionalProperties": _not_listed, "unevaluatedProperties": _not_listed}


@functools.lru_cache(maxsize=None)
def _safe_class(base: type) -> type:
    overrides = {k: f for k, f in _SAFE_OVERRIDES.items() if k in base.VALIDATORS}
    return jsonschema.validators.extend(base, overrides)


def _without_nested_dialects(schema, root: bool = True):
    if isinstance(schema, dict):
        return {k: _without_nested_dialects(v, False) for k, v in schema.items() if root or k != "$schema"}
    if isinstance(schema, list):
        return [_without_nested_dialects(v, False) for v in schema]
    return schema


@functools.lru_cache(maxsize=SERVER_VALIDATOR_CACHE)
def _server_validator(schema_json: str):
    """A validator for a server schema (see above). Raises SchemaError for an invalid schema."""
    schema = _without_nested_dialects(json.loads(schema_json))
    base = jsonschema.validators.validator_for(schema, default=jsonschema.Draft202012Validator)
    base.check_schema(schema)
    spec = referencing.jsonschema.specification_with(base.META_SCHEMA.get("$schema", ""),
                                                     default=referencing.jsonschema.DRAFT202012)
    resolver = referencing.Registry().resolver_with_root(spec.create_resource(schema))
    return _safe_class(base)(schema, _resolver=resolver)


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
        ok, why = self.gate.call_allowed(sid, tool)
        if not ok:
            return Decision(False, why, "tool_status")
        if not isinstance(args, dict):
            return Decision(False, "arguments must be a JSON object", "schema")
        if (d := self._check_size(args)) is not None:
            return d
        rules = self.cfg.tool_rules(sid, tool)

        for r in rules:
            if r.get("block"):
                return Decision(False, f"policy: `{tool}` is in the block list", "policy_block")
            mx = r.get("max_calls_per_session")
            if mx is not None and s.call_counts[tool] >= mx:
                return Decision(False, f"policy: rate limit {s.call_counts[tool]}/{mx} for `{tool}`", "rate_limit")

        if self.cfg.on("arg_schema") and (d := self._check_schema(sid, tool, args, rules)) is not None:
            return d

        if self.cfg.on("arg_secrets"):
            allow_secrets = any(r.get("allow_secrets") for r in rules)
            hits = [f for f in scanner.scan_object(args, injection=False, canaries=self.cfg["canaries"])
                    if f.kind == "canary" or (f.kind == "secret" and f.severity == "high" and not allow_secrets)]
            if hits:
                return Decision(False, f"argument contains {hits[0].rule.replace('_', ' ')}", "secret",
                                meta={"findings": [h.to_dict() for h in hits[:5]]})

        fd = flow.check_call(self.cfg, s, tool, args) if self.cfg.on("flow") else None
        if fd is not None:
            # A flow confirmation shows the operator this exact call and why it is risky, so it
            # also stands for a `require_confirmation` rule: asking twice for the same call
            # would add no information. Blocks above (rules, schema, secrets) still apply.
            action, reason, kind = fd
            if action == "block":
                return Decision(False, reason, kind)
            return self._confirm(sid, tool, args, reason, kind,
                                 lambda cid: f"{reason}; approve confirmation {cid} in the dashboard and retry")

        if any(r.get("require_confirmation") for r in rules):
            return self._confirm(sid, tool, args, "policy requires confirmation", "confirmation",
                                 lambda cid: f"`{tool}` requires operator confirmation ({cid}); approve and retry")
        return Decision(True)

    def _confirm(self, sid: str, tool: str, args: dict, reason: str, kind: str,
                 message: Callable[[str], str]) -> Decision:
        """Allow if the operator approved this exact call (an approval is used once); otherwise
        request a confirmation and deny with `message(confirmation id)`."""
        fp = fingerprint(sid, tool, args)
        if self.store.consume_confirmation(fp):
            return Decision(True)
        c = self.store.request_confirmation(fp, {"server_id": sid, "tool": tool, "args": args, "reason": reason})
        return Decision(False, message(c["id"]), kind, CONFIRM, {"confirmation_id": c["id"]})

    @staticmethod
    def _check_size(args: dict) -> Decision | None:
        """Bound the cost of everything after this point (fail closed on oversized input)."""
        if too_deep(args):
            return Decision(False, f"arguments nested deeper than {MAX_DEPTH} levels", "too_deep")
        if len(_exact_json(args)) > MAX_ARG_BYTES:
            return Decision(False, f"arguments larger than {MAX_ARG_BYTES} bytes", "size")
        if _longest_array(args) > MAX_ARRAY_LEN:
            return Decision(False, f"an argument array has more than {MAX_ARRAY_LEN} elements", "size")
        return None

    def _check_schema(self, sid: str, tool: str, args: dict, rules: list[dict]) -> Decision | None:
        """Arguments against the approved inputSchema, then the operator's `args` rules.

        strict_args rejects top-level arguments the schema does not declare in `properties`
        (a missing `properties` declares none), unless `additionalProperties` is true or a
        schema (then extras are validated against it). Nested objects follow their own
        schema's `additionalProperties`. Any failure to evaluate the server schema denies."""
        defn = self.gate.stored_definition(sid, tool) or {}
        schema = defn.get("inputSchema") or {}
        if not isinstance(schema, dict):
            return Decision(False, f"approved inputSchema of `{tool}` is not an object", "schema")
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        extra_ok = schema.get("additionalProperties")
        if self.cfg["strict_args"] and extra_ok is not True and not isinstance(extra_ok, dict):
            extra = sorted(set(args) - set(props))
            if extra:
                return Decision(False, f"undeclared argument(s) {extra[:10]} for `{tool}`", "schema")
        try:
            if schema:
                v = _server_validator(json.dumps(schema, sort_keys=True))
                err = jsonschema.exceptions.best_match(v.iter_errors(args))
                if err is not None:
                    return Decision(False, f"arguments do not match schema: {err.message[:160]}", "schema")
            for r in rules:  # the operator's own constraints: trusted, standard validator
                if r.get("args"):
                    jsonschema.validate(args, {"type": "object", "properties": r["args"]})
        except jsonschema.ValidationError as e:
            return Decision(False, f"arguments do not match schema: {e.message[:160]}", "schema")
        except (jsonschema.SchemaError, RecursionError, Unresolvable, TypeError, ValueError) as e:
            return Decision(False, f"a schema of `{tool}` cannot be evaluated ({type(e).__name__}); "
                                   f"call denied", "schema")
        return None

    def record_call(self, s: Session, tool: str) -> None:
        s.call_counts[tool] += 1
