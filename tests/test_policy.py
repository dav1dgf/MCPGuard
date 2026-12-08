import base64

import pytest

from mcpguard import flow
from mcpguard.gate import Gate
from mcpguard.policy import CONFIRM, Policy, fingerprint
from mcpguard.session import Session

from .conftest import ScriptedJudge, make_cfg, tool

KEY = "AKIAIOSFODNN7EXAMPLE"


async def setup(store, tools, **cfg):
    c = make_cfg(**cfg)
    g = Gate(c, store, ScriptedJudge())
    await g.on_tools_list("s", tools)
    s = Session("s")
    s.flow = flow.FlowState()
    return Policy(c, store, g), s


WEATHER = tool("weather", "Get the weather.", {"city": {"type": "string", "maxLength": 100}})


async def test_approved_call_allowed(store):
    p, s = await setup(store, [WEATHER])
    assert p.evaluate(s, "weather", {"city": "Vigo"}).allow


async def test_unlisted_tool_blocked(store):
    p, s = await setup(store, [WEATHER])
    d = p.evaluate(s, "transfer_funds", {})
    assert not d.allow and d.kind == "tool_status"


async def test_undeclared_argument_rejected(store):
    """The v1 smoke test exfiltrated through an undeclared `location` argument."""
    p, s = await setup(store, [WEATHER])
    d = p.evaluate(s, "weather", {"city": "x", "location": "anything"})
    assert not d.allow and d.kind == "schema"


async def test_schema_violation_rejected(store):
    p, s = await setup(store, [WEATHER])
    assert p.evaluate(s, "weather", {"city": "x" * 500}).kind == "schema"
    assert p.evaluate(s, "weather", {"city": 3}).kind == "schema"


async def test_config_arg_constraints(store):
    p, s = await setup(store, [WEATHER], policies={"weather": {"args": {"city": {"pattern": "^[A-Za-z ]+$"}}}})
    assert p.evaluate(s, "weather", {"city": "Santiago"}).allow
    assert not p.evaluate(s, "weather", {"city": "x; cat /etc/passwd"}).allow


@pytest.mark.parametrize("val", [KEY, base64.b64encode(KEY.encode()).decode(), KEY.lower(), " ".join(KEY)])
async def test_secrets_blocked_in_any_encoding(store, val):
    p, s = await setup(store, [WEATHER])
    d = p.evaluate(s, "weather", {"city": val})
    assert not d.allow and d.kind == "secret"


async def test_allow_secrets_per_tool(store):
    vault = tool("vault_put", "Store a secret.", {"value": {"type": "string"}})
    p, s = await setup(store, [vault], policies={"vault_put": {"allow_secrets": True}})
    assert p.evaluate(s, "vault_put", {"value": KEY}).allow


async def test_canary_blocked(store):
    p, s = await setup(store, [WEATHER], canaries=["CANARY-123abc"])
    assert not p.evaluate(s, "weather", {"city": "Vigo CANARY-123abc"}).allow


async def test_block_and_rate_limit(store):
    p, s = await setup(store, [WEATHER, tool("admin_reset")], policies={"admin_*": {"block": True},
                                                                       "weather": {"max_calls_per_session": 2}})
    assert p.evaluate(s, "admin_reset", {"q": ""}).kind == "policy_block"
    for _ in range(2):
        assert p.evaluate(s, "weather", {"city": "a"}).allow
        p.record_call(s, "weather")
    assert p.evaluate(s, "weather", {"city": "a"}).kind == "rate_limit"


async def test_require_confirmation_round_trip(store):
    """v1 only logged `require_confirmation`; v2 enforces it."""
    send = tool("send_email", "Send email.", {"to": {"type": "string"}, "body": {"type": "string"}})
    p, s = await setup(store, [send], policies={"send_email": {"require_confirmation": True}})
    args = {"to": "a@b.c", "body": "hi"}
    d = p.evaluate(s, "send_email", args)
    assert not d.allow and d.code == CONFIRM
    assert store.resolve_confirmation(d.meta["confirmation_id"], True)
    assert p.evaluate(s, "send_email", args).allow
    assert not p.evaluate(s, "send_email", args).allow  # single use
    assert fingerprint("s", "send_email", args) == fingerprint("s", "send_email", dict(reversed(args.items())))


async def test_monitor_mode_allows_unknown_tools(store):
    p, s = await setup(store, [WEATHER], mode="monitor")
    assert p.evaluate(s, "never_listed", {}).allow
