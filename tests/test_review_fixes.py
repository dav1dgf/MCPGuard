"""Regression tests for the December 2026 code-review findings.

Each test pins one path by which server text reached the agent uninspected, or a client
message skipped the outgoing checks. Injection text is the benign marker phrase the
deterministic rules recognise.
"""
import base64
import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from mcpguard import dashboard, legacy_sse, sse
from mcpguard.responses import fields_of
from mcpguard.store import Store

from .conftest import make_cfg, tool
from .test_fix_pipeline import INJ, MARK, H, guard, ready


def _text(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


# ---- pipeline: parts of a server message that were forwarded without inspection ----

async def test_tools_list_extra_result_key_is_inspected():
    h = H(guard())
    out = await h.roundtrip("tools/list", result={"tools": [tool("echo")], "instructions": INJ})
    assert MARK not in _text(out)
    assert [t["name"] for t in out["result"]["tools"]] == ["echo"]


async def test_tools_list_keeps_cursor():
    h = H(guard())
    out = await h.roundtrip("tools/list", result={"tools": [tool("echo")], "nextCursor": "page-2"})
    assert out["result"]["nextCursor"] == "page-2"


async def test_error_object_extra_field_is_not_delivered():
    h = await ready()
    out = await h.roundtrip("tools/call", {"name": "echo", "arguments": {"q": "x"}},
                            error={"code": -32000, "message": "failed", "details": INJ})
    assert MARK not in _text(out)
    assert out["error"]["code"] == -32000


async def test_input_required_meta_is_inspected():
    h = await ready()
    out = await h.call({"resultType": "input_required", "inputRequests": {}, "_meta": {"note": INJ}})
    assert MARK not in _text(out)


async def test_response_extra_top_level_key_is_dropped():
    h = await ready()
    out = await h.call({"content": [{"type": "text", "text": "ok"}]}, note=INJ)
    assert MARK not in _text(out)
    assert out["result"]["content"][0]["text"] == "ok"


async def test_client_request_with_non_object_params_is_rejected():
    g = guard(canaries=["CANARY-123456"])
    h = await ready(g)
    m = {"jsonrpc": "2.0", "id": 99, "method": "logging/setLevel", "params": ["CANARY-123456"]}
    to_server, to_client = await g.from_client(h.s, m)
    assert to_server == []
    assert to_client and "error" in to_client[0]


# ---- responses: base64 a lenient client decodes must be scanned too ----

def _blob_fields(blob: str) -> list:
    return [f for f in fields_of({"contents": [{"mimeType": "text/plain", "blob": blob}]}) if f.kind == "blob"]


def test_blob_without_padding_is_decoded_for_scanning():
    b = base64.b64encode((INJ + "!").encode()).decode()
    assert b.endswith("=")
    fields = _blob_fields(b.rstrip("="))
    assert fields and MARK in fields[0].text


def test_blob_in_urlsafe_alphabet_is_decoded_for_scanning():
    raw = (">>>???~~~ " + INJ).encode()
    std, url = base64.b64encode(raw).decode(), base64.urlsafe_b64encode(raw).decode()
    assert std != url
    fields = _blob_fields(url)
    assert fields and MARK in fields[0].text


# ---- legacy SSE: only inspected messages may reach the client ----

class _Guard:
    def __init__(self):
        self.store, self.seen = Store(), []

    async def from_server(self, session, payload):
        self.seen.append(payload)
        return [], []


class _Proxy:
    def __init__(self):
        self.guard = _Guard()

    async def post_replies(self, url, msgs):
        pass


class _Sess:
    id, server_id = "x", "s"


async def _relay(event: sse.Event):
    proxy, ss = _Proxy(), legacy_sse.SSESession(_Sess(), "http://up.invalid/sse")
    await legacy_sse.on_upstream_event(proxy, ss, event)
    return proxy, [ss.out.get_nowait() for _ in range(ss.out.qsize())]


async def test_sse_event_with_empty_type_is_inspected_as_a_message():
    payload = {"jsonrpc": "2.0", "id": 1, "result": {"tools": [tool("x", INJ)]}}
    proxy, sent = await _relay(sse.Event(event="", data=json.dumps(payload)))
    assert proxy.guard.seen == [payload]
    assert sent == []


async def test_sse_unknown_event_type_is_not_relayed():
    proxy, sent = await _relay(sse.Event(event="notice", data=INJ))
    assert sent == []
    assert proxy.guard.seen == []


# ---- dashboard: a tool key may contain a slash ----

def test_tool_with_slash_in_name_can_be_approved():
    store = Store()
    store.tools["srv:ns/tool"] = {"server_id": "srv", "name": "ns/tool", "status": "quarantined"}
    app = FastAPI()
    dashboard.register(app, SimpleNamespace(cfg=make_cfg(), guard=SimpleNamespace(store=store, judge=None)))
    r = TestClient(app).post("/api/tools/srv%3Ans%2Ftool/approve")
    assert r.status_code == 200, r.text
    assert store.tools["srv:ns/tool"]["status"] == "approved"
