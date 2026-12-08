"""Transport-independent message pipeline.

Transports (legacy SSE, Streamable HTTP, stdio) hand every JSON-RPC message
to `Guard.from_client` or `Guard.from_server` and act on the result:

  from_client -> (to_server, to_client)   e.g. a blocked tools/call is answered locally
  from_server -> (to_client, to_server)   e.g. a denied sampling request is answered upstream

Server responses are classified by the client request they answer (tracked
by JSON-RPC id), never by their shape: v1 looked for `result.tools` and
skipped anything that was not a dict, so a batch array bypassed every
detector (audit §3.8). Batches are processed element by element.
"""
from __future__ import annotations

import logging
from typing import Any

from .config import Config
from .flow import FlowState
from .gate import Gate
from .judge import Judge
from .policy import Policy
from .responses import Inspector
from .session import Session
from .store import Store

log = logging.getLogger("mcpguard")

INSPECTED_RESULTS = ("tools/call", "resources/read", "prompts/get")
LISTINGS = ("prompts/list", "resources/list", "resources/templates/list")


def error(msg_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


class Guard:
    def __init__(self, cfg: Config, store: Store | None = None, judge: Judge | None = None):
        self.cfg = cfg
        self.store = store or Store()
        self.judge = judge
        self.gate = Gate(cfg, self.store, judge)
        self.policy = Policy(cfg, self.store, self.gate)
        self.inspector = Inspector(cfg, self.store, judge)
        self.global_flow = FlowState(k=cfg["flow"].get("shingle", 24), shared_path=cfg["flow"].get("shared_path"))

    def new_session(self, server_id: str, transport: str, session_id: str | None = None) -> Session:
        s = Session(server_id, transport)
        if session_id:
            s.id = session_id
        s.flow = self.global_flow if self.cfg["flow"].get("scope", "global") == "global" \
            else FlowState(k=self.cfg["flow"].get("shingle", 24))
        return s

    def _traffic(self, s: Session, direction: str, method: str, status: str, **extra) -> None:
        self.store.publish({"type": "traffic", "direction": direction, "server_id": s.server_id,
                            "method": method, "status": status, "extra": extra})

    # ------------------------------------------------------------ client -> server
    async def from_client(self, s: Session, msg: Any) -> tuple[list, list]:
        to_server, to_client = [], []
        for m in (msg if isinstance(msg, list) else [msg]):
            fwd, reply = await self._client_one(s, m)
            if fwd is not None:
                to_server.append(fwd)
            if reply is not None:
                to_client.append(reply)
        return to_server, to_client

    async def _client_one(self, s: Session, m: Any):
        self.store.inc("messages_total")
        if not isinstance(m, dict) or m.get("jsonrpc") != "2.0":
            return None, error(m.get("id") if isinstance(m, dict) else None, -32600, "invalid JSON-RPC message")
        method = m.get("method")
        if method is None:          # client's response to a server request
            return m, None
        if "id" not in m:           # notification
            self._traffic(s, "->", method, "ok")
            return m, None
        params = m.get("params") if isinstance(m.get("params"), dict) else {}
        if method == "tools/call":
            tool = params.get("name", "")
            args = params.get("arguments")
            d = self.policy.evaluate(s, str(tool), {} if args is None else args)
            if not d.allow:
                self._traffic(s, "->", f"tools/call:{tool}", "blocked", reason=d.reason)
                return None, error(m["id"], d.code, f"Blocked by MCPGuard: {d.reason}")
            self.policy.record_call(s, str(tool))
            self._traffic(s, "->", f"tools/call:{tool}", "ok")
        else:
            self._traffic(s, "->", method, "ok")
        s.pending[Session.rid(m["id"])] = (method, params)
        return m, None

    # ------------------------------------------------------------ server -> client
    async def from_server(self, s: Session, msg: Any) -> tuple[list, list]:
        to_client, to_server = [], []
        for m in (msg if isinstance(msg, list) else [msg]):
            out, back = await self._server_one(s, m)
            if out is not None:
                to_client.append(out)
            if back is not None:
                to_server.append(back)
        return to_client, to_server

    async def _server_one(self, s: Session, m: Any):
        self.store.inc("messages_total")
        enforce = self.gate.enforce(s.server_id)
        if not isinstance(m, dict):
            self.store.alert("warning", "pipeline", "Malformed message from server", repr(m)[:200], s.server_id)
            return (None if enforce else m), None
        method = m.get("method")
        if method is not None and "id" in m:              # server -> client request
            ok, reason = self.inspector.server_request(s, m)
            self._traffic(s, "<-", method, "ok" if ok else "blocked")
            return (m, None) if ok else (None, error(m["id"], -32001, f"Denied by MCPGuard: {reason}"))
        if method is not None:                            # notification
            self._traffic(s, "<-", method, "ok")
            return m, None
        if "id" not in m:
            return (None if enforce else m), None

        pending = s.pending.pop(Session.rid(m["id"]), None)
        if pending is None:
            self.store.alert("warning", "pipeline", "Unsolicited response from server",
                             f"id={m.get('id')!r} does not match any request in flight", s.server_id)
            return (None if enforce else m), None
        req_method, params = pending
        if "result" not in m or not isinstance(m["result"], dict):
            self._traffic(s, "<-", req_method, "ok")
            return m, None
        result = m["result"]
        status = "ok"
        if result.get("resultType") == "input_required":
            # MCP 2026-07-28 multi round-trip: server requests travel inside a result.
            for key, req in (result.get("inputRequests") or {}).items():
                ok, reason = self.inspector.server_request(s, req if isinstance(req, dict) else {})
                if not ok:
                    self._traffic(s, "<-", f"{req_method}:input_required", "blocked")
                    return error(m["id"], -32001, f"Denied by MCPGuard: {reason}"), None
            self._traffic(s, "<-", f"{req_method}:input_required", "ok")
            return m, None
        if req_method == "tools/list":
            tools = result.get("tools") if isinstance(result.get("tools"), list) else []
            delivered = await self.gate.on_tools_list(s.server_id, tools)
            hidden = len(tools) - len(delivered)
            result = dict(result, tools=delivered)
            status = "flagged" if hidden else "ok"
            self._traffic(s, "<-", "tools/list", status, tools=[t["name"] for t in delivered], hidden=hidden)
        elif req_method in INSPECTED_RESULTS:
            name = params.get("name") or params.get("uri") or ""
            new = await self.inspector.result(s, req_method, str(name), result)
            status = "flagged" if new is not result else "ok"
            result = new
            self._traffic(s, "<-", f"{req_method}:{name}", status)
        elif req_method in LISTINGS:
            result = self.inspector.definitions(s, req_method, result)
            self._traffic(s, "<-", req_method, "ok")
        else:
            self._traffic(s, "<-", req_method, "ok")
        return dict(m, result=result), None
