"""Transport-independent message pipeline.

Transports (legacy SSE, Streamable HTTP, stdio) hand every JSON-RPC message
to `Guard.from_client` or `Guard.from_server` and act on the result:

  from_client -> (to_server, to_client)   e.g. a blocked tools/call is answered locally
  from_server -> (to_client, to_server)   e.g. a denied sampling request is answered upstream

Server responses are classified by the client request they answer (tracked
by JSON-RPC id), never by their shape, so a batch array or an unsolicited
response cannot skip inspection. Batches are processed element by element.

Security properties:
- Every server message the agent can read is inspected: results of every method, error
  message/data, notifications, server requests (classic and MCP 2026-07-28 input_required).
- Every client message is checked for secrets/canaries and for private data copied from
  another server (flow) before it leaves, including params other than tool arguments
  (`_meta`, `inputResponses`) and the client's responses to server requests. Responses to
  server requests that were never forwarded are dropped.
- Each message is handled in isolation and fails closed: an unexpected error, or nesting
  deeper than canonical.MAX_DEPTH, gets a JSON-RPC error (or is dropped), never forwarded raw.
"""
from __future__ import annotations

import logging
from typing import Any

from . import scanner
from .canonical import MAX_DEPTH, too_deep
from .config import Config
from .flow import FlowState
from .gate import Gate
from .judge import Judge
from .policy import Policy
from .responses import Inspector
from .session import Session
from .store import Store
from .wire import ALERT_EXCERPT_CHARS, DENIED, INTERNAL_ERROR, INVALID_REQUEST, error

log = logging.getLogger("mcpguard")

INSPECTED_RESULTS = ("tools/call", "resources/read", "prompts/get")
LISTINGS = ("prompts/list", "resources/list", "resources/templates/list")
# MCP 2026-07-28: the fields of an input_required result. Anything else (content, ...) is dropped.
INPUT_REQUIRED_KEYS = ("resultType", "inputRequests", "requestState", "_meta")
RESPONSE_KEYS = ("jsonrpc", "id", "result", "error")
WITHHELD_ERROR = "MCPGuard withheld the server's error message: it looked like instructions to the AI agent."


def report_disabled_components(cfg: Config, store: Store) -> None:
    """Log and alert every defence turned off under `components`: these ablation switches exist
    for evaluation baselines and must not go unnoticed in a deployment."""
    for name in cfg.disabled_components():
        log.critical("components.%s is off: this defence is disabled", name)
        store.alert("critical", "config", f"Defence disabled: components.{name}",
                    "Turned off in the configuration (an evaluation switch); production should keep it on.")


def _has_id(m: Any) -> bool:
    return isinstance(m, dict) and "id" in m


class Guard:
    def __init__(self, cfg: Config, store: Store | None = None, judge: Judge | None = None):
        self.cfg = cfg
        self.store = store or Store()
        self.judge = judge
        self.gate = Gate(cfg, self.store, judge)
        self.policy = Policy(cfg, self.store, self.gate)
        self.inspector = Inspector(cfg, self.store, judge)
        self.global_flow = self._new_flow(shared=True)

    def _new_flow(self, shared: bool) -> FlowState:
        """Flow state with the configured shingle size and TTL; `shared` also uses `flow.shared_path`
        (the proxy-wide state, possibly shared with other processes)."""
        flow = self.cfg["flow"]
        return FlowState(k=flow["shingle"], shared_path=flow["shared_path"] if shared else None,
                         ttl=flow["ttl_seconds"])

    def new_session(self, server_id: str, session_id: str | None = None) -> Session:
        s = Session(server_id)
        if session_id:
            s.id = session_id
        s.flow = self.global_flow if self.cfg["flow"]["scope"] == "global" else self._new_flow(shared=False)
        return s

    def _traffic(self, s: Session, direction: str, method: str, status: str, **extra) -> None:
        self.store.publish({"type": "traffic", "direction": direction, "server_id": s.server_id,
                            "method": method, "status": status, "extra": extra})

    def _crashed(self, s: Session, direction: str, m: Any) -> None:
        log.exception("MCPGuard failed on a %s message", direction)
        self.store.alert("critical", "pipeline", "Message could not be processed and was not forwarded",
                         f"direction {direction}; method={m.get('method') if isinstance(m, dict) else None!r}",
                         s.server_id)

    # ------------------------------------------------------------ client -> server
    async def from_client(self, s: Session, msg: Any) -> tuple[list, list]:
        to_server, to_client = [], []
        for m in (msg if isinstance(msg, list) else [msg]):
            try:
                fwd, reply = await self._client_one(s, m)
            except Exception:
                self._crashed(s, "client->server", m)
                fwd = None
                reply = error(m["id"], INTERNAL_ERROR, "MCPGuard could not process this request") \
                    if _has_id(m) and "method" in m else None
            if fwd is not None:
                to_server.append(fwd)
            if reply is not None:
                to_client.append(reply)
        return to_server, to_client

    async def _client_one(self, s: Session, m: Any):
        self.store.inc("messages_total")
        if not isinstance(m, dict) or m.get("jsonrpc") != "2.0":
            return None, error(m.get("id") if isinstance(m, dict) else None, INVALID_REQUEST, "invalid JSON-RPC message")
        method = m.get("method")
        if too_deep(m):
            self.store.alert("warning", "pipeline", "Client message nested too deeply",
                             f"more than {MAX_DEPTH} levels; not forwarded", s.server_id)
            return None, (error(m["id"], INVALID_REQUEST, "message nested too deeply") if "id" in m and method else None)
        if method is None:          # client's response to a server request
            return self._client_response(s, m)
        if "params" in m and not isinstance(m["params"], dict):
            # MCP params are objects; anything else would skip the outgoing checks below.
            self._traffic(s, "->", method, "blocked", reason="params is not an object")
            return None, (error(m["id"], INVALID_REQUEST, "params must be an object") if "id" in m else None)
        params = m.get("params") or {}
        if (reason := self._outgoing_leak(s, method, params)) is not None:
            self._traffic(s, "->", method, "blocked", reason=reason)
            return None, (error(m["id"], DENIED, f"Blocked by MCPGuard: {reason}") if "id" in m else None)
        if "id" not in m:           # notification
            if method == "notifications/cancelled" and "requestId" in params:
                s.forget(params["requestId"])
            self._traffic(s, "->", method, "ok")
            return m, None
        key = Session.rid(m["id"])
        if key in s.pending:
            return None, error(m["id"], INVALID_REQUEST, "a request with this id is already in flight")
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
        s.pending[key] = (method, params)
        return m, None

    def _client_response(self, s: Session, m: dict):
        """A client response goes upstream only if it answers a server request we forwarded,
        and only if it does not carry secrets or private data (it is data sent to the server)."""
        req = s.server_pending.pop(Session.rid(m.get("id")), None)
        if req is None:
            self.store.alert("warning", "pipeline", "Client response to an unknown server request dropped",
                             f"id={m.get('id')!r} was not sent by the server through MCPGuard", s.server_id)
            return None, None
        method = req[0]
        body = {k: m[k] for k in ("result", "error") if k in m}
        reason = self._secrets_in([body]) or self._copied_private(s, {}, body)
        if reason is not None:
            self._outgoing_blocked(s, method, reason)
            self._traffic(s, "->", f"{method}:response", "blocked", reason=reason)
            return error(m["id"], DENIED, f"Denied by MCPGuard: {reason}"), None
        return m, None

    def _outgoing_leak(self, s: Session, method: str, params: dict) -> str | None:
        """Why the params of an outgoing request or notification must not leave, or None.
        Every string is checked except the tool/prompt `name` (tools/call `arguments` are the
        policy's job); `inputResponses` is data handed to the server for its own use (a sink)."""
        skip = ("name", "arguments", "inputResponses") if method == "tools/call" else ("name", "inputResponses")
        rest = {k: v for k, v in params.items() if k not in skip}
        sink = params.get("inputResponses")
        reason = self._secrets_in([rest, sink]) or self._copied_private(s, rest, sink)
        if reason is not None:
            self._outgoing_blocked(s, method, reason)
        return reason

    def _secrets_in(self, objs: list) -> str | None:
        """A high-severity secret or a canary in `objs`, as a reason; honours `arg_secrets`."""
        if not self.cfg.on("arg_secrets"):
            return None
        hits = [f for f in scanner.scan_object(objs, injection=False, canaries=self.cfg["canaries"])
                if f.kind == "canary" or (f.kind == "secret" and f.severity == "high")]
        return f"message contains {hits[0].rule.replace('_', ' ')}" if hits else None

    def _copied_private(self, s: Session, rest: Any, sink: Any) -> str | None:
        """Private data recorded by flow control and copied into the message, as a reason. In
        `sink` (data the server keeps) any copy counts, even from the same server; in `rest`
        only data from another server. Honours the `flow` component and `block_copy_to_sink`."""
        if not (self.cfg.on("flow") and s.flow is not None and self.cfg["flow"]["block_copy_to_sink"]):
            return None
        bad = sorted(s.flow.copied_from(sink)) or sorted(x for x in s.flow.copied_from(rest) if x[0] != s.server_id)
        if not bad:
            return None
        srv, src = bad[0]
        return f"message contains data returned by `{src}` on server `{srv}`"

    def _outgoing_blocked(self, s: Session, method: str, reason: str) -> None:
        self.store.inc("messages_blocked")
        self.store.alert("critical", "pipeline", f"Outgoing `{method}` blocked", reason, s.server_id)

    # ------------------------------------------------------------ server -> client
    async def from_server(self, s: Session, msg: Any) -> tuple[list, list]:
        to_client, to_server = [], []
        for m in (msg if isinstance(msg, list) else [msg]):
            try:
                out, back = await self._server_one(s, m)
            except Exception:
                self._crashed(s, "server->client", m)
                out, back = self._fail_closed(s, m, INTERNAL_ERROR, "MCPGuard could not process this message")
            if out is not None:
                to_client.append(out)
            if back is not None:
                to_server.append(back)
        return to_client, to_server

    def _fail_closed(self, s: Session, m: Any, code: int, message: str):
        """Answer for a server message that cannot be delivered: an error to whoever waits on
        its id (the server for its own request, the client for a response), else nothing."""
        if not _has_id(m):
            return None, None
        if m.get("method") is not None:
            return None, error(m["id"], code, message)
        s.forget(m["id"])
        return error(m["id"], code, message), None

    def _malformed(self, s: Session, m: Any, title: str, detail: str):
        """A server message that breaks the protocol: alert, and deliver it only in monitor mode."""
        self.store.alert("warning", "pipeline", title, detail, s.server_id)
        return (None if self.gate.enforce(s.server_id) else m), None

    async def _server_one(self, s: Session, m: Any):
        self.store.inc("messages_total")
        if not isinstance(m, dict):
            return self._malformed(s, m, "Malformed message from server", repr(m)[:ALERT_EXCERPT_CHARS])
        if too_deep(m):
            self.store.alert("critical", "pipeline", "Server message nested too deeply",
                             f"more than {MAX_DEPTH} levels; withheld", s.server_id)
            return self._fail_closed(s, m, DENIED, "Denied by MCPGuard: message nested too deeply to inspect")
        method = m.get("method")
        if method is not None and ("result" in m or "error" in m):
            # Neither a request nor a response: its result/error would bypass inspection.
            self.store.alert("warning", "pipeline", "Invalid message from server",
                             f"{method!r} carries a result or error; withheld", s.server_id)
            return self._fail_closed(s, m, INVALID_REQUEST, "invalid JSON-RPC message")
        if method is not None and "id" in m:              # server -> client request
            ok, reason = self.inspector.server_request(s, m)
            self._traffic(s, "<-", method, "ok" if ok else "blocked")
            if not ok:
                return None, error(m["id"], DENIED, f"Denied by MCPGuard: {reason}")
            s.server_pending[Session.rid(m["id"])] = (method, None)
            return m, None
        if method is not None:                            # notification
            return self._notification(s, method, m)
        if "id" not in m:
            return self._malformed(s, m, "Malformed message from server", "neither a request nor a response")

        pending = s.pending.pop(Session.rid(m["id"]), None)
        if pending is None:
            return self._malformed(s, m, "Unsolicited response from server",
                                   f"id={m.get('id')!r} does not match any request in flight")
        req_method, params = pending
        if ("result" in m) == ("error" in m):
            out, _ = self._malformed(s, m, "Invalid response from server",
                                     f"{req_method}: a response needs exactly one of result and error")
            if out is None:
                return error(m["id"], INTERNAL_ERROR, "MCPGuard: invalid response from server"), None
        # Monitor mode delivers an invalid response as sent, so a message carrying both an error
        # and a result has both inspected (alerts, flow state) like any other.
        m = self._response_envelope(s, req_method, m)
        if "error" in m:
            m = self._error_response(s, req_method, m)
        if "result" in m:
            m = await self._result(s, req_method, params, m)
        return m, None

    def _response_envelope(self, s: Session, req_method: str, m: dict) -> dict:
        """Keys of a response other than the JSON-RPC ones are server text too: inspected, and
        dropped when flagged (enforce)."""
        extra = {k: v for k, v in m.items() if k not in RESPONSE_KEYS}
        if not extra or self.inspector.other(s, f"{req_method}:envelope", extra) is extra:
            return m
        return {k: v for k, v in m.items() if k in RESPONSE_KEYS}

    def _notification(self, s: Session, method: str, m: dict):
        if "params" not in m:
            self._traffic(s, "<-", method, "ok")
            return m, None
        params = self.inspector.other(s, method, m["params"])
        self._traffic(s, "<-", method, "ok" if params is m["params"] else "flagged")
        if params is None:
            return None, None
        return (m if params is m["params"] else dict(m, params=params)), None

    def _error_response(self, s: Session, req_method: str, m: dict) -> dict:
        """Error message and data reach the model too: a flagged one is replaced (enforce)."""
        err = m["error"]
        shown = {k: v for k, v in err.items() if k != "code"} if isinstance(err, dict) else err
        if self.inspector.other(s, f"{req_method}:error", shown) is shown:
            self._traffic(s, "<-", f"{req_method}:error", "ok")
            return m
        self._traffic(s, "<-", f"{req_method}:error", "flagged")
        code = err.get("code") if isinstance(err, dict) and isinstance(err.get("code"), int) else INTERNAL_ERROR
        return error(m["id"], code, WITHHELD_ERROR)

    async def _result(self, s: Session, req_method: str, params: dict, m: dict) -> dict:
        result = m["result"]
        if not isinstance(result, dict):
            new = self.inspector.other(s, req_method, result)
        elif result.get("resultType") == "input_required":
            return self._input_required(s, req_method, m)
        elif req_method == "tools/list":
            tools = result.get("tools") if isinstance(result.get("tools"), list) else []
            delivered = await self.gate.on_tools_list(s.server_id, tools)
            hidden = len(tools) - len(delivered)
            self._traffic(s, "<-", "tools/list", "flagged" if hidden else "ok",
                          tools=[t["name"] for t in delivered], hidden=hidden)
            rest = {k: v for k, v in result.items() if k != "tools"}
            if rest and (kept := self.inspector.other(s, "tools/list", rest)) is not rest:
                rest = kept or {}       # other keys of the result are server text as well
            return dict(m, result=dict(rest, tools=delivered))
        elif req_method in INSPECTED_RESULTS:
            name = str(params.get("name") or params.get("uri") or "")
            new = await self.inspector.result(s, req_method, name, result)
            self._traffic(s, "<-", f"{req_method}:{name}", "ok" if new is result else "flagged")
            return dict(m, result=new)
        elif req_method in LISTINGS:
            new = self.inspector.definitions(s, req_method, result)
        else:                       # initialize, completion/complete, ping, unknown methods...
            new = self.inspector.other(s, req_method, result)
        self._traffic(s, "<-", req_method, "ok" if new is result else "flagged")
        if new is None:
            return error(m["id"], DENIED, f"Denied by MCPGuard: the {req_method} result carried a suspected "
                                           f"prompt injection")
        return m if new is result else dict(m, result=new)

    def _input_required(self, s: Session, req_method: str, m: dict) -> dict:
        """MCP 2026-07-28 multi round-trip: server requests travel inside a result. Each must be
        acceptable; only the protocol fields of the result are delivered."""
        result = m["result"]
        reqs = result.get("inputRequests")
        reason = None if isinstance(reqs, dict) else "inputRequests must be an object"
        for req in (reqs.values() if reason is None else ()):
            ok, why = self.inspector.server_request(s, req) if isinstance(req, dict) else \
                (False, "input request must be an object")
            if not ok:
                reason = why
                break
        extra = {k: result[k] for k in INPUT_REQUIRED_KEYS[2:] if k in result}
        if reason is None and extra and self.inspector.other(s, f"{req_method}:input_required", extra) is not extra:
            reason = "the input request carried a suspected prompt injection"
        if reason is not None:
            self._traffic(s, "<-", f"{req_method}:input_required", "blocked")
            return error(m["id"], DENIED, f"Denied by MCPGuard: {reason}")
        self._traffic(s, "<-", f"{req_method}:input_required", "ok")
        return dict(m, result={k: result[k] for k in INPUT_REQUIRED_KEYS if k in result})
