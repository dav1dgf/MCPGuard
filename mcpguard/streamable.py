"""Streamable HTTP transport (MCP 2025-03-26 and later).

POST /servers/{id}/mcp   client message(s); upstream answers 202, JSON or an SSE stream
GET  /servers/{id}/mcp   server-initiated stream (or 405)
DELETE /servers/{id}/mcp end the session

Security properties:
  - every message in both directions goes through the Guard pipeline. The upstream answer is
    classified by its media type, compared case-insensitively; only JSON and SSE bodies are
    accepted (and inspected), anything else is replaced by a JSON-RPC error and never relayed;
  - upstream error bodies (4xx/5xx) are never relayed: the client gets MCPGuard's own JSON-RPC
    error with the same status, and the upstream body is logged, truncated;
  - bodies and SSE lines are capped (`limits.max_message_bytes`), so memory per request is bounded;
  - routing headers (Mcp-Method, Mcp-Name, Mcp-Param-*) are rebuilt from the body MCPGuard
    evaluated and the tool's approved schema, never copied from the client;
  - sessions are created only when the upstream issues an id in answer to `initialize`, and the
    table is bounded (LRU + idle TTL). See session.SessionTable.
"""
from __future__ import annotations

import base64
import json
import logging
import re
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from . import sse
from .proxy import Proxy, read_json, rpc_error
from .session import Session
from .wire import ALERT_EXCERPT_CHARS, INTERNAL_ERROR, TooLarge, dumps, read_capped, read_prefix, unbatch

log = logging.getLogger("mcpguard")

# Client headers forwarded verbatim (as raw bytes, so a non-ASCII value cannot crash the encoder).
FORWARD_HEADERS = (b"authorization", b"mcp-session-id", b"mcp-protocol-version", b"last-event-id")
NAME_BEARING = {"tools/call": "name", "prompts/get": "name", "resources/read": "uri"}
JSON_TYPE, SSE_TYPE = "application/json", sse.SSE_TYPE
DEFAULT_ACCEPT = f"{JSON_TYPE}, {SSE_TYPE}"

LOG_BODY_CHARS = 300              # how much of an upstream error body goes to the log
MAX_SCHEMA_DEPTH = 32             # nesting walked when looking for x-mcp-header annotations

_HEADER_SAFE = re.compile(r"[\x20-\x7E]*")
_B64_SENTINEL = re.compile(r"=\?base64\?.*\?=")
_HEADER_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")


# ------------------------------------------------------------------------- wire helpers

def media_type(ctype: str | None) -> str:
    """`Application/JSON; charset=utf-8` -> `application/json` (media types are case-insensitive)."""
    return (ctype or "").partition(";")[0].strip().lower()


def header_value(value: str) -> str:
    """Encode a routing-header value as the MCP spec says: printable ASCII verbatim, else base64-wrapped."""
    if _HEADER_SAFE.fullmatch(value) and value == value.strip() and not _B64_SENTINEL.fullmatch(value):
        return value
    return f"=?base64?{base64.b64encode(value.encode('utf-8', 'surrogatepass')).decode('ascii')}?="


def _render_scalar(value: Any) -> str | None:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        try:
            return str(value)
        except ValueError:            # int beyond CPython's str-conversion digit limit
            return None
    return None


def param_headers(schema: Any, arguments: Any) -> dict[str, str]:
    """`Mcp-Param-*` headers for a tools/call, built from the arguments and the tool's (approved) schema.

    Mirrors the properties annotated with `x-mcp-header`, reached through `properties` chains (the
    only statically reachable positions), so the headers always agree with the evaluated body.
    """
    out: dict[str, str] = {}

    def walk(node: Any, args: Any, depth: int) -> None:
        props = node.get("properties") if isinstance(node, dict) else None
        if not isinstance(props, dict) or depth > MAX_SCHEMA_DEPTH:
            return
        for key, sub in props.items():
            if not isinstance(sub, dict):
                continue
            value = args.get(key) if isinstance(args, dict) else None
            token = sub.get("x-mcp-header")
            if isinstance(token, str) and _HEADER_TOKEN.fullmatch(token) and value is not None:
                rendered = _render_scalar(value)
                if rendered is not None:
                    out[f"Mcp-Param-{token}"] = header_value(rendered)
            walk(sub, value, depth + 1)

    walk(schema, arguments, 0)
    return out


def is_initialize(body: Any) -> bool:
    msgs = body if isinstance(body, list) else [body]
    return any(isinstance(m, dict) and m.get("method") == "initialize" for m in msgs)


# ------------------------------------------------------------------------- upstream exchange

def session_for(proxy: Proxy, server_id: str, sid: str | None) -> Session:
    """The stored session for `sid`, else a fresh one sharing the server's session-less call counter."""
    s = proxy.http_sessions.get(server_id, sid)
    if s is None:
        s = proxy.guard.new_session(server_id, sid)
        s.call_counts = proxy.http_sessions.window_counts(server_id)
    return s


def upstream_headers(proxy: Proxy, request: Request, server_id: str, body: Any = None,
                     accept: str | None = None) -> list[tuple[bytes, bytes]]:
    """Forwarded client headers plus routing headers rebuilt from `body` (never copied)."""
    h = [(k, v) for k, v in request.headers.raw if k.lower() in FORWARD_HEADERS]
    h.append((b"accept", (accept or request.headers.get("accept") or DEFAULT_ACCEPT).encode("latin-1")))
    if isinstance(body, dict) and isinstance(body.get("method"), str):
        method = body["method"]
        params = body.get("params") if isinstance(body.get("params"), dict) else {}
        routing = {"Mcp-Method": header_value(method)}
        name = params.get(NAME_BEARING.get(method, ""))
        if isinstance(name, str):
            routing["Mcp-Name"] = header_value(name)
        if method == "tools/call" and isinstance(name, str):
            rec = proxy.guard.store.get_tool(server_id, name) or {}
            schema = (rec.get("definition") or {}).get("inputSchema")
            routing |= param_headers(schema, params.get("arguments"))
        h.extend((k.encode("ascii"), v.encode("ascii")) for k, v in routing.items())
    return h


async def upstream_failed(proxy: Proxy, up: httpx.Response, payload: Any, server_id: str,
                          out_headers: dict) -> Response:
    """Replace an upstream 3xx/4xx/5xx body with our own JSON-RPC error (same status)."""
    body = await read_prefix(up, LOG_BODY_CHARS)
    log.warning("upstream %s answered %s: %r", server_id, up.status_code, body)
    if up.status_code == 404:
        proxy.http_sessions.pop(server_id, up.request.headers.get("mcp-session-id"))
    headers = dict(out_headers)
    if up.status_code in (401, 403) and up.headers.get("www-authenticate"):
        headers["www-authenticate"] = up.headers["www-authenticate"]   # OAuth discovery needs it
    return rpc_error(payload, INTERNAL_ERROR, f"upstream returned HTTP {up.status_code}",
                     up.status_code if up.status_code >= 400 else 502, headers)


def bad_upstream(proxy: Proxy, payload: Any, server_id: str, why: str, out_headers: dict | None = None) -> Response:
    proxy.guard.store.alert("warning", "transport", "Upstream answer refused", why, server_id)
    return rpc_error(payload, INTERNAL_ERROR, f"upstream answer refused: {why}", 502, out_headers)


async def send_back(proxy: Proxy, scfg: dict, request: Request, server_id: str, msgs: list) -> None:
    """POST the pipeline's answers to server requests upstream."""
    await proxy.post_replies(scfg["upstream"], msgs,
                             lambda m: upstream_headers(proxy, request, server_id, m, DEFAULT_ACCEPT))


async def handle_post(proxy: Proxy, server_id: str, scfg: dict, request: Request) -> Response:
    payload = await read_json(request, proxy.limit)
    if isinstance(payload, Response):
        return payload
    s = session_for(proxy, server_id, request.headers.get("mcp-session-id"))
    to_server, local = await proxy.guard.from_client(s, payload)
    if not to_server:
        return JSONResponse(unbatch(payload, local)) if local else Response(status_code=202)
    body = unbatch(payload, to_server)
    req = proxy.client.build_request("POST", scfg["upstream"], content=dumps(body),
                                     headers=upstream_headers(proxy, request, server_id, body)
                                     + [(b"content-type", JSON_TYPE.encode())])
    up = await proxy.send_upstream(req, server_id, payload)
    if isinstance(up, Response):
        return up
    streaming = False
    try:
        issued = up.headers.get("mcp-session-id")
        if issued and up.status_code < 300 and is_initialize(body):
            proxy.http_sessions.add(server_id, issued, s)
        out_headers = {"mcp-session-id": issued} if issued else {}
        if up.status_code >= 300:
            return await upstream_failed(proxy, up, payload, server_id, out_headers)
        kind = media_type(up.headers.get("content-type"))
        if up.status_code == 202 or kind not in (JSON_TYPE, SSE_TYPE):
            content = await read_capped(up.aiter_bytes(), proxy.limit)
            if up.status_code != 202 and content.strip():
                return bad_upstream(proxy, payload, server_id, f"content type {kind or '(none)'!r}", out_headers)
            if local:
                return JSONResponse(unbatch(payload, local), headers=out_headers)
            return Response(status_code=up.status_code, headers=out_headers)
        if kind == JSON_TYPE:
            return await answer_json(proxy, up, payload, scfg, request, s, local, out_headers)
        streaming = True
        return StreamingResponse(relay_stream(proxy, up, scfg, request, s, local), media_type=SSE_TYPE,
                                 headers={"Cache-Control": "no-cache", **out_headers})
    except TooLarge:
        return bad_upstream(proxy, payload, server_id, f"body exceeds {proxy.limit} bytes")
    finally:
        if not streaming:
            await up.aclose()


async def answer_json(proxy: Proxy, up: httpx.Response, payload: Any, scfg: dict, request: Request, s: Session,
                      local: list, out_headers: dict) -> Response:
    raw = await read_capped(up.aiter_bytes(), proxy.limit, up.headers.get("content-length"))
    try:
        msg = json.loads(raw)
    except (ValueError, RecursionError):
        return bad_upstream(proxy, payload, s.server_id, "invalid JSON", out_headers)
    to_client, back = await proxy.guard.from_server(s, msg)
    await send_back(proxy, scfg, request, s.server_id, back)
    out = local + to_client
    if not out:
        return Response(status_code=202, headers=out_headers)
    return JSONResponse(out if isinstance(msg, list) or len(out) > 1 else out[0], headers=out_headers)


async def relay_stream(proxy: Proxy, up: httpx.Response, scfg: dict, request: Request, s: Session,
                       local: list = ()):
    try:
        for m in local:
            yield sse.message(m, event=None)
        async for ev in sse.parse(up.aiter_bytes(), proxy.limit):
            async for chunk in relay_event(proxy, scfg, request, s, ev):
                yield chunk
    except TooLarge as e:
        proxy.guard.store.alert("warning", "transport", "Upstream SSE event too large", str(e), s.server_id)
    except httpx.HTTPError as e:
        log.warning("upstream stream from %s ended: %s", s.server_id, e)
    finally:
        await up.aclose()


async def relay_event(proxy: Proxy, scfg: dict, request: Request, s: Session, ev: sse.Event):
    if not ev.data:
        if ev.id is not None or ev.retry is not None:
            yield sse.serialize(None, "", ev.id, ev.retry)
        return
    try:
        msg = json.loads(ev.data)
    except (ValueError, RecursionError):
        proxy.guard.store.alert("warning", "transport", "Non-JSON event from upstream",
                                ev.data[:ALERT_EXCERPT_CHARS], s.server_id)
        return
    to_client, back = await proxy.guard.from_server(s, msg)
    await send_back(proxy, scfg, request, s.server_id, back)
    for m in to_client:
        yield sse.message(m, ev.id, event=ev.event)


# ------------------------------------------------------------------------- routes

def register(app: FastAPI, proxy: Proxy) -> None:
    @app.post("/servers/{server_id}/mcp")
    async def mcp_post(server_id: str, request: Request):
        scfg = proxy.server_cfg(server_id, "streamable_http")
        try:
            return await handle_post(proxy, server_id, scfg, request)
        except HTTPException:
            raise
        except Exception:
            log.exception("streamable POST to %s failed", server_id)
            return rpc_error(None, INTERNAL_ERROR, "internal error in MCPGuard", 500)

    @app.get("/servers/{server_id}/mcp")
    async def mcp_get(server_id: str, request: Request):
        scfg = proxy.server_cfg(server_id, "streamable_http")
        s = session_for(proxy, server_id, request.headers.get("mcp-session-id"))
        req = proxy.client.build_request("GET", scfg["upstream"],
                                         headers=upstream_headers(proxy, request, server_id, accept=SSE_TYPE))
        up = await proxy.send_upstream(req, server_id)
        if isinstance(up, Response):
            return up
        if up.status_code == 405:          # the server offers no GET stream: a normal, body-less answer
            await up.aclose()
            return Response(status_code=405)
        if up.status_code >= 300:
            try:
                return await upstream_failed(proxy, up, None, server_id, {})
            finally:
                await up.aclose()
        if media_type(up.headers.get("content-type")) != SSE_TYPE:
            await up.aclose()
            return bad_upstream(proxy, None, server_id, "GET stream is not text/event-stream")
        return StreamingResponse(relay_stream(proxy, up, scfg, request, s), media_type=SSE_TYPE,
                                 headers={"Cache-Control": "no-cache"})

    @app.delete("/servers/{server_id}/mcp")
    async def mcp_delete(server_id: str, request: Request):
        scfg = proxy.server_cfg(server_id, "streamable_http")
        proxy.http_sessions.pop(server_id, request.headers.get("mcp-session-id"))
        req = proxy.client.build_request("DELETE", scfg["upstream"],
                                         headers=upstream_headers(proxy, request, server_id))
        up = await proxy.send_upstream(req, server_id)
        if isinstance(up, Response):
            return up
        await up.aclose()
        return Response(status_code=up.status_code)   # status only: the body is not inspected
