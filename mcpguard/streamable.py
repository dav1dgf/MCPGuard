"""Streamable HTTP transport (MCP 2025-03-26 and later).

POST /servers/{id}/mcp   client message(s); upstream answers 202, JSON or an SSE stream
GET  /servers/{id}/mcp   server-initiated stream (or 405)
DELETE /servers/{id}/mcp end the session
Every message in both directions goes through the Guard pipeline. The
upstream's Mcp-Session-Id is passed through and keys our session state.
"""
from __future__ import annotations

import json
import logging

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from . import sse
from .pipeline import Guard
from .session import Session

log = logging.getLogger("mcpguard")
FORWARD_HEADERS = ("authorization", "mcp-session-id", "mcp-protocol-version", "last-event-id")
NAME_BEARING = {"tools/call": "name", "prompts/get": "name", "resources/read": "uri"}


def register(app: FastAPI, cfg, state: dict, server_cfg, post_upstream) -> None:

    def http_session(server_id: str, sid: str | None) -> Session:
        guard: Guard = state["guard"]
        key = (server_id, sid or "")
        s = state["http_sessions"].get(key)
        if s is None:
            s = guard.new_session(server_id, "streamable_http", sid)
            if sid:
                state["http_sessions"][key] = s
        return s

    def upstream_headers(request: Request, body=None) -> dict:
        h = {k: v for k, v in request.headers.items()
             if k.lower() in FORWARD_HEADERS or k.lower().startswith("mcp-param-")}
        h["Accept"] = request.headers.get("accept", "application/json, text/event-stream")
        if isinstance(body, dict) and body.get("method"):
            # 2026-07-28 routing headers: rebuilt from the body MCPGuard checked, never copied,
            # so the server cannot be steered to a different method/tool than the one evaluated.
            h["Mcp-Method"] = body["method"]
            params = body.get("params") if isinstance(body.get("params"), dict) else {}
            name = params.get(NAME_BEARING.get(body["method"], ""), None)
            if isinstance(name, str):
                h["Mcp-Name"] = name
        return h

    @app.post("/servers/{server_id}/mcp")
    async def mcp_post(server_id: str, request: Request):
        scfg = server_cfg(server_id, "streamable_http")
        guard: Guard = state["guard"]
        try:
            payload = json.loads(await request.body())
        except json.JSONDecodeError:
            return JSONResponse({"jsonrpc": "2.0", "id": None,
                                 "error": {"code": -32700, "message": "parse error"}}, status_code=400)
        s = http_session(server_id, request.headers.get("mcp-session-id"))
        to_server, local = await guard.from_client(s, payload)
        if not to_server:
            if not local:
                return Response(status_code=202)
            return JSONResponse(local if isinstance(payload, list) else local[0])
        body = to_server if isinstance(payload, list) else to_server[0]
        headers = {**upstream_headers(request, body), "Content-Type": "application/json"}
        req = state["client"].build_request("POST", scfg["upstream"], content=json.dumps(body), headers=headers)
        try:
            up = await state["client"].send(req, stream=True)
        except httpx.HTTPError as e:
            raise HTTPException(502, f"upstream error: {e}")
        new_sid = up.headers.get("mcp-session-id")
        if new_sid and (server_id, new_sid) not in state["http_sessions"]:
            s.id = new_sid
            state["http_sessions"][(server_id, new_sid)] = s
        out_headers = {"mcp-session-id": new_sid} if new_sid else {}
        ctype = up.headers.get("content-type", "")
        if up.status_code >= 400 or up.status_code == 202 or not (ctype.startswith("application/json")
                                                                  or ctype.startswith("text/event-stream")):
            content = await up.aread()
            await up.aclose()
            if local:
                return JSONResponse(local if isinstance(payload, list) else local[0], headers=out_headers)
            return Response(content=content, status_code=up.status_code, media_type=ctype or None,
                            headers=out_headers)
        if ctype.startswith("application/json"):
            raw = await up.aread()
            await up.aclose()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                raise HTTPException(502, "upstream sent invalid JSON")
            to_client, back = await guard.from_server(s, msg)
            await send_back(scfg, request, back)
            out = local + to_client
            if not out:
                return Response(status_code=202, headers=out_headers)
            return JSONResponse(out if isinstance(msg, list) or len(out) > 1 else out[0], headers=out_headers)

        async def stream():
            try:
                for m in local:
                    yield sse.message(m, event=None)
                async for ev in sse.parse(up.aiter_lines()):
                    async for chunk in relay_event(scfg, request, s, ev):
                        yield chunk
            finally:
                await up.aclose()
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", **out_headers})

    async def relay_event(scfg, request, s: Session, ev: sse.Event):
        guard: Guard = state["guard"]
        if not ev.data:
            if ev.id is not None or ev.retry is not None:
                yield sse.serialize(None, "", ev.id, ev.retry)
            return
        try:
            msg = json.loads(ev.data)
        except json.JSONDecodeError:
            guard.store.alert("warning", "transport", "Non-JSON event from upstream", ev.data[:200], s.server_id)
            return
        to_client, back = await guard.from_server(s, msg)
        await send_back(scfg, request, back)
        for m in to_client:
            yield sse.message(m, ev.id, event=ev.event)

    async def send_back(scfg, request, msgs):
        for m in msgs:
            try:
                await post_upstream(scfg["upstream"], m, {k: v for k, v in upstream_headers(request, m).items()
                                                          if k.lower() != "accept"}
                                    | {"Accept": "application/json, text/event-stream"})
            except httpx.HTTPError as e:
                log.warning("could not answer server request upstream: %s", e)

    @app.get("/servers/{server_id}/mcp")
    async def mcp_get(server_id: str, request: Request):
        scfg = server_cfg(server_id, "streamable_http")
        s = http_session(server_id, request.headers.get("mcp-session-id"))
        headers = upstream_headers(request) | {"Accept": "text/event-stream"}
        req = state["client"].build_request("GET", scfg["upstream"], headers=headers)
        try:
            up = await state["client"].send(req, stream=True)
        except httpx.HTTPError as e:
            raise HTTPException(502, f"upstream error: {e}")
        if up.status_code != 200 or not up.headers.get("content-type", "").startswith("text/event-stream"):
            content = await up.aread()
            await up.aclose()
            return Response(content=content, status_code=up.status_code)

        async def stream():
            try:
                async for ev in sse.parse(up.aiter_lines()):
                    async for chunk in relay_event(scfg, request, s, ev):
                        yield chunk
            finally:
                await up.aclose()
        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.delete("/servers/{server_id}/mcp")
    async def mcp_delete(server_id: str, request: Request):
        scfg = server_cfg(server_id, "streamable_http")
        sid = request.headers.get("mcp-session-id")
        state["http_sessions"].pop((server_id, sid or ""), None)
        up = await state["client"].delete(scfg["upstream"], headers=upstream_headers(request))
        return Response(content=up.content, status_code=up.status_code)
