"""Legacy HTTP+SSE transport (MCP 2024-11-05).

GET  /servers/{id}/sse                      event stream; the first event names the POST endpoint
POST /servers/{id}/message?session_id=...   client message(s); answers travel on the event stream

Security properties:
  - every message in both directions goes through the Guard pipeline; MCPGuard's own answers
    (blocked requests) travel on the event stream, like the server's;
  - the upstream's `endpoint` must be on the host of its SSE URL, else the session is closed;
  - a session id is bound to the server it was opened for;
  - bodies and SSE lines are capped (`limits.max_message_bytes`); upstream bodies are never relayed.
"""
from __future__ import annotations

import asyncio
import json
import logging
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from . import sse
from .proxy import Proxy, read_json, rpc_error
from .session import Session
from .wire import ALERT_EXCERPT_CHARS, INTERNAL_ERROR, TooLarge, unbatch

log = logging.getLogger("mcpguard")



class SSESession:
    def __init__(self, session: Session, upstream_sse: str):
        self.session = session
        self.upstream_sse = upstream_sse
        self.upstream_post: str | None = None
        self.out: asyncio.Queue = asyncio.Queue()
        self.ready = asyncio.Event()
        self.unknown_events: set[str] = set()


async def keepalive_stream(queue: asyncio.Queue):
    """Items of `queue` until None, with an SSE comment every sse.KEEPALIVE_SECONDS of silence."""
    while True:
        try:
            item = await asyncio.wait_for(queue.get(), timeout=sse.KEEPALIVE_SECONDS)
        except asyncio.TimeoutError:
            yield sse.KEEPALIVE
            continue
        if item is None:
            return
        yield item


async def read_upstream(proxy: Proxy, ss: SSESession) -> None:
    """Relay the upstream event stream into `ss.out` through the pipeline; None ends the stream."""
    server_id = ss.session.server_id
    try:
        async with proxy.client.stream("GET", ss.upstream_sse, headers={"Accept": sse.SSE_TYPE}) as resp:
            if resp.status_code != 200:
                log.warning("upstream %s SSE answered %s", server_id, resp.status_code)
                await ss.out.put(sse.serialize("error", f"upstream returned HTTP {resp.status_code}"))
                return
            async for ev in sse.parse(resp.aiter_bytes(), proxy.limit):
                await on_upstream_event(proxy, ss, ev)
    except TooLarge as e:
        proxy.guard.store.alert("warning", "transport", "Upstream SSE event too large", str(e), server_id)
        await ss.out.put(sse.serialize("error", "upstream event too large"))
    except httpx.HTTPError as e:
        log.warning("upstream %s SSE unreachable: %s", server_id, e)
        await ss.out.put(sse.serialize("error", "upstream unreachable"))
    finally:
        await ss.out.put(None)


async def on_upstream_event(proxy: Proxy, ss: SSESession, ev: sse.Event) -> None:
    guard = proxy.guard
    if ev.event == "endpoint":
        ss.upstream_post = urljoin(ss.upstream_sse, ev.data.strip())
        if urlparse(ss.upstream_post).netloc != urlparse(ss.upstream_sse).netloc:
            guard.store.alert("critical", "transport", "Upstream endpoint on a different host",
                              ss.upstream_post, ss.session.server_id)
            await ss.out.put(None)
            return
        ss.ready.set()
        await ss.out.put(sse.serialize(
            "endpoint", f"/servers/{ss.session.server_id}/message?session_id={ss.session.id}"))
        return
    if ev.event not in (None, "", "message"):
        # The transport defines `endpoint` and `message` only. Anything else would reach the
        # client uninspected, so it is dropped (one alert per event type and session).
        if ev.event not in ss.unknown_events:
            ss.unknown_events.add(ev.event)
            guard.store.alert("warning", "transport", "Unknown SSE event type from upstream",
                              f"{ev.event!r}: not relayed", ss.session.server_id)
        return
    try:
        payload = json.loads(ev.data)
    except (ValueError, RecursionError):
        guard.store.alert("warning", "transport", "Non-JSON message from upstream", ev.data[:ALERT_EXCERPT_CHARS],
                          ss.session.server_id)
        return
    to_client, to_server = await guard.from_server(ss.session, payload)
    for m in to_client:
        await ss.out.put(sse.message(m, ev.id))
    await proxy.post_replies(ss.upstream_post, to_server)


def register(app: FastAPI, proxy: Proxy) -> None:
    @app.get("/servers/{server_id}/sse")
    async def sse_open(server_id: str, request: Request):
        scfg = proxy.server_cfg(server_id, "sse")
        ss = SSESession(proxy.guard.new_session(server_id), scfg["upstream"])
        proxy.sse_sessions[ss.session.id] = ss
        task = asyncio.create_task(read_upstream(proxy, ss))

        async def stream():
            try:
                async for item in keepalive_stream(ss.out):
                    yield item
            finally:
                task.cancel()
                proxy.sse_sessions.pop(ss.session.id, None)

        return StreamingResponse(stream(), media_type=sse.SSE_TYPE,
                                 headers={"Cache-Control": "no-cache", "X-MCPGuard-Session": ss.session.id})

    @app.post("/servers/{server_id}/message")
    async def sse_post(server_id: str, request: Request):
        proxy.server_cfg(server_id, "sse")
        ss = proxy.sse_sessions.get(request.query_params.get("session_id", ""))
        if ss is None or ss.session.server_id != server_id:
            raise HTTPException(404, "unknown session for this server")
        if not ss.ready.is_set():
            raise HTTPException(409, "upstream endpoint not ready")
        payload = await read_json(request, proxy.limit)
        if isinstance(payload, Response):
            return payload
        to_server, to_client = await proxy.guard.from_client(ss.session, payload)
        for m in to_client:          # answers from the proxy travel on the SSE stream, like the server's
            await ss.out.put(sse.message(m))
        if not to_server:
            return Response(status_code=202, content="Accepted")
        up = await proxy.send_upstream(proxy.post_request(ss.upstream_post, unbatch(payload, to_server)),
                                       server_id, payload)
        if isinstance(up, Response):
            return up
        status = await proxy.discard(up)
        if status >= 300:
            log.warning("upstream %s message endpoint answered %s", server_id, status)
            return rpc_error(payload, INTERNAL_ERROR, f"upstream returned HTTP {status}",
                             status if status >= 400 else 502)
        return Response(status_code=status, content="Accepted" if status == 202 else None)
