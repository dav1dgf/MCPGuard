"""FastAPI application: MCP transports + dashboard API.

Transports per server (config `servers.<id>.transport`):
  sse              legacy HTTP+SSE (MCP 2024-11-05)  GET /servers/{id}/sse, POST /servers/{id}/message
  streamable_http  Streamable HTTP (MCP 2025-03-26+), see mcpguard/streamable.py
  stdio            see mcpguard/stdio.py (python -m mcpguard stdio ...)

Security of the proxy itself (audit §3.4, §3.13):
  - Origin header is validated on every endpoint (DNS rebinding / CSRF);
  - the dashboard API needs a token (MCPGUARD_TOKEN or a random one printed at startup);
  - a session id is bound to the server it was opened for;
  - one pooled httpx client for all upstream traffic.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import sse
from .config import Config
from .judge import Judge
from .pipeline import Guard
from .session import Session
from .store import Store

log = logging.getLogger("mcpguard")
STATIC = Path(__file__).resolve().parent.parent / "static"


class SSESession:
    def __init__(self, session: Session, upstream_sse: str):
        self.session = session
        self.upstream_sse = upstream_sse
        self.upstream_post: str | None = None
        self.out: asyncio.Queue = asyncio.Queue()
        self.ready = asyncio.Event()


def create_app(cfg: Config, base_dir: Path | None = None, token: str | None = None,
               judge: Judge | None = None, guard: Guard | None = None) -> FastAPI:
    base_dir = Path(base_dir or ".")
    token = token or os.getenv(cfg["dashboard"].get("token_env", "MCPGUARD_TOKEN")) or secrets.token_urlsafe(18)
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=None, write=30, pool=10),
                                   limits=httpx.Limits(max_connections=200, max_keepalive_connections=50))
        if guard is not None:  # embedded (stdio mode): reuse the running pipeline
            state.update(client=client, guard=guard, sse={}, http_sessions={})
            app.state.guard = guard
            yield
            await client.aclose()
            return
        store = Store(base_dir / cfg["state_file"]) if cfg.get("state_file") else Store()
        store.load()
        j = judge if judge is not None else (
            Judge(cfg["judge"], client, base_dir) if cfg["judge"].get("enabled", True) else None)
        if j is not None:
            ok, why = j.available()
            if not ok:
                store.alert("warning", "judge", "Judge unavailable", f"{why}; fail_mode={cfg['fail_mode']}")
        state.update(client=client, guard=Guard(cfg, store, j), sse={}, http_sessions={})
        app.state.guard = state["guard"]

        async def autosave():
            while True:
                await asyncio.sleep(10)
                store.save()
        saver = asyncio.create_task(autosave())
        yield
        saver.cancel()
        store.save()
        await client.aclose()

    app = FastAPI(title="MCPGuard", lifespan=lifespan)
    app.state.token = token
    port = cfg["listen"].get("port", 7860)
    allowed = {f"http://{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}
    allowed |= set(cfg["dashboard"].get("allowed_origins") or [])

    @app.middleware("http")
    async def guard_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != "null" and origin not in allowed:
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        if origin == "null":
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        if request.url.path.startswith("/api/"):
            supplied = request.headers.get("x-mcpguard-token") or request.query_params.get("token")
            if not supplied or not secrets.compare_digest(supplied, token):
                return JSONResponse({"detail": "missing or invalid dashboard token"}, status_code=401)
        return await call_next(request)

    def server_cfg(server_id: str, transport: str) -> dict:
        s = cfg.server(server_id)
        if s is None:
            raise HTTPException(404, f"unknown server `{server_id}`")
        if s.get("transport", "sse") != transport:
            raise HTTPException(404, f"server `{server_id}` uses transport `{s.get('transport', 'sse')}`")
        if not s.get("upstream"):
            raise HTTPException(500, f"server `{server_id}` has no upstream URL")
        return s

    # ================================================================ legacy SSE

    @app.get("/servers/{server_id}/sse")
    async def sse_open(server_id: str, request: Request):
        scfg = server_cfg(server_id, "sse")
        guard: Guard = state["guard"]
        ss = SSESession(guard.new_session(server_id, "sse"), scfg["upstream"])
        state["sse"][ss.session.id] = ss

        async def reader():
            try:
                async with state["client"].stream("GET", ss.upstream_sse,
                                                  headers={"Accept": "text/event-stream"}) as resp:
                    if resp.status_code != 200:
                        await ss.out.put(sse.serialize("error", f"upstream returned {resp.status_code}"))
                        return
                    async for ev in sse.parse(resp.aiter_lines()):
                        await on_upstream_event(ss, ev)
            except (httpx.HTTPError, ValueError) as e:
                await ss.out.put(sse.serialize("error", f"upstream unreachable: {e}"))
            finally:
                await ss.out.put(None)

        task = asyncio.create_task(reader())

        async def stream():
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(ss.out.get(), timeout=15)
                    except asyncio.TimeoutError:
                        yield b": keepalive\n\n"
                        continue
                    if item is None:
                        return
                    yield item
            finally:
                task.cancel()
                state["sse"].pop(ss.session.id, None)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-MCPGuard-Session": ss.session.id})

    async def on_upstream_event(ss: SSESession, ev: sse.Event):
        guard: Guard = state["guard"]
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
        if ev.event not in (None, "message"):
            await ss.out.put(sse.serialize(ev.event, ev.data, ev.id, ev.retry))
            return
        try:
            payload = json.loads(ev.data)
        except json.JSONDecodeError:
            guard.store.alert("warning", "transport", "Non-JSON message from upstream", ev.data[:200],
                              ss.session.server_id)
            return
        to_client, to_server = await guard.from_server(ss.session, payload)
        for m in to_client:
            await ss.out.put(sse.message(m, ev.id))
        for m in to_server:
            await post_upstream(ss.upstream_post, m)

    async def post_upstream(url: str, msg, headers: dict | None = None) -> httpx.Response:
        return await state["client"].post(url, content=json.dumps(msg),
                                          headers={"Content-Type": "application/json", **(headers or {})},
                                          timeout=30)

    @app.post("/servers/{server_id}/message")
    async def sse_post(server_id: str, request: Request):
        server_cfg(server_id, "sse")
        ss: SSESession | None = state["sse"].get(request.query_params.get("session_id", ""))
        if ss is None or ss.session.server_id != server_id:
            raise HTTPException(404, "unknown session for this server")
        if not ss.ready.is_set():
            raise HTTPException(409, "upstream endpoint not ready")
        try:
            payload = json.loads(await request.body())
        except json.JSONDecodeError:
            return Response(status_code=400, content="invalid JSON")
        guard: Guard = state["guard"]
        to_server, to_client = await guard.from_client(ss.session, payload)
        for m in to_client:          # answers from the proxy travel on the SSE stream, like the server's
            await ss.out.put(sse.message(m))
        if to_server:
            body = to_server if isinstance(payload, list) else to_server[0]
            try:
                up = await post_upstream(ss.upstream_post, body)
            except httpx.HTTPError as e:
                raise HTTPException(502, f"upstream error: {e}")
            return Response(content=up.content, status_code=up.status_code,
                            media_type=up.headers.get("content-type", "application/json"))
        return Response(status_code=202, content="Accepted")

    from .streamable import register as register_streamable
    register_streamable(app, cfg, state, server_cfg, post_upstream)

    # ================================================================ dashboard API

    @app.get("/api/state")
    async def api_state():
        snap = state["guard"].store.snapshot()
        j = state["guard"].judge
        snap["judge"] = {"model": j.model_id if j else None, "available": j.available()[0] if j else False}
        snap["mode"] = cfg["mode"]
        return snap

    @app.get("/api/events")
    async def api_events(request: Request):
        store = state["guard"].store
        q = store.subscribe()

        async def gen():
            try:
                yield b": connected\n\n"
                while not await request.is_disconnected():
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=15)
                    except asyncio.TimeoutError:
                        yield b": keepalive\n\n"
                        continue
                    yield f"data: {json.dumps(ev)}\n\n".encode()
            finally:
                store.unsubscribe(q)
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    def set_status(key: str, status: str, title: str):
        store = state["guard"].store
        if not store.set_status(key, status):
            raise HTTPException(404, "tool not found")
        store.alert("info", "operator", f"{title} `{key}`", f"Operator set status to {status}.")
        return {"ok": True}

    @app.post("/api/tools/{key}/approve")
    async def api_approve(key: str):
        return set_status(key, "approved", "Approved")

    app.post("/api/tools/{key}/allow")(api_approve)  # v1 name

    @app.post("/api/tools/{key}/block")
    async def api_block(key: str):
        return set_status(key, "blocked", "Blocked")

    @app.post("/api/tools/{key}/quarantine")
    async def api_quarantine(key: str):
        return set_status(key, "quarantined", "Quarantined")

    @app.post("/api/confirmations/{cid}/{decision}")
    async def api_confirm(cid: str, decision: str):
        if decision not in ("approve", "deny"):
            raise HTTPException(400, "decision must be approve or deny")
        if not state["guard"].store.resolve_confirmation(cid, decision == "approve"):
            raise HTTPException(404, "no pending confirmation with that id")
        return {"ok": True}

    @app.post("/api/alerts/clear")
    async def api_clear():
        state["guard"].store.clear_alerts()
        return {"ok": True}

    @app.get("/api/servers")
    async def api_servers():
        return [{"id": k, "transport": v.get("transport", "sse"), "description": v.get("description", "")}
                for k, v in cfg["servers"].items()]

    if STATIC.is_dir():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
