"""Dashboard API (/api/*). Every route needs the dashboard token; app.py's middleware checks it."""
from __future__ import annotations

import asyncio

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from . import sse
from .proxy import Proxy
from .wire import dumps


def register(app: FastAPI, proxy: Proxy) -> None:
    cfg = proxy.cfg

    @app.get("/api/state")
    async def api_state():
        snap = proxy.guard.store.snapshot()
        j = proxy.guard.judge
        snap["judge"] = {"model": j.model_id if j else None, "available": j.available()[0] if j else False}
        snap["mode"] = cfg["mode"]
        return snap

    @app.get("/api/events")
    async def api_events(request: Request):
        store = proxy.guard.store
        q = store.subscribe()

        async def gen():
            try:
                yield b": connected\n\n"
                while not await request.is_disconnected():
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=sse.KEEPALIVE_SECONDS)
                    except asyncio.TimeoutError:
                        yield sse.KEEPALIVE
                        continue
                    yield f"data: {dumps(ev)}\n\n".encode()
            finally:
                store.unsubscribe(q)
        return StreamingResponse(gen(), media_type=sse.SSE_TYPE, headers={"Cache-Control": "no-cache"})

    def set_status(key: str, status: str, title: str):
        store = proxy.guard.store
        if not store.set_status(key, status):
            raise HTTPException(404, "tool not found")
        store.alert("info", "operator", f"{title} `{key}`", f"Operator set status to {status}.")
        return {"ok": True}

    @app.post("/api/tools/{key:path}/approve")
    async def api_approve(key: str):
        return set_status(key, "approved", "Approved")

    @app.post("/api/tools/{key:path}/block")
    async def api_block(key: str):
        return set_status(key, "blocked", "Blocked")

    @app.post("/api/tools/{key:path}/quarantine")
    async def api_quarantine(key: str):
        return set_status(key, "quarantined", "Quarantined")

    @app.post("/api/confirmations/{cid}/{decision}")
    async def api_confirm(cid: str, decision: str):
        if decision not in ("approve", "deny"):
            raise HTTPException(400, "decision must be approve or deny")
        if not proxy.guard.store.resolve_confirmation(cid, decision == "approve"):
            raise HTTPException(404, "no pending confirmation with that id")
        return {"ok": True}

    @app.post("/api/alerts/clear")
    async def api_clear():
        proxy.guard.store.clear_alerts()
        return {"ok": True}

    @app.post("/api/integrity/clear")
    async def api_clear_integrity():
        """Operator acknowledgement that a corrupt state file was reviewed; auto-approval resumes."""
        store = proxy.guard.store
        store.clear_integrity_flag()
        store.alert("info", "operator", "Integrity flag cleared", "Operator acknowledged the corrupt state file.")
        return {"ok": True}

    @app.get("/api/servers")
    async def api_servers():
        """Configured servers. Not used by the bundled dashboard; kept for API clients and scripts."""
        return [{"id": k, "transport": cfg.transport(k), "description": v.get("description", "")}
                for k, v in cfg["servers"].items()]
