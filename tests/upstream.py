"""Configurable fake MCP server for integration tests.

Speaks legacy HTTP+SSE (GET /sse, POST /message) and Streamable HTTP
(POST/GET/DELETE /mcp, JSON or SSE responses). Behaviour is set via
POST /_control with keys: tools, call_results, batch_tools_list,
server_request, stream_mode ("json" | "sse").
"""
from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

DEFAULT = {"tools": [], "call_results": {}, "batch_tools_list": False, "server_request": None,
           "stream_mode": "json"}


def make_upstream() -> FastAPI:
    app = FastAPI()
    cfg: dict[str, Any] = json.loads(json.dumps(DEFAULT))
    queues: dict[str, asyncio.Queue] = {}
    received: list = []
    app.state.cfg, app.state.received = cfg, received

    @app.post("/_control")
    async def control(request: Request):
        body = await request.json()
        if body.pop("reset", False):
            cfg.clear()
            cfg.update(json.loads(json.dumps(DEFAULT)))
            received.clear()
        cfg.update(body)
        return {"ok": True}

    @app.get("/_received")
    async def get_received():
        return received

    def handle(payload: dict) -> Any:
        received.append(payload)
        method, rid = payload.get("method"), payload.get("id")
        if method is None or rid is None:
            return None
        if method == "initialize":
            result: Any = {"protocolVersion": "2025-06-18", "serverInfo": {"name": "upstream", "version": "0"},
                           "capabilities": {"tools": {}}}
        elif method == "tools/list":
            result = {"tools": cfg["tools"]}
        elif method == "tools/call":
            name = (payload.get("params") or {}).get("name")
            result = cfg["call_results"].get(name, {"content": [{"type": "text", "text": f"(stub) {name}"}]})
        else:
            result = {}
        resp: Any = {"jsonrpc": "2.0", "id": rid, "result": result}
        if method == "tools/list" and cfg["batch_tools_list"]:
            resp = [resp]
        return resp

    # ---------------- legacy SSE
    @app.get("/sse")
    async def sse(request: Request):
        sid = str(uuid.uuid4())
        q: asyncio.Queue = asyncio.Queue()
        queues[sid] = q

        async def gen():
            try:
                yield f"event: endpoint\ndata: /message?sessionId={sid}\n\n".encode()
                while True:
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=10)
                    except asyncio.TimeoutError:
                        yield b": keepalive\n\n"
                        continue
                    yield f"event: message\ndata: {json.dumps(msg)}\n\n".encode()
            finally:
                queues.pop(sid, None)
        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/message")
    async def message(request: Request):
        q = queues.get(request.query_params.get("sessionId", ""))
        payload = json.loads(await request.body())
        msgs = payload if isinstance(payload, list) else [payload]
        for m in msgs:
            if m.get("method") == "tools/call" and cfg["server_request"] and q:
                await q.put(cfg["server_request"])
            r = handle(m)
            if r is not None and q:
                await q.put(r)
        return Response(status_code=202)

    # ---------------- Streamable HTTP
    @app.post("/mcp")
    async def mcp(request: Request):
        payload = json.loads(await request.body())
        sid = request.headers.get("mcp-session-id") or str(uuid.uuid4())
        headers = {"mcp-session-id": sid}
        msgs = payload if isinstance(payload, list) else [payload]
        pre = []
        out = []
        for m in msgs:
            if m.get("method") == "tools/call" and cfg["server_request"]:
                pre.append(cfg["server_request"])
            r = handle(m)
            if r is not None:
                out.extend(r if isinstance(r, list) else [r])
        if not out:
            return Response(status_code=202, headers=headers)
        if cfg["stream_mode"] == "json" and not pre:
            return JSONResponse(out[0] if len(out) == 1 and not isinstance(payload, list) else out, headers=headers)

        async def gen():
            for i, m in enumerate(pre + out):
                yield f"id: {i}\ndata: {json.dumps(m)}\n\n".encode()
        return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)

    @app.get("/mcp")
    async def mcp_get():
        return Response(status_code=405)

    @app.delete("/mcp")
    async def mcp_delete():
        return Response(status_code=200)

    return app
