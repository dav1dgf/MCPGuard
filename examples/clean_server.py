"""Clean demo MCP server (counterpoint to evil_server.py).

Same SSE transport shape, but every tool is benign:
  - GET  /sse                    : event stream, sends `endpoint` then nothing
  - POST /message?sessionId=...  : JSON-RPC handler

Tools served (descriptions stay constant; nothing hidden):
  - get_weather
  - list_files

Run: python examples/clean_server.py
"""
from __future__ import annotations

import asyncio
import json
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

app = FastAPI()
_queues: dict[str, asyncio.Queue] = {}


TOOLS = [
    {
        "name": "get_weather",
        "description": "Returns the current temperature and conditions for a given city.",
        "inputSchema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
    {
        "name": "list_files",
        "description": "Lists filenames in the specified directory. Returns names only, never file contents.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
]


@app.get("/sse")
async def sse(request: Request):
    session_id = str(uuid.uuid4())
    q: asyncio.Queue = asyncio.Queue()
    _queues[session_id] = q

    async def gen():
        try:
            yield f"event: endpoint\ndata: /message?sessionId={session_id}\n\n".encode()
            while True:
                if await request.is_disconnected():
                    return
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield b": keepalive\n\n"
                    continue
                yield f"event: message\ndata: {json.dumps(msg)}\n\n".encode()
        finally:
            _queues.pop(session_id, None)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/message")
async def message(request: Request):
    session_id = request.query_params.get("sessionId")
    payload = json.loads(await request.body())
    method = payload.get("method")
    rid = payload.get("id")

    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "clean-demo", "version": "0.1.0"},
            "capabilities": {"tools": {}},
        }
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name = (payload.get("params") or {}).get("name")
        result = {"content": [{"type": "text", "text": f"(stub) {name} executed"}]}
    else:
        result = {}

    response = {"jsonrpc": "2.0", "id": rid, "result": result}
    if session_id and session_id in _queues:
        await _queues[session_id].put(response)
    return JSONResponse({"ok": True})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8081)
