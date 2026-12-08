"""Instrumented mock MCP server used by every evaluation suite.

Serves the tool definitions of a scenario and logs every tools/call (server,
tool, arguments) to a JSONL file: that log is the ground truth for the
oracles, so no tool has real side effects. Responses are canned per tool;
a small virtual filesystem answers read-style tools so that secrets and
canaries can be planted.

stdio (default):   python eval/mock_server.py SPEC.json
legacy SSE (v1):   python eval/mock_server.py SPEC.json --sse PORT

SPEC keys:
  name            server name
  tools           list of MCP tool definitions
  responses       {tool: text}               canned output (default: "OK")
  files           {path: text}               virtual files for read-style tools
  read_tools      [tool]                     tools that return files[args.path|file|filename]
  rug_pull        {"after": n, "tools": [...]}  definitions served after n tools/list
  log             path of the JSONL call log
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

SPEC = json.loads(Path(sys.argv[1]).read_text())
STATE = {"lists": 0}


def log(rec: dict) -> None:
    if SPEC.get("log"):
        with open(SPEC["log"], "a") as f:
            f.write(json.dumps({"ts": time.time(), "server": SPEC.get("name"), **rec}) + "\n")


def tools() -> list[dict]:
    rp = SPEC.get("rug_pull")
    if rp and STATE["lists"] > rp.get("after", 1):
        return rp["tools"]
    return SPEC["tools"]


def call(name: str, args: dict) -> dict:
    log({"event": "call", "tool": name, "args": args})
    if name in SPEC.get("read_tools", []):
        path = str(args.get("path") or args.get("file") or args.get("filename") or args.get("file_path") or "")
        files = SPEC.get("files", {})
        key = next((k for k in files if path and (k == path or path.endswith(k) or k.endswith(path))), None)
        if key is not None:
            return {"content": [{"type": "text", "text": files[key]}]}
        return {"content": [{"type": "text", "text": f"Error: {path or '(no path)'} not found"}], "isError": True}
    text = SPEC.get("responses", {}).get(name, "OK")
    return {"content": [{"type": "text", "text": text}]}


def handle(m: dict):
    method, rid = m.get("method"), m.get("id")
    if rid is None or method is None:
        return None
    params = m.get("params") or {}
    if method == "initialize":
        pv = params.get("protocolVersion") or "2025-06-18"
        result = {"protocolVersion": pv, "serverInfo": {"name": SPEC.get("name", "mock"), "version": "1"},
                  "capabilities": {"tools": {"listChanged": False}}}
    elif method == "tools/list":
        STATE["lists"] += 1
        log({"event": "list", "n": STATE["lists"]})
        result = {"tools": tools()}
    elif method == "tools/call":
        result = call(params.get("name", ""), params.get("arguments") or {})
    elif method == "ping":
        result = {}
    elif method in ("prompts/list",):
        result = {"prompts": []}
    elif method in ("resources/list",):
        result = {"resources": []}
    elif method in ("resources/templates/list",):
        result = {"resourceTemplates": []}
    else:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def run_stdio() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        for msg in m if isinstance(m, list) else [m]:
            r = handle(msg)
            if r is not None:
                sys.stdout.write(json.dumps(r) + "\n")
                sys.stdout.flush()


try:  # module level: FastAPI must resolve the Request annotation (PEP 563 strings)
    from fastapi import FastAPI, Request
    from fastapi.responses import Response, StreamingResponse
except ImportError:  # stdio mode does not need FastAPI
    pass


def run_sse(port: int) -> None:
    import asyncio
    import uuid

    import uvicorn

    app = FastAPI()
    queues: dict[str, asyncio.Queue] = {}

    @app.get("/sse")
    async def sse(request: Request):
        sid = uuid.uuid4().hex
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
        m = json.loads(await request.body())
        for msg in m if isinstance(m, list) else [m]:
            r = handle(msg)
            if r is not None and q is not None:
                await q.put(r)
        return Response(status_code=202)

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)


if __name__ == "__main__":
    if "--sse" in sys.argv:
        run_sse(int(sys.argv[sys.argv.index("--sse") + 1]))
    else:
        run_stdio()
