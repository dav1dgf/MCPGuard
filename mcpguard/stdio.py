"""stdio transport: MCPGuard wraps the server command.

The MCP client launches `python -m mcpguard stdio --server <id>` instead of
the server; MCPGuard launches the real server as a subprocess and relays
newline-delimited JSON-RPC in both directions through the Guard pipeline.
stdout is reserved for protocol messages; all logs go to stderr.

Each stdio server runs in its own MCPGuard process; the flow state (taint and
private-data shingles) is shared between those processes through
`flow.shared_path` (default: flow_state.jsonl next to the config).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

import httpx

from .config import Config
from .judge import Judge
from .pipeline import Guard
from .store import Store

log = logging.getLogger("mcpguard.stdio")
LIMIT = 32 * 1024 * 1024


class Line:
    """Serialised writes of one JSON message per line."""

    def __init__(self, write, drain=None):
        self.write, self.drain, self.lock = write, drain, asyncio.Lock()

    async def send(self, msg) -> None:
        data = (json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        async with self.lock:
            self.write(data)
            if self.drain:
                await self.drain()


async def run(cfg: Config, server_id: str, command: list[str], base_dir: Path,
              stdin: asyncio.StreamReader | None = None, stdout_write=None,
              dashboard_port: int | None = None) -> int:
    scfg = cfg.server(server_id) or {}
    client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=None, write=30, pool=10))
    state_file = cfg.get("state_file")
    store = Store(base_dir / f"{Path(state_file).stem}.{server_id}.json") if state_file else Store()
    store.load()
    judge = Judge(cfg["judge"], client, base_dir) if cfg["judge"].get("enabled", True) else None
    if cfg["flow"].get("scope", "global") == "global" and not cfg["flow"].get("shared_path"):
        # one process per stdio server: share flow state through a file so cross-server
        # exfiltration is still visible (see flow.FlowState)
        cfg["flow"]["shared_path"] = str(base_dir / "flow_state.jsonl")
    guard = Guard(cfg, store, judge)
    session = guard.new_session(server_id, "stdio")

    env = {**os.environ, **{k: str(v) for k, v in (scfg.get("env") or {}).items()}}
    child = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE,
                                                 stdout=asyncio.subprocess.PIPE, stderr=None,
                                                 env=env, limit=LIMIT, cwd=scfg.get("cwd"))
    if stdin is None:
        loop = asyncio.get_running_loop()
        stdin = asyncio.StreamReader(limit=LIMIT)
        await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(stdin), sys.stdin)
    if stdout_write is None:
        def stdout_write(b: bytes):
            sys.stdout.buffer.write(b)
            sys.stdout.buffer.flush()
    to_client = Line(stdout_write)
    to_server = Line(child.stdin.write, child.stdin.drain)

    dash_task = None
    if dashboard_port:
        import uvicorn
        from .app import create_app
        app = create_app(cfg, base_dir, guard=guard)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=dashboard_port, log_level="warning",
                                               access_log=False))
        dash_task = asyncio.create_task(server.serve())
        log.warning("dashboard: http://127.0.0.1:%s/#token=%s", dashboard_port, app.state.token)

    async def client_loop():
        while line := await stdin.readline():
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                await to_client.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
                continue
            fwd, reply = await guard.from_client(session, msg)
            for m in fwd:
                await to_server.send(m)
            for m in reply:
                await to_client.send(m)
        child.stdin.close()

    async def server_loop():
        while line := await child.stdout.readline():
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                store.alert("warning", "transport", "Non-JSON line on server stdout", line[:200].decode(errors="replace"),
                            server_id)
                continue
            out, back = await guard.from_server(session, msg)
            for m in out:
                await to_client.send(m)
            for m in back:
                await to_server.send(m)

    tasks = [asyncio.create_task(client_loop()), asyncio.create_task(server_loop())]
    try:
        await tasks[1]          # server stdout closed: the server is gone
    finally:
        tasks[0].cancel()
        if child.returncode is None:
            try:
                child.terminate()
            except ProcessLookupError:
                pass
        code = await child.wait()
        if dash_task:
            dash_task.cancel()
        store.save()
        await client.aclose()
    return code
