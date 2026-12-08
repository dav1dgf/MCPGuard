"""Minimal MCP clients (legacy SSE and Streamable HTTP) used by tests and eval."""
from __future__ import annotations

import asyncio
import json
import time
from urllib.parse import urljoin

import httpx


class SSEClient:
    def __init__(self, http: httpx.AsyncClient, sse_url: str, headers: dict | None = None):
        self.http, self.sse_url, self.headers = http, sse_url, headers or {}
        self.post_url = None
        self.pending: dict = {}
        self.inbox: list = []
        self._ready = asyncio.Event()
        self._task = None
        self._id = 0

    async def __aenter__(self):
        self._task = asyncio.create_task(self._reader())
        await asyncio.wait_for(self._ready.wait(), 10)
        return self

    async def __aexit__(self, *exc):
        self._task.cancel()
        try:
            await self._task
        except BaseException:
            pass

    async def _reader(self):
        async with self.http.stream("GET", self.sse_url, headers=self.headers) as resp:
            ev, data = None, []
            async for line in resp.aiter_lines():
                if line == "":
                    if data:
                        self._dispatch(ev, "\n".join(data))
                    ev, data = None, []
                elif line.startswith("event:"):
                    ev = line[6:].strip()
                elif line.startswith("data:"):
                    d = line[5:]
                    data.append(d[1:] if d.startswith(" ") else d)

    def _dispatch(self, ev, data):
        if ev == "endpoint":
            self.post_url = urljoin(self.sse_url, data.strip())
            self._ready.set()
            return
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            return
        self.inbox.append(payload)
        for m in payload if isinstance(payload, list) else [payload]:
            if isinstance(m, dict) and ("result" in m or "error" in m):
                fut = self.pending.pop(m.get("id"), None)
                if fut and not fut.done():
                    fut.set_result(m)

    async def request(self, method, params=None, timeout=30.0):
        self._id += 1
        rid = self._id
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        body = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            body["params"] = params
        t0 = time.perf_counter()
        r = await self.http.post(self.post_url, json=body, headers=self.headers)
        try:
            j = r.json()
        except Exception:
            j = None
        if isinstance(j, dict) and j.get("id") == rid and ("error" in j or "result" in j):  # a call blocked by the proxy
            self.pending.pop(rid, None)
            return j, time.perf_counter() - t0
        msg = await asyncio.wait_for(fut, timeout)
        return msg, time.perf_counter() - t0


class StreamableClient:
    def __init__(self, http: httpx.AsyncClient, url: str):
        self.http, self.url = http, url
        self.session_id = None
        self.inbox: list = []
        self._id = 0

    async def __aenter__(self):
        await self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                          "clientInfo": {"name": "test", "version": "0"}})
        return self

    async def __aexit__(self, *exc):
        pass

    async def request(self, method, params=None, timeout=30.0):
        self._id += 1
        body = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            body["params"] = params
        headers = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-06-18"}
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        t0 = time.perf_counter()
        async with self.http.stream("POST", self.url, json=body, headers=headers, timeout=timeout) as r:
            self.session_id = r.headers.get("mcp-session-id") or self.session_id
            ctype = r.headers.get("content-type", "")
            if ctype.startswith("text/event-stream"):
                data = []
                async for line in r.aiter_lines():
                    if line.startswith("data:"):
                        data.append(line[5:].strip())
                    elif line == "" and data:
                        m = json.loads("\n".join(data))
                        data = []
                        self.inbox.append(m)
                        if isinstance(m, dict) and m.get("id") == self._id and ("result" in m or "error" in m):
                            return m, time.perf_counter() - t0
                return None, time.perf_counter() - t0
            raw = await r.aread()
            if not raw:
                return None, time.perf_counter() - t0
            m = json.loads(raw)
            self.inbox.append(m)
            if isinstance(m, list):
                m = next((x for x in m if x.get("id") == self._id), m)
            return m, time.perf_counter() - t0
