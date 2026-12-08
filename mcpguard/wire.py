"""Wire format shared by every transport: the message cap, JSON encoding, capped body reads
and JSON-RPC error objects.

Security properties:
  - bodies are read with a hard cap (`read_capped`): reading stops, and TooLarge is raised, as
    soon as the cap is exceeded, so a client or upstream cannot grow the proxy's memory;
  - serialisation escapes non-ASCII (`ensure_ascii=True`), so a lone surrogate such as "\\ud800"
    (valid JSON) is written as an escape instead of crashing the UTF-8 encoder.
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

# Default for `limits.max_message_bytes`: one cap for every transport (stdio line, HTTP body, SSE
# event), so a message accepted on one transport is accepted on the others. 32 MiB is far above
# real tool outputs (the largest seen in the evaluation is ~5 MB) and small enough that a few
# concurrent abusive streams cannot exhaust RAM.
MAX_MESSAGE_BYTES = 32 * 1024 * 1024
# How much of a refused message is quoted in an alert: enough to recognise it on the dashboard,
# short enough that a flood of garbage cannot bloat the state file.
ALERT_EXCERPT_CHARS = 200

# JSON-RPC 2.0 error codes used by MCPGuard.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
INTERNAL_ERROR = -32603
DENIED = -32001          # server-defined range: MCPGuard refused the message


# Outgoing HTTP (upstreams and the judge). read=None: SSE streams and slow tool calls stay open as
# long as the server keeps them; connect/write/pool fail fast so a dead upstream is reported.
HTTP_TIMEOUT = httpx.Timeout(connect=10, read=None, write=30, pool=10)
# One pooled client for all upstream traffic: room for many concurrent streams, a bounded idle pool.
HTTP_LIMITS = httpx.Limits(max_connections=200, max_keepalive_connections=50)


def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=HTTP_TIMEOUT, limits=HTTP_LIMITS)


class TooLarge(ValueError):
    """A line, event or body exceeded the configured cap."""


def error(msg_id: Any, code: int, message: str) -> dict:
    """A JSON-RPC error response."""
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def dumps(obj) -> str:
    """JSON for the wire: compact and ASCII-only (lone surrogates become escapes, never crash)."""
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":"))


def unbatch(payload: Any, msgs: list) -> Any:
    """`msgs` shaped like the message they answer: the list for a batch, else its one element."""
    return msgs if isinstance(payload, list) else msgs[0]


async def read_capped(chunks: AsyncIterator[bytes], limit: int, declared: str | None = None) -> bytes:
    """Read a body, raising TooLarge as soon as it exceeds `limit` bytes (never buffers more)."""
    if declared and declared.isdigit() and int(declared) > limit:
        raise TooLarge(f"body of {declared} bytes exceeds {limit}")
    buf = bytearray()
    async for chunk in chunks:
        buf += chunk
        if len(buf) > limit:
            raise TooLarge(f"body exceeds {limit} bytes")
    return bytes(buf)


async def read_prefix(up: httpx.Response, n: int) -> bytes:
    """At most the first `n` bytes of a body (for logging); errors yield what was read."""
    buf = bytearray()
    try:
        async for chunk in up.aiter_bytes():
            buf += chunk
            if len(buf) >= n:
                break
    except httpx.HTTPError:
        pass
    return bytes(buf[:n])
