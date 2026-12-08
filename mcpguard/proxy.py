"""State and helpers shared by the HTTP transports (legacy SSE, Streamable HTTP) and the dashboard.

`Proxy` is created with the app; `client` and `guard` are set by the app's lifespan, so routes
registered before startup reach them through the same object.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterable

import httpx
from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse

from .config import Config
from .pipeline import Guard
from .session import SessionTable
from .wire import INTERNAL_ERROR, INVALID_REQUEST, PARSE_ERROR, TooLarge, dumps, read_capped, read_prefix

if TYPE_CHECKING:
    from .legacy_sse import SSESession

log = logging.getLogger("mcpguard")

UPSTREAM_POST_TIMEOUT = 30    # seconds for one POST to an upstream message endpoint
DISCARD_BYTES = 64 * 1024     # a short ack body is read (and dropped) so the keep-alive connection is reused

Headers = Iterable[tuple[bytes, bytes]]


def rpc_error(payload: Any, code: int, message: str, status: int, headers: dict | None = None) -> JSONResponse:
    """A JSON-RPC error answering `payload` (its id when it is a single request)."""
    rid = payload.get("id") if isinstance(payload, dict) else None
    return JSONResponse({"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}},
                        status_code=status, headers=headers)


async def read_json(request: Request, limit: int) -> Any:
    """The request body as JSON, or the error Response to send (413 past `limit`, 400 if not JSON)."""
    try:
        raw = await read_capped(request.stream(), limit, request.headers.get("content-length"))
    except TooLarge:
        return rpc_error(None, INVALID_REQUEST, f"request body exceeds {limit} bytes", 413)
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        return rpc_error(None, PARSE_ERROR, "parse error", 400)


@dataclass
class Proxy:
    cfg: Config
    client: httpx.AsyncClient | None = None    # set at startup
    guard: Guard | None = None                 # set at startup
    sse_sessions: dict[str, SSESession] = field(default_factory=dict)
    http_sessions: SessionTable = field(default_factory=SessionTable)

    @property
    def limit(self) -> int:
        return self.cfg["limits"]["max_message_bytes"]

    def server_cfg(self, server_id: str, transport: str) -> dict:
        """The config of `server_id`, which must use `transport` and have an upstream (else HTTP error)."""
        s = self.cfg.server(server_id)
        if s is None:
            raise HTTPException(404, f"unknown server `{server_id}`")
        if self.cfg.transport(server_id) != transport:
            raise HTTPException(404, f"server `{server_id}` uses transport `{self.cfg.transport(server_id)}`")
        if not s.get("upstream"):
            raise HTTPException(500, f"server `{server_id}` has no upstream URL")
        return s

    async def send_upstream(self, req: httpx.Request, server_id: str, payload: Any = None) -> httpx.Response | Response:
        """Send `req` with a streamed body; when the upstream is unreachable, the 502 to answer with."""
        try:
            return await self.client.send(req, stream=True)
        except httpx.HTTPError as e:
            log.warning("upstream %s unreachable: %s", server_id, e)
            return rpc_error(payload, INTERNAL_ERROR, "upstream unreachable", 502)

    def post_request(self, url: str, msg: Any, headers: Headers = ()) -> httpx.Request:
        return self.client.build_request("POST", url, content=dumps(msg), timeout=UPSTREAM_POST_TIMEOUT,
                                         headers=[(b"content-type", b"application/json"), *headers])

    @staticmethod
    async def discard(up: httpx.Response) -> int:
        """Close an upstream answer whose body is never relayed; returns its status."""
        try:
            await read_prefix(up, DISCARD_BYTES)
        finally:
            await up.aclose()
        return up.status_code

    async def post_replies(self, url: str, msgs: list, headers: Callable[[Any], Headers] = lambda m: ()) -> None:
        """POST the pipeline's answers to server requests upstream. A failure is only logged:
        the server sees its request unanswered, as if the client had not replied."""
        for m in msgs:
            try:
                await self.discard(await self.client.send(self.post_request(url, m, headers(m)), stream=True))
            except httpx.HTTPError as e:
                log.warning("could not answer server request upstream: %s", e)
