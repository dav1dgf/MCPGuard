"""FastAPI application: token, Host/Origin checks, lifespan; routes live in their modules.

Transports per server (config `servers.<id>.transport`):
  sse              legacy HTTP+SSE (MCP 2024-11-05), see mcpguard/legacy_sse.py
  streamable_http  Streamable HTTP (MCP 2025-03-26+), see mcpguard/streamable.py
  stdio            see mcpguard/stdio.py (mcpguard stdio ...)
Dashboard API: mcpguard/dashboard.py.

Security of the proxy itself:
  - Host and Origin headers are validated on every endpoint (DNS rebinding / CSRF);
  - the dashboard API needs a token (MCPGUARD_TOKEN, at least MIN_TOKEN_LENGTH characters, or a
    random one); it is accepted in the query string only on /api/events (EventSource cannot set
    headers), everywhere else only in the X-MCPGuard-Token header;
  - a session id is bound to the server it was opened for;
  - bodies are capped (`limits.max_message_bytes`) and upstream error bodies are never relayed;
  - one pooled httpx client for all upstream traffic.
"""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import dashboard, legacy_sse, streamable
from .config import Config
from .judge import Judge
from .pipeline import Guard, report_disabled_components
from .proxy import Proxy
from .store import Store
from .wire import http_client

log = logging.getLogger("mcpguard")
STATIC = Path(__file__).resolve().parent / "static"
MIN_TOKEN_LENGTH = 16          # ~96 bits for a random urlsafe token; rejects guessable values like "demo"
AUTOSAVE_SECONDS = 10          # state file write interval: approvals and alerts survive a crash
LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")
WILDCARD_HOSTS = ("0.0.0.0", "::", "")
# The dashboard is self-contained (no CDN, no inline script), so a strict policy fits.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")


class TokenError(ValueError):
    """The configured dashboard token is unusable."""


def resolve_token(cfg: Config, token: str | None) -> str:
    """The dashboard token: explicit argument, else the env var, else a random one.

    A token from the environment must be at least MIN_TOKEN_LENGTH characters; MCPGuard refuses
    to start with a guessable one rather than expose the operator API.
    """
    if token:
        return token
    env_name = cfg["dashboard"]["token_env"]
    env_token = os.getenv(env_name)
    if env_token is None or env_token == "":
        return secrets.token_urlsafe(24)
    if len(env_token) < MIN_TOKEN_LENGTH:
        raise TokenError(f"{env_name} must be at least {MIN_TOKEN_LENGTH} characters "
                         f"(e.g. python -c 'import secrets; print(secrets.token_urlsafe(24))')")
    return env_token


def token_matches(supplied: str | None, token: str) -> bool:
    """Constant-time comparison on bytes (a non-ASCII header value is a mismatch, not a crash)."""
    if not supplied:
        return False
    return secrets.compare_digest(supplied.encode("utf-8", "surrogateescape"), token.encode("utf-8"))


def dashboard_banner(url: str, token: str, cfg: Config, tty: bool | None = None) -> str:
    """Startup line for the dashboard. The token is shown only on an interactive terminal: MCP
    clients and process supervisors save server stderr to log files."""
    if tty is None:
        tty = sys.stderr.isatty()
    if tty:
        return f"MCPGuard dashboard: {url}#token={token}"
    env_name = cfg["dashboard"]["token_env"]
    how = (f"use the token in ${env_name}" if os.getenv(env_name)
           else f"set ${env_name} to use it (a random token was generated and is not logged)")
    return f"MCPGuard dashboard: {url} ({how})"


def allowed_hosts(cfg: Config, port: int) -> set[str]:
    """Host header values accepted: loopback names with the port, the configured listen host and
    `dashboard.allowed_hosts`. Anything else is a DNS-rebinding attempt or a misconfiguration."""
    hosts = {f"{h}:{port}" for h in LOCAL_HOSTS}
    listen = str(cfg["listen"]["host"])
    if listen not in WILDCARD_HOSTS:
        hosts.add(f"[{listen}]:{port}" if ":" in listen else f"{listen}:{port}")
    hosts |= {str(h) for h in cfg["dashboard"]["allowed_hosts"]}
    return {h.lower() for h in hosts}


def create_app(cfg: Config, base_dir: Path | None = None, token: str | None = None,
               judge: Judge | None = None, guard: Guard | None = None, port: int | None = None) -> FastAPI:
    """Build the proxy app. `port` is the port it will listen on (default `listen.port`). With
    `guard` (embedded in stdio mode) the running pipeline is reused and the caller owns its store."""
    base_dir = Path(base_dir or ".")
    token = resolve_token(cfg, token)
    proxy = Proxy(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        proxy.client = http_client()
        if guard is not None:
            proxy.guard = guard
            try:
                yield
            finally:
                await proxy.client.aclose()
            return
        store = Store(base_dir / cfg["state_file"]) if cfg["state_file"] else Store()
        store.load()
        report_disabled_components(cfg, store)
        j = judge if judge is not None else (
            Judge(cfg["judge"], proxy.client, base_dir) if cfg["judge"]["enabled"] else None)
        if j is not None:
            ok, why = j.available()
            if not ok:
                store.alert("warning", "judge", "Judge unavailable", f"{why}; fail_mode={cfg['fail_mode']}")
        proxy.guard = Guard(cfg, store, j)

        async def autosave():
            while True:
                await asyncio.sleep(AUTOSAVE_SECONDS)
                store.save()
        saver = asyncio.create_task(autosave())
        try:
            yield
        finally:
            saver.cancel()
            store.save()
            await proxy.client.aclose()

    app = FastAPI(title="MCPGuard", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.token = token
    app.state.proxy = proxy
    port = int(port or cfg["listen"]["port"])
    origins = {f"http://{h}:{port}" for h in LOCAL_HOSTS} | set(cfg["dashboard"]["allowed_origins"])
    hosts = allowed_hosts(cfg, port)

    @app.middleware("http")
    async def guard_request(request: Request, call_next):
        if (request.headers.get("host") or "").lower() not in hosts:
            return JSONResponse({"detail": "host not allowed"}, status_code=403)
        origin = request.headers.get("origin")
        if origin is not None and origin not in origins:      # includes the opaque origin "null"
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        path = request.url.path
        if path.startswith("/api/"):
            supplied = request.headers.get("x-mcpguard-token")
            if supplied is None and path == "/api/events":    # EventSource cannot send headers
                supplied = request.query_params.get("token")
            if not token_matches(supplied, token):
                return JSONResponse({"detail": "missing or invalid dashboard token"}, status_code=401)
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    @app.get("/healthz")
    async def healthz():
        """Liveness: the proxy is up and its pipeline is loaded (no token, no upstream calls)."""
        ready = proxy.guard is not None
        return JSONResponse({"status": "ok" if ready else "starting"}, status_code=200 if ready else 503)

    legacy_sse.register(app, proxy)
    streamable.register(app, proxy)
    dashboard.register(app, proxy)
    if STATIC.is_dir():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
