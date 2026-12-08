"""stdio transport: MCPGuard wraps the server command.

The MCP client launches `mcpguard stdio --server <id>` instead of the server; MCPGuard launches
the real server as a subprocess and relays newline-delimited JSON-RPC in both directions through
the Guard pipeline. stdout is reserved for protocol messages; all logs go to stderr.

Each stdio server runs in its own MCPGuard process; the flow state (taint and private-data
shingles) is shared between those processes through `flow.shared_path`. The default is
flow_state.<client pid>.jsonl next to the config: every stdio server launched by the same MCP
client process (one agent run) shares it, and an unrelated later run starts clean.

Security and robustness properties:
  - a malformed line (not UTF-8, not JSON, too deep, longer than the cap) gets a JSON-RPC parse
    error and is skipped; the relay keeps running and memory per line is bounded;
  - when either side closes, the other is torn down: on client EOF the server gets
    CHILD_EXIT_GRACE seconds to exit, then SIGTERM, then SIGKILL, so MCPGuard always exits;
  - SIGTERM / SIGHUP stop the relay cleanly (the server is stopped and state saved);
  - the server starts from a minimal environment (see child_env): it does not inherit the
    dashboard token or the judge's API key.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Awaitable, Callable, Iterator, Mapping

from . import wire
from .config import Config
from .judge import Judge
from .pipeline import Guard, report_disabled_components
from .store import Store

log = logging.getLogger("mcpguard.stdio")
CHILD_EXIT_GRACE = 5.0          # after client EOF: time for the server to exit on its own (MCP spec: stdin close)
CHILD_TERM_GRACE = 3.0          # after SIGTERM, before SIGKILL
DRAIN_SECONDS = 1.0             # after the server exits: time to relay what it wrote last
EXIT_INTERNAL_ERROR = 70        # EX_SOFTWARE: a relay loop failed unexpectedly
STOP_SIGNALS = tuple(getattr(signal, n) for n in ("SIGTERM", "SIGHUP") if hasattr(signal, n))

# Variables a server may need to run at all (locale, paths, temp dirs, Windows system dirs).
# Everything else, notably API keys and MCPGUARD_TOKEN, must be passed explicitly via
# servers.<id>.env (values) or servers.<id>.inherit_env (names).
SAFE_ENV = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TERM", "TZ", "TMPDIR", "TEMP", "TMP",
    "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "WINDIR", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
})
SAFE_ENV_PREFIXES = ("LC_",)


def child_env(cfg: Config, scfg: Mapping, environ: Mapping[str, str] = os.environ) -> dict[str, str]:
    """Environment for the wrapped server: SAFE_ENV + LC_* + `inherit_env` names from our
    environment, minus the dashboard token and the judge key, then `env` values from config."""
    names = SAFE_ENV | {str(n) for n in scfg.get("inherit_env") or []}
    secrets = {cfg["dashboard"]["token_env"], cfg["judge"].get("api_key_env")}
    env = {k: v for k, v in environ.items()
           if (k in names or k.startswith(SAFE_ENV_PREFIXES)) and k not in secrets}
    env.update({str(k): str(v) for k, v in (scfg.get("env") or {}).items()})
    return env


def shared_flow_path(base_dir: Path, client_pid: int | None = None) -> Path:
    """Flow file shared by the stdio servers of one agent run: keyed by the parent pid (the MCP
    client that launched them), so taint does not carry over to unrelated runs."""
    return base_dir / f"flow_state.{client_pid or os.getppid()}.jsonl"


def exit_status(returncode: int) -> int:
    """A child killed by signal n (returncode -n) maps to the shell convention 128+n."""
    return 128 - returncode if returncode < 0 else returncode


async def read_line(reader: asyncio.StreamReader) -> bytes | None:
    """Next line (b"" at EOF), or None if it was longer than the reader's limit.

    An over-long line is discarded up to and including its newline without buffering it whole.
    """
    try:
        return await reader.readuntil(b"\n")
    except asyncio.IncompleteReadError as e:
        return e.partial
    except asyncio.LimitOverrunError as e:
        await reader.read(e.consumed)
    while True:
        try:
            await reader.readuntil(b"\n")
            return None
        except asyncio.IncompleteReadError:
            return None
        except asyncio.LimitOverrunError as e:
            await reader.read(max(e.consumed, 1))


def parse_line(line: bytes):
    """JSON from a line; ValueError covers bad UTF-8 and bad JSON, RecursionError deep nesting."""
    try:
        return json.loads(line)
    except RecursionError as e:
        raise ValueError("nesting too deep") from e


async def stop_child(child: asyncio.subprocess.Process, grace: float) -> int:
    """Close the server's stdin, wait `grace` s, then SIGTERM, then SIGKILL. Returns its returncode."""
    if child.stdin is not None and not child.stdin.is_closing():
        child.stdin.close()
    try:
        return await asyncio.wait_for(child.wait(), grace)
    except asyncio.TimeoutError:
        pass
    try:
        child.terminate()
        return await asyncio.wait_for(child.wait(), CHILD_TERM_GRACE)
    except ProcessLookupError:
        return await child.wait()
    except asyncio.TimeoutError:
        log.warning("server ignored SIGTERM; killing it")
        try:
            child.kill()
        except ProcessLookupError:
            pass
        return await child.wait()


class Line:
    """Serialised writes of one JSON message per line (ASCII-escaped: a lone surrogate cannot crash it)."""

    def __init__(self, write, drain=None):
        self.write, self.drain, self.lock = write, drain, asyncio.Lock()

    async def send(self, msg) -> None:
        data = (wire.dumps(msg) + "\n").encode("ascii")
        async with self.lock:
            self.write(data)
            if self.drain:
                await self.drain()

    async def send_all(self, msgs: list) -> None:
        for m in msgs:
            await self.send(m)


def parse_error(message: str) -> dict:
    return wire.error(None, wire.PARSE_ERROR, message)


async def relay(reader: asyncio.StreamReader, handle: Callable[[object], Awaitable[None]],
                on_bad_line: Callable[[bytes | None], Awaitable[None]]) -> None:
    """Pass each JSON line of `reader` to `handle` until EOF. A line that is too long (None) or
    not JSON goes to `on_bad_line` instead; blank lines are skipped."""
    while (line := await read_line(reader)) != b"":
        if line is None:
            await on_bad_line(None)
            continue
        if not line.strip():
            continue
        try:
            msg = parse_line(line)
        except ValueError:
            await on_bad_line(line)
            continue
        await handle(msg)


@contextlib.contextmanager
def stop_signals(loop: asyncio.AbstractEventLoop, on_signal: Callable[[int], None]) -> Iterator[None]:
    """Route SIGTERM/SIGHUP to `on_signal` while the block runs (where the platform allows it)."""
    installed = []
    for sig in STOP_SIGNALS:
        try:
            loop.add_signal_handler(sig, on_signal, sig)
            installed.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):   # Windows / not the main thread
            pass
    try:
        yield
    finally:
        for sig in installed:
            loop.remove_signal_handler(sig)


def _embedded_dashboard(cfg: Config, base_dir: Path, guard: Guard, port: int):
    """A uvicorn server for the dashboard, sharing `guard`. Raises TokenError before it starts."""
    import uvicorn

    from .app import create_app, dashboard_banner

    class EmbeddedServer(uvicorn.Server):
        # Signals belong to the relay (see stop_signals), not uvicorn: newer uvicorn captures them
        # in capture_signals(), older releases in install_signal_handlers().
        @contextlib.contextmanager
        def capture_signals(self):
            yield

        def install_signal_handlers(self) -> None:
            pass

    app = create_app(cfg, base_dir, guard=guard, port=port)
    log.warning("%s", dashboard_banner(f"http://127.0.0.1:{port}/", app.state.token, cfg))
    return EmbeddedServer(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False))


async def run(cfg: Config, server_id: str, command: list[str], base_dir: Path,
              stdin: asyncio.StreamReader | None = None, stdout_write=None,
              dashboard_port: int | None = None) -> int:
    """Relay until either side closes or SIGTERM/SIGHUP; returns the exit status (see exit_status)."""
    scfg = cfg.server(server_id) or {}
    limit = cfg["limits"]["max_message_bytes"]     # longest accepted line, either direction
    loop = asyncio.get_running_loop()
    client = wire.http_client()
    state_file = cfg["state_file"]
    store = Store(base_dir / f"{Path(state_file).stem}.{server_id}.json") if state_file else Store()
    store.load()
    report_disabled_components(cfg, store)
    judge = Judge(cfg["judge"], client, base_dir) if cfg["judge"]["enabled"] else None
    if cfg["flow"]["scope"] == "global" and not cfg["flow"]["shared_path"]:
        # one process per stdio server: share flow state through a file so cross-server
        # exfiltration is still visible (see flow.FlowState), scoped to the launching client
        cfg["flow"]["shared_path"] = str(shared_flow_path(base_dir))
    guard = Guard(cfg, store, judge)
    session = guard.new_session(server_id)
    dashboard = _embedded_dashboard(cfg, base_dir, guard, dashboard_port) if dashboard_port else None

    child = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE,
                                                 stdout=asyncio.subprocess.PIPE, stderr=None,
                                                 env=child_env(cfg, scfg), limit=limit, cwd=scfg.get("cwd"))
    if stdin is None:
        stdin = asyncio.StreamReader(limit=limit)
        await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(stdin), sys.stdin)
    if stdout_write is None:
        def stdout_write(b: bytes):
            sys.stdout.buffer.write(b)
            sys.stdout.buffer.flush()
    to_client = Line(stdout_write)
    to_server = Line(child.stdin.write, child.stdin.drain)

    async def from_client(msg) -> None:
        fwd, reply = await guard.from_client(session, msg)
        await to_server.send_all(fwd)
        await to_client.send_all(reply)

    async def from_server(msg) -> None:
        out, back = await guard.from_server(session, msg)
        await to_client.send_all(out)
        await to_server.send_all(back)

    async def bad_client_line(line: bytes | None) -> None:
        await to_client.send(parse_error("parse error: message too long" if line is None else "parse error"))

    async def bad_server_line(line: bytes | None) -> None:
        if line is None:
            store.alert("warning", "transport", "Over-long line on server stdout dropped",
                        f"longer than {limit} bytes", server_id)
        else:
            store.alert("warning", "transport", "Non-JSON line on server stdout",
                        line[:wire.ALERT_EXCERPT_CHARS].decode(errors="replace"), server_id)

    async def supervise() -> int:
        c_task = asyncio.create_task(relay(stdin, from_client, bad_client_line))
        s_task = asyncio.create_task(relay(child.stdout, from_server, bad_server_line))
        tasks.extend((c_task, s_task))
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        failed = [t for t in done if not t.cancelled() and t.exception() is not None
                  and not isinstance(t.exception(), (BrokenPipeError, ConnectionResetError))]
        for t in failed:
            log.error("stdio relay failed", exc_info=t.exception())
            store.alert("critical", "transport", "stdio relay failed; stopping", repr(t.exception()), server_id)
        code = await stop_child(child, CHILD_EXIT_GRACE if not failed else 0)
        await asyncio.wait([s_task], timeout=DRAIN_SECONDS)
        return EXIT_INTERNAL_ERROR if failed else exit_status(code)

    tasks: list[asyncio.Task] = []
    main = asyncio.current_task()
    received: list[int] = []

    def on_signal(signum: int) -> None:
        received.append(signum)
        main.cancel()

    dash_task = asyncio.create_task(dashboard.serve()) if dashboard else None
    with stop_signals(loop, on_signal):
        try:
            return await supervise()
        except asyncio.CancelledError:
            if not received:
                raise
            main.uncancel()
            log.warning("received signal %s; stopping the server", received[0])
            await stop_child(child, 0)
            return 128 + received[0]
        finally:
            for t in tasks:
                t.cancel()
            if child.returncode is None:         # e.g. KeyboardInterrupt: never leave the server running
                await stop_child(child, 0)
            if dashboard:
                dashboard.should_exit = True
                await asyncio.wait([dash_task], timeout=CHILD_TERM_GRACE)
            store.save()
            await client.aclose()
