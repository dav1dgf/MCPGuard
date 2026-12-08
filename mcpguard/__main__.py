"""Command line.

  mcpguard serve [--config config.yaml]
      HTTP proxy (legacy SSE and Streamable HTTP servers) + dashboard.

  mcpguard stdio --server ID [--config config.yaml] [--dashboard-port N] [-- command args...]
      Wrap a stdio MCP server. The command comes from `servers.ID.command` unless given after `--`.

`python -m mcpguard ...` is equivalent. Exit status: the wrapped server's (128+n if killed by
signal n) in stdio mode, 128+n when MCPGuard itself is stopped by SIGTERM/SIGHUP, 2 on a
configuration error.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from dotenv import load_dotenv

from .config import Config, ConfigError

SHUTDOWN_GRACE = 5   # seconds serve mode waits for open streams (SSE, dashboard) before closing them
EXIT_CONFIG_ERROR = 2


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="mcpguard")
    sub = ap.add_subparsers(dest="cmd")
    sp = sub.add_parser("serve", help="HTTP proxy and dashboard")
    sp.add_argument("--config", default="config.yaml")
    st = sub.add_parser("stdio", help="wrap a stdio MCP server")
    st.add_argument("--config", default="config.yaml")
    st.add_argument("--server", required=True)
    st.add_argument("--dashboard-port", type=int)
    args = ap.parse_args(argv or ["serve"])

    cfg_path = Path(args.config).resolve()
    base = cfg_path.parent
    load_dotenv(base / ".env")
    try:
        cfg = Config.load(cfg_path)
    except ConfigError as e:
        print(f"mcpguard: {e}", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    from .app import TokenError
    try:
        if args.cmd == "stdio":
            return run_stdio(ap, args, cfg, base, extra)
        return serve(cfg, base)
    except TokenError as e:
        print(f"mcpguard: {e}", file=sys.stderr)
        return EXIT_CONFIG_ERROR


def run_stdio(ap: argparse.ArgumentParser, args, cfg: Config, base: Path, extra: list[str]) -> int:
    scfg = cfg.server(args.server) or {}
    command = extra or scfg.get("command")
    if not command:
        ap.error(f"no command for stdio server `{args.server}` (set servers.{args.server}.command or pass -- cmd)")
    if isinstance(command, str):
        command = [command] + list(scfg.get("args") or [])
    from .stdio import run
    return asyncio.run(run(cfg, args.server, command, base, dashboard_port=args.dashboard_port))


def serve(cfg: Config, base: Path) -> int:
    """Run the HTTP proxy. SIGINT/SIGTERM (uvicorn) and SIGHUP stop it gracefully: open streams get
    SHUTDOWN_GRACE seconds, then the lifespan shutdown saves the state file."""
    import uvicorn
    from .app import create_app, dashboard_banner
    app = create_app(cfg, base)
    host, port = cfg["listen"]["host"], int(cfg["listen"]["port"])
    shown = f"[{host}]" if ":" in host else host
    print(dashboard_banner(f"http://{shown}:{port}/", app.state.token, cfg), file=sys.stderr)
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False,
                                           timeout_graceful_shutdown=SHUTDOWN_GRACE))
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, lambda *_: setattr(server, "should_exit", True))
    server.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
