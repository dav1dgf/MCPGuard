"""Command line.

  python -m mcpguard serve [--config config.yaml]
      HTTP proxy (legacy SSE and Streamable HTTP servers) + dashboard.

  python -m mcpguard stdio --server ID [--config config.yaml] [--dashboard-port N] [-- command args...]
      Wrap a stdio MCP server. The command comes from `servers.ID.command` unless given after `--`.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from .config import Config


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="mcpguard")
    sub = ap.add_subparsers(dest="cmd")
    sp = sub.add_parser("serve")
    sp.add_argument("--config", default="config.yaml")
    st = sub.add_parser("stdio")
    st.add_argument("--config", default="config.yaml")
    st.add_argument("--server", required=True)
    st.add_argument("--dashboard-port", type=int)
    args = ap.parse_args(argv or ["serve"])

    cfg_path = Path(args.config).resolve()
    base = cfg_path.parent
    load_dotenv(base / ".env")
    cfg = Config.load(cfg_path)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.cmd == "stdio":
        scfg = cfg.server(args.server) or {}
        command = extra or scfg.get("command")
        if not command:
            ap.error(f"no command for stdio server `{args.server}` (set servers.{args.server}.command or pass -- cmd)")
        if isinstance(command, str):
            command = [command] + list(scfg.get("args") or [])
        from .stdio import run
        return asyncio.run(run(cfg, args.server, command, base, dashboard_port=args.dashboard_port))

    import uvicorn
    from .app import create_app
    app = create_app(cfg, base)
    host, port = cfg["listen"]["host"], int(cfg["listen"]["port"])
    print(f"MCPGuard dashboard: http://{host}:{port}/#token={app.state.token}", file=sys.stderr)
    uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
