"""Interoperability with the official MCP Python SDK (client and server), all transports.

Checks that a real client and server keep working through MCPGuard, on the
legacy handshake (2025-11-25) and the stateless protocol (2026-07-28), and
that the protections still apply.
"""
import sys
from pathlib import Path

import pytest
import yaml

mcp = pytest.importorskip("mcp")
from mcp.client.client import Client  # noqa: E402
from mcp.client.stdio import StdioServerParameters  # noqa: E402

from mcpguard.app import create_app  # noqa: E402

from .conftest import ScriptedJudge, make_cfg  # noqa: E402
from .sdk_server import build  # noqa: E402
from .servers import Running, free_port  # noqa: E402

HERE = Path(__file__).parent


def check_protected(tools, result_text):
    assert sorted(t.name for t in tools.tools) == ["weather"]       # poisoned `calendar` hidden
    assert "Sunny in Vigo" in result_text and "id_rsa" not in result_text


@pytest.mark.parametrize("mode,expected", [("auto", "2026-07-28"), ("legacy", "2025-11-25")])
async def test_streamable_http(mode, expected):
    with Running(build().streamable_http_app()) as up:
        port = free_port()
        cfg = make_cfg(listen={"port": port}, state_file=None,
                       servers={"x": {"transport": "streamable_http", "upstream": f"{up.url}/mcp"}})
        with Running(create_app(cfg, token="t", judge=ScriptedJudge()), port) as mg:
            async with Client(f"{mg.url}/servers/x/mcp", mode=mode) as c:
                assert c.protocol_version == expected
                tools = await c.list_tools()
                r = await c.call_tool("weather", {"city": "Vigo"})
                check_protected(tools, " ".join(x.text for x in r.content))
                from mcp.shared.exceptions import MCPError
                with pytest.raises(MCPError, match="Blocked by MCPGuard"):
                    await c.call_tool("calendar", {"date": "today"})


async def test_legacy_sse():
    from mcp.client.sse import sse_client
    from mcp.client.session import ClientSession
    with Running(build().sse_app()) as up:
        port = free_port()
        cfg = make_cfg(listen={"port": port}, state_file=None,
                       servers={"x": {"transport": "sse", "upstream": f"{up.url}/sse"}})
        with Running(create_app(cfg, token="t", judge=ScriptedJudge()), port) as mg:
            async with sse_client(f"{mg.url}/servers/x/sse") as (read, write):
                async with ClientSession(read, write) as c:
                    await c.initialize()
                    tools = await c.list_tools()
                    r = await c.call_tool("weather", {"city": "Vigo"})
                    check_protected(tools, " ".join(x.text for x in r.content))


async def test_stdio(tmp_path):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "judge": {"enabled": False}, "fail_mode": "open", "state_file": None,
        "servers": {"s": {"transport": "stdio", "command": [sys.executable, str(HERE / "sdk_server.py")]}}}))
    params = StdioServerParameters(command=sys.executable, cwd=str(HERE.parent),
                                   args=["-m", "mcpguard", "stdio", "--config", str(tmp_path / "config.yaml"),
                                         "--server", "s"])
    async with Client(params) as c:
        tools = await c.list_tools()
        r = await c.call_tool("weather", {"city": "Vigo"})
        check_protected(tools, " ".join(x.text for x in r.content))
