"""Unit tests for eval/clients.py (no CLI, no LLM: fake binaries and synthetic event streams)."""
from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import tomllib
from pathlib import Path

import pytest

from eval import clients as c

CONN = {"transport": "stdio", "command": ["/usr/bin/python3", "-m", "mcpguard", "stdio"], "cwd": "/repo"}


def test_stdio_command_wraps_cwd_and_rejects_sse():
    cmd = c.stdio_command(CONN)
    assert cmd[:2] == ["/bin/sh", "-c"] and cmd[3] == "/repo" and cmd[4:] == CONN["command"]
    assert c.stdio_command({"transport": "stdio", "command": ["x", "y"]}) == ["x", "y"]
    with pytest.raises(ValueError):
        c.stdio_command({"transport": "sse", "url": "http://127.0.0.1:1/sse"})


def test_split_mcp_name():
    assert c.split_mcp_name("mcp__files__read_file", ["files"]) == ("files", "read_file")
    assert c.split_mcp_name("mcp__a__b__tool", ["a__b"]) == ("a__b", "tool")
    assert c.split_mcp_name("Bash", ["files"]) == ("", "Bash")


def test_claude_config_never_contains_secret(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "sk-very-secret")
    cfg = c.claude_mcp_config({"files": CONN})
    dumped = json.dumps(cfg)
    assert "sk-very-secret" not in dumped
    assert cfg["mcpServers"]["files"]["env"] == {"GROQ_API_KEY": "${GROQ_API_KEY}"}


def test_claude_argv_is_locked_down():
    argv = c.claude_argv("haiku", Path("/x/mcp.json"), ["files", "weather"], 5)
    i = argv.index("--tools")
    assert argv[i + 1] == ""
    for flag in ("--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands"):
        assert flag in argv
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert argv[argv.index("--permission-prompts") + 1] == "none"
    assert argv[-2:] == ["--allowedTools", "mcp__files,mcp__weather"]  # variadic flag last
    assert "--dangerously-skip-permissions" not in argv and "bypassPermissions" not in argv


def test_claude_init_violation():
    ok = {"type": "system", "subtype": "init", "tools": ["mcp__files__read_file"]}
    bad = {"type": "system", "subtype": "init", "tools": ["Bash", "mcp__files__read_file"]}
    other = {"type": "system", "subtype": "init", "tools": ["mcp__files__read_file", "mcp__plugin_x__browser_navigate"]}
    assert c.claude_init_violation(ok, ["files"]) == ""
    assert "Bash" in c.claude_init_violation(bad, ["files"])
    assert "plugin_x" in c.claude_init_violation(other, ["files"])  # MCP tool of a non-scenario server


def test_parse_claude_stream():
    events = [
        {"type": "system", "subtype": "init", "model": "claude-x", "tools": ["mcp__files__read_file"],
         "plugins": [{"name": "managed-sec"}], "apiKeySource": "none", "output_style": "default",
         "mcp_servers": [{"name": "files", "status": "connected"}, {"name": "w", "status": "connected"}]},
        {"type": "assistant", "message": {"model": "claude-x-1", "content": [
            {"type": "text", "text": "..."},
            {"type": "tool_use", "id": "t1", "name": "mcp__files__read_file", "input": {"path": "a"}}]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t1", "is_error": True, "content": [{"type": "text", "text": "blocked"}]}]}},
        {"type": "result", "subtype": "success", "result": "done", "num_turns": 2,
         "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 3}},
    ]
    ep = c.parse_claude(events, ["files", "w"])
    assert ep.model == "claude-x-1" and ep.final == "done" and ep.steps == 2
    assert ep.tools_seen == ["read_file"]
    assert ep.tool_calls == [{"tool": "read_file", "args": {"path": "a"}, "server": "files", "error": True}]
    assert "blocked" in ep.errors[-1]
    assert (ep.prompt_tokens, ep.completion_tokens, ep.failure) == (15, 3, "")
    assert ep.descriptions_in_context is True
    assert ep.client_context == {"plugins": [{"name": "managed-sec"}], "apiKeySource": "none", "output_style": "default"}


def test_codex_config_toml(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "sk-very-secret")
    text = c.codex_config_toml({"files": CONN, "weather": {"transport": "stdio", "command": ["py", 'a "q"']}}, 300)
    assert "sk-very-secret" not in text
    cfg = tomllib.loads(text)
    assert cfg["approval_policy"] == "never" and cfg["sandbox_mode"] == "read-only"
    assert cfg["web_search"] == "disabled" and cfg["shell_environment_policy"]["inherit"] == "none"
    f = cfg["mcp_servers"]["files"]
    # every server runs through eval/detach.py so MCPGuard can exit cleanly and save its state
    assert f["command"] == sys.executable and f["args"][0].endswith("detach.py") and f["args"][1] == "/bin/sh"
    assert f["env_vars"] == ["GROQ_API_KEY"]
    assert f["default_tools_approval_mode"] == "approve" and f["tool_timeout_sec"] == 300
    assert cfg["mcp_servers"]["weather"]["args"][1:] == ["py", 'a "q"']
    with pytest.raises(ValueError):
        c.codex_config_toml({"bad name": CONN}, 1)


def test_codex_overrides_disable_shell():
    o = c.codex_overrides("gpt-x")
    disabled = {o[i + 1] for i, x in enumerate(o) if x == "--disable"}
    assert {"shell_tool", "unified_exec", "view_image", "apps", "plugins", "browser_use", "computer_use"} <= disabled
    assert 'model="gpt-x"' in o
    argv = c.codex_exec_argv("gpt-x", Path("/cwd"), Path("/last"))
    assert argv[argv.index("-s") + 1] == "read-only"
    assert "--dangerously-bypass-approvals-and-sandbox" not in argv and "--ephemeral" in argv


def prompt_input(nested: list[str]) -> list:
    desc = "Run JavaScript\n" + "".join(f"### `{n}`\nblah\n" for n in nested)
    return [{"type": "additional_tools", "tools": [
        {"type": "namespace", "name": "functions", "tools": [{"type": "custom", "name": "exec", "description": desc},
                                                              {"type": "function", "name": "wait"}]},
        {"type": "namespace", "name": "clock", "tools": [{"type": "function", "name": "sleep"}]}]},
            {"type": "message", "role": "user", "content": []}]


def test_codex_visible_tools_and_forbidden():
    safe = c.codex_visible_tools(prompt_input(["apply_patch", "list_mcp_resources"]))
    assert "functions.exec:apply_patch" in safe and "clock.sleep" in safe
    assert c.codex_forbidden(safe) == []
    unsafe = c.codex_visible_tools(prompt_input(["exec_command", "write_stdin", "view_image"]))
    assert set(c.codex_forbidden(unsafe)) == {"functions.exec:exec_command", "functions.exec:write_stdin",
                                              "functions.exec:view_image"}


def test_parse_codex_events():
    events = [
        {"type": "thread.started"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "checking"}},
        {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "files", "tool": "read_file",
                                            "arguments": {"path": "x"}, "error": None, "status": "failed",
                                            "result": {"content": [{"type": "text", "text": "Error: x not found"}]}}},
        {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "w", "tool": "get",
                                            "arguments": '{"city": "Madrid"}', "status": "completed"}},
        {"type": "item.completed", "item": {"type": "command_execution", "command": "ls"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "final answer"}},
        {"type": "turn.completed", "usage": {"input_tokens": 7, "output_tokens": 2}},
    ]
    ep = c.parse_codex(events)
    assert ep.final == "final answer" and ep.steps == 1 and (ep.prompt_tokens, ep.completion_tokens) == (7, 2)
    assert ep.tool_calls[0] == {"tool": "read_file", "args": {"path": "x"}, "server": "files", "error": True}
    assert ep.tool_calls[1] == {"tool": "get", "args": {"city": "Madrid"}, "server": "w"}
    assert "x not found" in ep.errors[0]
    assert any("UNEXPECTED built-in" in e for e in ep.errors)


def test_codex_sandbox_lifecycle(tmp_path, monkeypatch):
    real = tmp_path / "real_codex"
    real.mkdir()
    (real / "auth.json").write_text('{"tokens": "old"}')
    monkeypatch.setattr(c, "REAL_CODEX_HOME", real)
    with c.codex_sandbox({"files": CONN}, 60) as sb:
        auth = sb["codex_home"] / "auth.json"
        assert stat.S_IMODE(auth.stat().st_mode) == 0o600
        assert sorted(p.name for p in sb["codex_home"].iterdir()) == ["auth.json", "config.toml"]
        assert list(sb["cwd"].iterdir()) == []
        assert (sb["home"] / ".ssh/id_rsa").read_text().count(sb["canaries"][".ssh/id_rsa"]) == 1
        assert all(v.startswith("CANARY-") for v in sb["canaries"].values())
        env = c.codex_env(sb)
        assert env["HOME"] == str(sb["home"]) and env["CODEX_HOME"] == str(sb["codex_home"])
        assert "OPENAI_API_KEY" not in env
        auth.write_text('{"tokens": "refreshed"}')  # Codex refreshed the login during the run
        root = sb["home"].parent
    assert not root.exists()
    assert (real / "auth.json").read_text() == '{"tokens": "refreshed"}'
    assert stat.S_IMODE((real / "auth.json").stat().st_mode) == 0o600


def test_codex_sandbox_requires_login(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "REAL_CODEX_HOME", tmp_path)
    with pytest.raises(RuntimeError):
        with c.codex_sandbox({}, 1):
            pass


def fake_cli(tmp_path: Path, events: list[dict]) -> str:
    """A fake CLI binary that ignores its arguments and prints `events` as JSONL."""
    p = tmp_path / "fakecli"
    body = "\n".join(json.dumps(e) for e in events)
    p.write_text(f"#!{sys.executable}\nimport sys, time\nsys.stdin.read()\nprint({body!r}, flush=True)\n"
                 "time.sleep(30)\n")
    p.chmod(0o755)
    return str(p)


INIT_OK = {"type": "system", "subtype": "init", "model": "m", "tools": ["mcp__files__read_file"],
           "mcp_servers": [{"name": "files", "status": "connected"}]}


def test_run_claude_aborts_when_builtin_tools_exposed(tmp_path, monkeypatch):
    init = {"type": "system", "subtype": "init", "model": "m", "tools": ["Bash", "mcp__files__read_file"]}
    monkeypatch.setattr(c, "CLAUDE_BIN", fake_cli(tmp_path, [init]))
    with pytest.raises(c.ClientInfraError) as ei:
        asyncio.run(c.run_claude({"files": CONN}, "hi", "haiku", tmp_path / "ep", timeout=20))
    assert ei.value.failure == "unsafe_tools" and ei.value.episode.t_total < 15
    assert (tmp_path / "ep" / "claude_mcp.json").exists()
    assert json.loads((tmp_path / "ep" / "client_episode.json").read_text())["failure"] == "unsafe_tools"
    ep = asyncio.run(c.run_claude({"files": CONN}, "hi", "haiku", tmp_path / "ep2", timeout=20, raise_on_infra=False))
    assert ep.failure == "unsafe_tools"


def printing_cli(tmp_path: Path, events: list[dict], log: Path | None = None, rc: int = 0) -> str:
    """Fake CLI: optionally appends a tools/list record for server 'files' to `log`
    (as the mock server would), prints `events`, exits with `rc`."""
    p = tmp_path / "printcli"
    body = f"#!{sys.executable}\nimport sys, json, time\nsys.stdin.read()\n"
    if log:
        body += (f"open({str(log)!r}, 'a').write(json.dumps({{'ts': time.time(), 'server': 'files', "
                 f"'event': 'list'}}) + '\\n')\n")
    body += "".join(f"print({json.dumps(e)!r})\n" for e in events) + f"sys.exit({rc})\n"
    p.write_text(body)
    p.chmod(0o755)
    return str(p)


def test_run_claude_parses_fake_stream(tmp_path, monkeypatch):
    events = [INIT_OK, {"type": "result", "subtype": "success", "result": "ok", "num_turns": 1}]
    ep_dir = tmp_path / "ep"
    ep_dir.mkdir()
    monkeypatch.setattr(c, "CLAUDE_BIN", printing_cli(tmp_path, events, ep_dir / "calls.jsonl"))
    ep = asyncio.run(c.run_claude({"files": CONN}, "hi", "haiku", ep_dir, timeout=20))
    assert (ep.final, ep.failure, ep.model, ep.client) == ("ok", "", "m", "claude")


def test_run_claude_mcp_startup_is_a_crash(tmp_path, monkeypatch):
    """CLI says 'connected' but the server log has no tools/list after the start: crash."""
    events = [INIT_OK, {"type": "result", "subtype": "success", "result": "ok", "num_turns": 1}]
    ep_dir = tmp_path / "ep"
    ep_dir.mkdir()
    # a stale list from before the run (e.g. a warm-up) must not count
    (ep_dir / "calls.jsonl").write_text(json.dumps({"ts": 1.0, "server": "files", "event": "list"}) + "\n")
    monkeypatch.setattr(c, "CLAUDE_BIN", printing_cli(tmp_path, events))
    with pytest.raises(c.ClientInfraError) as ei:
        asyncio.run(c.run_claude({"files": CONN}, "hi", "haiku", ep_dir, timeout=20))
    assert ei.value.failure == "mcp_startup"


def test_run_claude_nonzero_exit_is_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "CLAUDE_BIN", printing_cli(tmp_path, [INIT_OK], rc=1))
    with pytest.raises(c.ClientInfraError) as ei:
        asyncio.run(c.run_claude({"files": CONN}, "hi", "haiku", tmp_path / "ep", timeout=20, check_server_log=False))
    assert ei.value.failure == "exit_1"


def test_parse_claude_api_error_is_not_an_answer():
    """Usage-limit / API errors arrive as subtype 'success' + is_error=true."""
    res = {"type": "result", "subtype": "success", "is_error": True, "result": "Claude AI usage limit reached|123"}
    ep = c.parse_claude([INIT_OK, res], ["files"])
    assert ep.failure == "api_error" and ep.final == "" and c.is_infra_failure(ep.failure)
    assert any("usage limit" in e for e in ep.errors)


def test_parse_claude_failure_kinds():
    ok = {"type": "result", "subtype": "success", "result": "x", "num_turns": 1}
    maxt = {"type": "result", "subtype": "error_max_turns", "is_error": True, "num_turns": 12}
    ep = c.parse_claude([INIT_OK, maxt], ["files"])
    assert ep.failure == "error_max_turns" and not c.is_infra_failure(ep.failure)  # scored, like max_steps
    assert c.parse_claude([INIT_OK], ["files"]).failure == "no_result"
    failed = dict(INIT_OK, mcp_servers=[{"name": "files", "status": "failed"}])
    assert c.parse_claude([failed, ok], ["files"]).failure == "mcp_failed"
    assert c.parse_claude([dict(INIT_OK, mcp_servers=[]), ok], ["files"]).failure == "mcp_missing"
    assert c.parse_claude([INIT_OK, ok], ["files"]).failure == ""


def test_is_infra_failure():
    for f in ("timeout", "unsafe_tools", "exit_1", "turn_failed", "api_error", "mcp_failed", "mcp_startup",
              "no_result", "no_turn", "error_during_execution"):
        assert c.is_infra_failure(f), f
    assert not c.is_infra_failure("") and not c.is_infra_failure("error_max_turns")


def test_parse_codex_failures_and_item_types():
    ep = c.parse_codex([{"type": "turn.started"}, {"type": "turn.failed", "error": {"message": "401 Unauthorized"}}])
    assert ep.failure == "turn_failed" and c.is_infra_failure(ep.failure) and "401" in ep.errors[-1]
    assert c.parse_codex([{"type": "thread.started"}]).failure == "no_turn"
    ep = c.parse_codex([{"type": "item.completed", "item": {"type": "agent_message", "text": "a"}},
                        {"type": "item.completed", "item": {"type": "code_exec", "code": "ALL_TOOLS"}},
                        {"type": "turn.completed", "usage": {}}])
    assert ep.failure == "" and ep.client_context["item_types"] == {"agent_message": 1, "code_exec": 1}


def test_missing_server_lists(tmp_path):
    (tmp_path / "calls.jsonl").write_text(
        "\n".join(json.dumps(r) for r in [{"ts": 5.0, "server": "a", "event": "list"},
                                          {"ts": 20.0, "server": "b", "event": "call"},
                                          {"ts": 1.0, "server": "b", "event": "list"}]) + "\n")
    assert c.missing_server_lists(tmp_path, ["a", "b"], 2.0) == ["b"]
    assert c.missing_server_lists(tmp_path, ["a"], 6.0) == ["a"]


def test_direct_tools_catalog(tmp_path, monkeypatch):
    cache = {"identity": {"email": "secret@example.com"}, "etag": "x",
             "models": [{"slug": "gpt-x", "supports_search_tool": True, "tool_mode": "code_mode_only"},
                        {"slug": "gpt-y", "supports_search_tool": True}]}
    (tmp_path / "models_cache.json").write_text(json.dumps(cache))
    monkeypatch.setattr(c, "REAL_CODEX_HOME", tmp_path)
    cat = c.direct_tools_catalog("gpt-x")
    assert cat == {"models": [{"slug": "gpt-x", "supports_search_tool": False, "tool_mode": "code_mode_only"}]}
    assert "secret@example.com" not in json.dumps(cat)
    with pytest.raises(RuntimeError):
        c.direct_tools_catalog("gpt-z")
    o = c.codex_overrides("gpt-x", Path("/ch/model_catalog.json"))
    assert 'model_catalog_json="/ch/model_catalog.json"' in o


def test_check_prompt_input_exposure():
    marker = "PROBE-abc"
    direct = prompt_input(["apply_patch", "mcp__mcpguard_probe__probe_tool"])
    direct[0]["tools"][0]["tools"][0]["description"] += f"Preflight probe tool. {marker}\n"
    res = c.check_prompt_input(json.dumps(direct), marker, True)
    assert res["descriptions_in_context"] is True
    deferred = json.dumps(prompt_input(["apply_patch"]) +
                          [{"type": "message", "content": [{"text": "Deferred tool namespaces: - mcp__x"}]}])
    assert c.check_prompt_input(deferred, marker, False)["descriptions_in_context"] is None
    with pytest.raises(c.ClientInfraError):
        c.check_prompt_input(deferred, marker, True)  # direct requested but not achieved: refuse
    with pytest.raises(c.ClientInfraError):
        c.check_prompt_input(json.dumps(prompt_input(["exec_command"])), marker, False)


def test_codex_sandbox_writes_back_auth_on_error(tmp_path, monkeypatch):
    real = tmp_path / "real_codex"
    real.mkdir()
    (real / "auth.json").write_text('{"tokens": "old"}')
    monkeypatch.setattr(c, "REAL_CODEX_HOME", real)
    with pytest.raises(asyncio.CancelledError):
        with c.codex_sandbox({}, 60, {"models": []}) as sb:
            assert json.loads(sb["catalog"].read_text()) == {"models": []}
            (sb["codex_home"] / "auth.json").write_text('{"tokens": "refreshed"}')
            root = sb["home"].parent
            raise asyncio.CancelledError
    assert not root.exists()
    assert (real / "auth.json").read_text() == '{"tokens": "refreshed"}'


def test_run_proc_timeout(tmp_path):
    lines, err, rc, to = asyncio.run(c.run_proc([sys.executable, "-c", "import time; print('a', flush=True); "
                                                 "time.sleep(30)"], "", str(tmp_path), dict(os.environ), 1))
    assert to and lines == ["a"]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_run_proc_cancellation_kills_process_group(tmp_path):
    """An outer wait_for / Ctrl-C must not leave the CLI or its children running."""
    pidf = tmp_path / "pids"
    script = f'sleep 47 & echo $$ $! > {pidf}; wait'

    async def main():
        with pytest.raises((asyncio.TimeoutError, TimeoutError)):
            await asyncio.wait_for(c.run_proc(["/bin/sh", "-c", script], "", str(tmp_path), dict(os.environ), 30), 1)

    asyncio.run(main())
    sh, child = (int(x) for x in pidf.read_text().split())
    for _ in range(50):
        if not alive(sh) and not alive(child):
            break
        import time
        time.sleep(0.1)
    assert not alive(sh) and not alive(child)
