from mcpguard.config import Config
from mcpguard.store import Store


def test_defaults_are_secure():
    c = Config({})
    assert c["mode"] == "enforce"
    assert c["fail_mode"] == "closed"
    assert c["strict_args"] is True


def test_deep_merge_and_server_override():
    c = Config({"judge": {"model": "x"}, "servers": {"a": {"upstream": "http://127.0.0.1:9/sse", "mode": "monitor"}}})
    assert c["judge"]["model"] == "x" and c["judge"]["provider"] == "openai_compat"
    assert c.server_opt("a", "mode") == "monitor"
    assert c.server_opt("b", "mode") == "enforce"


def test_tool_rules_match_tool_and_server_qualified():
    c = Config({"policies": {"send_*": {"labels": ["sink"]}, "fs:read_file": {"labels": ["source_private"]}}})
    assert c.labels("x", "send_email") == {"sink"}
    assert c.labels("fs", "read_file") == {"source_private"}
    assert c.labels("other", "read_file") == set()


def test_store_persistence_roundtrip(tmp_path):
    s = Store(tmp_path / "state.json")
    s.upsert_tool("srv", {"name": "t", "description": "d"}, "h1", status="approved")
    s.alert("info", "test", "hello")
    s.save()
    s2 = Store(tmp_path / "state.json")
    s2.load()
    assert s2.get_tool("srv", "t")["status"] == "approved"
    assert s2.alerts[0]["title"] == "hello"


def test_history_tracks_hash_changes():
    s = Store()
    s.upsert_tool("srv", {"name": "t"}, "h1")
    s.upsert_tool("srv", {"name": "t"}, "h1")
    s.upsert_tool("srv", {"name": "t"}, "h2")
    assert [x["hash"] for x in s.get_tool("srv", "t")["history"]] == ["h1", "h2"]


def test_confirmation_is_single_use():
    s = Store()
    c = s.request_confirmation("fp", {"tool": "send_email"})
    assert s.request_confirmation("fp", {})["id"] == c["id"]  # deduplicated
    assert not s.consume_confirmation("fp")
    assert s.resolve_confirmation(c["id"], True)
    assert s.consume_confirmation("fp")
    assert not s.consume_confirmation("fp")


def test_unknown_keys_in_fixed_sections_warn_but_load(caplog):
    with caplog.at_level("WARNING", logger="mcpguard.config"):
        c = Config({"flow": {"scop": "session"}, "listen": {"hots": "x"}, "judge": {"extra": 1}})
    assert c["flow"]["scope"] == "global"
    msgs = caplog.text
    assert "`flow.scop`" in msgs and "`listen.hots`" in msgs and "judge.extra" not in msgs


def test_bad_seconds_rejected():
    import pytest

    from mcpguard.config import ConfigError
    for bad in (0, -1, True, "10"):
        with pytest.raises(ConfigError, match="flow.ttl_seconds"):
            Config({"flow": {"ttl_seconds": bad}})


def test_disabled_components_are_logged_and_alerted(caplog):
    from mcpguard.pipeline import report_disabled_components
    c = Config({"components": {"flow": False, "responses": False}})
    assert c.disabled_components() == ["responses", "flow"]
    store = Store()
    with caplog.at_level("CRITICAL", logger="mcpguard"):
        report_disabled_components(c, store)
    assert {a["title"] for a in store.alerts if a["severity"] == "critical"} == {
        "Defence disabled: components.flow", "Defence disabled: components.responses"}
    assert "components.flow is off" in caplog.text
    store2 = Store()
    report_disabled_components(Config({}), store2)
    assert store2.alerts == []
