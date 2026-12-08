from mcpguard.config import Config
from mcpguard.store import Store


def test_defaults_are_secure():
    c = Config({})
    assert c["mode"] == "enforce"
    assert c["fail_mode"] == "closed"
    assert c["strict_args"] is True


def test_deep_merge_and_server_override():
    c = Config({"judge": {"model": "x"}, "servers": {"a": {"upstream": "u", "mode": "monitor"}}})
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
