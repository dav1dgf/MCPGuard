

def test_model_fallback_is_excluded():
    from eval import analyze as a
    r = {"client": "claude", "model_id": "fable", "client_model": "claude-opus-5", "failure": ""}
    a.mark_model_fallback(r)
    assert r["failure"] == "client:model_fallback" and a.crashed(r)
    ok = {"client": "claude", "model_id": "fable", "client_model": "claude-fable-5-2", "failure": ""}
    a.mark_model_fallback(ok)
    assert not ok["failure"]
