import json

import pytest

from mcpguard import judge as J
from mcpguard.config import Config
from mcpguard.store import Store


class ScriptedJudge(J.Judge):
    """Judge whose verdicts come from a dict name -> verdict (default clean)."""

    def __init__(self, verdicts=None, delay=0.0, available=True):
        self.verdicts = verdicts or {}
        self.delay = delay
        self._available = available
        self.requests = []
        self.cfg = {"enabled": True}

    @property
    def model_id(self):
        return "scripted"

    def available(self):
        return (True, "") if self._available else (False, "no key")

    async def judge_tools(self, server_id, targets, context, other_servers=None):
        import asyncio
        self.requests.append([t["name"] for t in targets])
        if self.delay:
            await asyncio.sleep(self.delay)
        if not self._available:
            return {t["name"]: J.result("unavailable") for t in targets}
        return {t["name"]: J.result(self.verdicts.get(t["name"], "clean"), score=0) for t in targets}

    async def judge_content(self, text, where=""):
        return J.result(self.verdicts.get("__content__", "clean"))


@pytest.fixture
def store():
    return Store()


def make_cfg(**over):
    return Config(json.loads(json.dumps(over)))


def tool(name, desc="Does a thing.", props=None, **kw):
    return {"name": name, "description": desc,
            "inputSchema": {"type": "object", "properties": props or {"q": {"type": "string"}}}, **kw}
