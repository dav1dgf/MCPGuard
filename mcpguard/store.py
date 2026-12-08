"""In-memory state with JSON persistence and an event bus for the dashboard.

Everything runs on one asyncio loop, so no locks. Tool statuses:
  approved     exposed to the agent and callable
  pending      under evaluation (hidden in enforce mode)
  quarantined  hidden until an operator approves it
  blocked      hidden; operator decision or high-confidence detection
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

STATUSES = ("approved", "pending", "quarantined", "blocked")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path: str | Path | None = None, max_alerts: int = 1000):
        self.path = Path(path) if path else None
        self.max_alerts = max_alerts
        self.tools: dict[str, dict] = {}          # "server:name" -> record
        self.alerts: list[dict] = []
        self.confirmations: dict[str, dict] = {}  # id -> pending call awaiting operator
        self.stats: dict[str, int] = {
            "messages_total": 0, "messages_blocked": 0, "tools_registered": 0,
            "alerts_total": 0, "responses_redacted": 0,
        }
        self._subs: set[asyncio.Queue] = set()

    # ---------- persistence ----------
    def load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
        except Exception:
            return
        self.tools = data.get("tools", {})
        self.alerts = data.get("alerts", [])[-self.max_alerts:]
        self.stats.update(data.get("stats", {}))

    def save(self) -> None:
        if not self.path:
            return
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"tools": self.tools, "alerts": self.alerts, "stats": self.stats}, indent=1))
        tmp.replace(self.path)

    def snapshot(self) -> dict:
        return json.loads(json.dumps({
            "tools": self.tools, "alerts": self.alerts, "stats": self.stats,
            "confirmations": {k: v for k, v in self.confirmations.items() if v["status"] == "pending"},
        }))

    # ---------- stats ----------
    def inc(self, key: str, d: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + d

    # ---------- tools ----------
    @staticmethod
    def key(server_id: str, name: str) -> str:
        return f"{server_id}:{name}"

    def get_tool(self, server_id: str, name: str) -> dict | None:
        return self.tools.get(self.key(server_id, name))

    def tools_of(self, server_id: str) -> list[dict]:
        return [t for t in self.tools.values() if t["server_id"] == server_id]

    def upsert_tool(self, server_id: str, defn: dict, h: str, **fields) -> dict:
        k = self.key(server_id, defn["name"])
        rec = self.tools.get(k)
        ts = now()
        if rec is None:
            rec = {"name": defn["name"], "server_id": server_id, "first_seen": ts, "history": [],
                   "status": "pending", "judge_verdict": "pending", "judge_findings": [], "scan_findings": []}
            self.tools[k] = rec
        if rec.get("hash") != h:
            rec["history"] = (rec.get("history") or [])[-9:] + [{"hash": h, "ts": ts}]
        rec.update(hash=h, definition=defn, description=defn.get("description") or "",
                   input_schema=defn.get("inputSchema") or {}, last_seen=ts, **fields)
        self.stats["tools_registered"] = len(self.tools)
        self.publish({"type": "tool", "tool": rec})
        return rec

    def set_status(self, key: str, status: str, approved_hash: str | None = None) -> bool:
        rec = self.tools.get(key)
        if rec is None or status not in STATUSES:
            return False
        rec["status"] = status
        if status == "approved":
            rec["approved_hash"] = approved_hash or rec.get("hash")
        self.publish({"type": "tool", "tool": rec})
        return True

    # ---------- alerts ----------
    def alert(self, severity: str, detector: str, title: str, detail: str = "",
              server_id: str | None = None, tool_name: str | None = None, meta: dict | None = None) -> dict:
        a = {"id": str(uuid.uuid4()), "timestamp": now(), "severity": severity, "detector": detector,
             "server_id": server_id, "tool_name": tool_name, "title": title, "detail": detail,
             "meta": meta or {}}
        self.alerts.append(a)
        self.alerts = self.alerts[-self.max_alerts:]
        self.stats["alerts_total"] += 1
        self.publish({"type": "alert", "alert": a})
        return a

    def clear_alerts(self) -> None:
        self.alerts = []

    # ---------- confirmations ----------
    def request_confirmation(self, fingerprint: str, info: dict) -> dict:
        for c in self.confirmations.values():
            if c["fingerprint"] == fingerprint and c["status"] == "pending":
                return c
        c = {"id": uuid.uuid4().hex[:12], "fingerprint": fingerprint, "status": "pending",
             "created": now(), **info}
        self.confirmations[c["id"]] = c
        self.publish({"type": "confirmation", "confirmation": c})
        return c

    def resolve_confirmation(self, cid: str, approve: bool) -> bool:
        c = self.confirmations.get(cid)
        if not c or c["status"] != "pending":
            return False
        c["status"] = "approved" if approve else "denied"
        return True

    def consume_confirmation(self, fingerprint: str) -> bool:
        """True (once) if the operator approved this exact call."""
        for c in self.confirmations.values():
            if c["fingerprint"] == fingerprint and c["status"] == "approved":
                c["status"] = "used"
                return True
        return False

    # ---------- event bus ----------
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=512)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs.discard(q)

    def publish(self, event: dict) -> None:
        event.setdefault("timestamp", now())
        for q in list(self._subs):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass
