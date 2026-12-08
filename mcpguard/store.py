"""In-memory state with JSON persistence and an event bus for the dashboard.

Everything runs on one asyncio loop, so no in-process locks. Tool statuses:
  approved     exposed to the agent and callable
  pending      under evaluation (hidden in enforce mode)
  quarantined  hidden until an operator approves it
  blocked      hidden; operator decision or high-confidence detection

Security properties of persistence:
  - the state file is written atomically (unique temp file, fsync, os.replace) under an
    advisory lock on a sidecar `.lock` file, so concurrent writers never corrupt it;
  - a state file that cannot be parsed or has the wrong shape is never silently reset (that
    would un-block tools): it is kept as `<name>.corrupt-<time>`, a critical alert is raised
    and `integrity_lost` is set, which makes the gate require operator approval for every
    new or changed definition until the operator clears the flag.
"""
from __future__ import annotations

import asyncio
import contextlib
import heapq
import json
import logging
import os
import tempfile
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

log = logging.getLogger("mcpguard.store")

STATUSES = ("approved", "pending", "quarantined", "blocked")
CONFIRMATION_TTL = 900        # seconds; an operator answers within minutes, older requests are stale
MAX_CONFIRMATIONS = 256       # live (pending + approved) confirmations; a flood evicts the oldest
_LOCK_RETRY_S = 0.05          # Windows: back-off between attempts to take a byte-range lock


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextlib.contextmanager
def file_lock(fd: int, exclusive: bool = True) -> Iterator[None]:
    """Advisory lock on an open file descriptor for the duration of the `with` block.

    POSIX uses flock (shared or exclusive). Windows uses msvcrt.locking on the first byte,
    which has no shared mode, so every lock is exclusive there. Used by the state file, the
    shared flow file and the judge cache, so MCPGuard imports and runs on both platforms."""
    if os.name == "nt":  # pragma: no cover - exercised on Windows only
        import msvcrt
        while True:
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(_LOCK_RETRY_S)
        try:
            yield
        finally:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def lock_file(path: str | Path, exclusive: bool = True) -> Iterator[None]:
    """file_lock on a sidecar file (created mode 0600 if missing) for the `with` block."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        with file_lock(fd, exclusive):
            yield
    finally:
        os.close(fd)


def atomic_write(path: str | Path, data: bytes) -> None:
    """Replace `path` with `data` atomically: a unique temp file (mode 0600) in the same
    directory is written, fsynced and renamed over `path`, so readers see the old or the new
    content, never a mix. The temp file is removed if anything fails; the error propagates.
    Callers that may race with other writers hold a lock around it."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _valid_tool(key: str, rec) -> bool:
    return (isinstance(rec, dict) and isinstance(rec.get("name"), str)
            and isinstance(rec.get("server_id"), str) and rec.get("status") in STATUSES
            and key == f"{rec['server_id']}:{rec['name']}"
            and isinstance(rec.get("hash", ""), str) and isinstance(rec.get("approved_hash", ""), (str, type(None))))


def _validated(data) -> dict:
    """The persisted state if it has the expected shape; ValueError naming the defect otherwise."""
    if not isinstance(data, dict):
        raise ValueError("top level is not an object")
    tools, alerts, stats = data.get("tools", {}), data.get("alerts", []), data.get("stats", {})
    if not isinstance(tools, dict) or not all(_valid_tool(k, v) for k, v in tools.items()):
        raise ValueError("`tools` is not a map of valid tool records")
    if not isinstance(alerts, list) or not all(isinstance(a, dict) and isinstance(a.get("severity"), str)
                                               and isinstance(a.get("timestamp"), str) for a in alerts):
        raise ValueError("`alerts` is not a list of alerts")
    if not isinstance(stats, dict) or not all(isinstance(v, int) for v in stats.values()):
        raise ValueError("`stats` is not a map of counters")
    if not isinstance(data.get("integrity_lost", False), (bool, str)):
        raise ValueError("`integrity_lost` has the wrong type")
    return data


class Store:
    def __init__(self, path: str | Path | None = None, max_alerts: int = 1000):
        self.path = Path(path) if path else None
        self.max_alerts = max_alerts
        self.tools: dict[str, dict] = {}          # "server:name" -> record
        # Critical alerts live in their own buffer so a flood of warnings cannot evict them.
        self._critical: deque[dict] = deque(maxlen=max_alerts)
        self._other: deque[dict] = deque(maxlen=max_alerts)
        self.confirmations: dict[str, dict] = {}  # id -> live confirmation (pending | approved)
        self._conf_by_fp: dict[str, str] = {}     # fingerprint -> id
        self._conf_expiry: dict[str, float] = {}  # id -> time.monotonic() deadline
        self.stats: dict[str, int] = {
            "messages_total": 0, "messages_blocked": 0, "tools_registered": 0,
            "alerts_total": 0, "responses_redacted": 0,
        }
        # False, or the reason the persisted state could not be trusted (see module docstring).
        self.integrity_lost: bool | str = False
        self._subs: set[asyncio.Queue] = set()

    # ---------- persistence ----------
    def _locked(self, exclusive: bool):
        assert self.path is not None
        return lock_file(self.path.with_name(self.path.name + ".lock"), exclusive)

    def load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            with self._locked(exclusive=False):
                raw = self.path.read_bytes()
            data = _validated(json.loads(raw))
        except (OSError, UnicodeDecodeError, ValueError) as e:  # JSONDecodeError is a ValueError
            self._quarantine_state_file(f"{type(e).__name__}: {e}")
            return
        self.tools = data.get("tools", {})
        for a in data.get("alerts", [])[-self.max_alerts:]:
            self._buffer(a).append(a)
        self.stats.update(data.get("stats", {}))
        self.integrity_lost = data.get("integrity_lost", False)

    def _quarantine_state_file(self, why: str) -> None:
        """Keep an untrusted state file for inspection and fail closed (no auto-approval)."""
        kept = self.path.with_name(f"{self.path.name}.corrupt-{int(time.time())}")
        with contextlib.suppress(OSError):
            os.replace(self.path, kept)
        self.integrity_lost = f"state file unreadable ({why}); kept as {kept.name}"
        log.error("state file %s: %s", self.path, self.integrity_lost)
        self.alert("critical", "store", "State file corrupt: manual approval enforced",
                   f"{self.integrity_lost}. Every new or changed tool needs operator approval until the "
                   f"flag is cleared.")

    def clear_integrity_flag(self) -> None:
        """Operator acknowledgement after a corrupt state file; auto-approval resumes."""
        self.integrity_lost = False
        self.save()

    def _persisted(self) -> dict:
        return {"tools": self.tools, "alerts": self.alerts, "stats": self.stats,
                "integrity_lost": self.integrity_lost}

    def save(self) -> None:
        """Atomic, locked write: readers see the old or the new file, never a mix."""
        if not self.path:
            return
        data = json.dumps(self._persisted(), indent=1).encode()
        with self._locked(exclusive=True):
            atomic_write(self.path, data)

    def snapshot(self) -> dict:
        self._prune_confirmations()
        return json.loads(json.dumps({
            "tools": self.tools, "alerts": self.alerts, "stats": self.stats,
            "confirmations": {k: v for k, v in self.confirmations.items() if v["status"] == "pending"},
            "integrity_lost": self.integrity_lost,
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

    def set_status(self, key: str, status: str, approved_hash: str | None = None, by: str = "operator") -> bool:
        """Set a tool's status. `by` records who decided: an operator's block or quarantine is
        sticky across definition changes (see gate). Operator decisions are persisted at once."""
        rec = self.tools.get(key)
        if rec is None or status not in STATUSES:
            return False
        rec["status"] = status
        rec["status_by"] = by
        if status == "approved":
            rec["approved_hash"] = approved_hash or rec.get("hash")
        self.publish({"type": "tool", "tool": rec})
        if by == "operator":
            self.save()
        return True

    # ---------- alerts ----------
    @property
    def alerts(self) -> list[dict]:
        """All retained alerts, oldest first (up to max_alerts critical + max_alerts others)."""
        return list(heapq.merge(self._critical, self._other, key=lambda a: a["timestamp"]))

    def _buffer(self, a: dict) -> deque:
        return self._critical if a.get("severity") == "critical" else self._other

    def alert(self, severity: str, detector: str, title: str, detail: str = "",
              server_id: str | None = None, tool_name: str | None = None, meta: dict | None = None) -> dict:
        a = {"id": str(uuid.uuid4()), "timestamp": now(), "severity": severity, "detector": detector,
             "server_id": server_id, "tool_name": tool_name, "title": title, "detail": detail,
             "meta": meta or {}}
        self._buffer(a).append(a)
        self.stats["alerts_total"] += 1
        self.publish({"type": "alert", "alert": a})
        return a

    def clear_alerts(self) -> None:
        self._critical.clear()
        self._other.clear()

    # ---------- confirmations ----------
    def _drop_confirmation(self, cid: str) -> None:
        c = self.confirmations.pop(cid, None)
        self._conf_expiry.pop(cid, None)
        if c is not None and self._conf_by_fp.get(c["fingerprint"]) == cid:
            del self._conf_by_fp[c["fingerprint"]]

    def _prune_confirmations(self) -> None:
        t = time.monotonic()
        for cid in [cid for cid, exp in self._conf_expiry.items() if exp <= t]:
            self._drop_confirmation(cid)

    def _live(self, fingerprint: str) -> dict | None:
        cid = self._conf_by_fp.get(fingerprint)
        if cid is None:
            return None
        if self._conf_expiry[cid] <= time.monotonic():
            self._drop_confirmation(cid)
            return None
        return self.confirmations[cid]

    def request_confirmation(self, fingerprint: str, info: dict) -> dict:
        """A pending confirmation for this exact call (deduplicated by fingerprint). Expires after
        CONFIRMATION_TTL; at most MAX_CONFIRMATIONS are live, the oldest is evicted first."""
        c = self._live(fingerprint)
        if c is not None and c["status"] == "pending":
            return c
        self._prune_confirmations()
        while len(self.confirmations) >= MAX_CONFIRMATIONS:
            self._drop_confirmation(next(iter(self.confirmations)))
        c = {"id": uuid.uuid4().hex[:12], "fingerprint": fingerprint, "status": "pending",
             "created": now(), **info}
        self.confirmations[c["id"]] = c
        self._conf_by_fp[fingerprint] = c["id"]
        self._conf_expiry[c["id"]] = time.monotonic() + CONFIRMATION_TTL
        self.publish({"type": "confirmation", "confirmation": c})
        return c

    def resolve_confirmation(self, cid: str, approve: bool) -> bool:
        """Operator decision. A denial is final and dropped; an approval is usable once, within
        CONFIRMATION_TTL of the approval."""
        c = self.confirmations.get(cid)
        if not c or c["status"] != "pending" or self._conf_expiry[cid] <= time.monotonic():
            return False
        if not approve:
            c["status"] = "denied"
            self._drop_confirmation(cid)
            return True
        c["status"] = "approved"
        self._conf_expiry[cid] = time.monotonic() + CONFIRMATION_TTL
        return True

    def consume_confirmation(self, fingerprint: str) -> bool:
        """True (once) if the operator approved this exact call and the approval has not expired."""
        c = self._live(fingerprint)
        if c is None or c["status"] != "approved":
            return False
        c["status"] = "used"
        self._drop_confirmation(c["id"])
        return True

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
