"""Per-session proxy state, independent of the transport, and the Streamable HTTP session table."""
from __future__ import annotations

import logging
import time
import uuid
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger("mcpguard")

MAX_PENDING = 4096     # requests in flight per session and direction; far above any real concurrency
PENDING_TTL = 3600     # seconds; a request unanswered this long is forgotten
MAX_SESSIONS = 1024               # stored Streamable HTTP sessions per proxy; a local agent opens a handful
SESSION_IDLE_SECONDS = 3600       # a session unused for an hour is dropped (client re-initialises)
STATELESS_WINDOW_SECONDS = 3600   # requests without a known session share a call counter per server per hour


class PendingRequests(dict):
    """Session.rid(id) -> (method, params) of requests in flight, bounded in size and age, so a
    peer that never answers cannot grow memory.

    A request evicted here makes its late response "unsolicited", which the pipeline drops in
    enforce mode: eviction fails closed. Entries are pruned on insertion, oldest first
    (insertion order is age order because a re-used id is moved to the end)."""

    def __init__(self) -> None:
        super().__init__()
        self._born: dict[str, float] = {}

    def __setitem__(self, key: str, value) -> None:
        now = time.monotonic()
        self.pop(key, None)
        while self and (len(self) >= MAX_PENDING or now - self._born[next(iter(self))] > PENDING_TTL):
            if len(self) >= MAX_PENDING:
                log.warning("more than %d requests in flight in one session; forgetting the oldest", MAX_PENDING)
            self.pop(next(iter(self)))
        super().__setitem__(key, value)
        self._born[key] = now

    def pop(self, key, *default):
        self._born.pop(key, None)
        return super().pop(key, *default)


@dataclass
class Session:
    server_id: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # Client requests in flight. Lets the pipeline classify server responses by what was asked,
    # not by their shape.
    pending: PendingRequests = field(default_factory=PendingRequests)
    # Server requests forwarded to the client: only answers to these go upstream.
    server_pending: PendingRequests = field(default_factory=PendingRequests)
    call_counts: Counter = field(default_factory=Counter)
    flow: object = None  # flow.FlowState, shared proxy-wide by default

    @staticmethod
    def rid(msg_id) -> str:
        """JSON-RPC ids may be str or int; normalise for dict keys."""
        return f"{type(msg_id).__name__}:{msg_id}"

    def forget(self, msg_id) -> None:
        """Stop tracking a client request (cancelled, or answered by MCPGuard itself)."""
        self.pending.pop(self.rid(msg_id), None)


class SessionTable:
    """Streamable HTTP sessions keyed by (server id, Mcp-Session-Id).

    Security property: client-chosen ids cannot create state and memory is bounded. A session is
    stored only when the upstream issues its id in answer to `initialize`; the least recently used
    session is evicted past MAX_SESSIONS and idle ones after SESSION_IDLE_SECONDS. Requests with no
    known session (stateless protocol, rotated or forged ids) share one call counter per
    (server, STATELESS_WINDOW_SECONDS window), so `max_calls_per_session` still binds them.
    """

    def __init__(self, max_sessions: int = MAX_SESSIONS, idle_seconds: float = SESSION_IDLE_SECONDS,
                 window_seconds: float = STATELESS_WINDOW_SECONDS, clock: Callable[[], float] = time.monotonic):
        self.max_sessions, self.idle, self.window, self.clock = max_sessions, idle_seconds, window_seconds, clock
        self._sessions: OrderedDict[tuple[str, str], tuple[Session, float]] = OrderedDict()
        self._windows: dict[str, tuple[int, Counter]] = {}

    def __len__(self) -> int:
        return len(self._sessions)

    def get(self, server_id: str, sid: str | None) -> Session | None:
        self._expire()
        entry = self._sessions.get((server_id, sid)) if sid else None
        if entry is None:
            return None
        self._sessions[(server_id, sid)] = (entry[0], self.clock())
        self._sessions.move_to_end((server_id, sid))
        return entry[0]

    def add(self, server_id: str, sid: str, s: Session) -> None:
        """Store `s` under the id the upstream issued, dropping any older key that pointed to it."""
        if s.id != sid:
            self._sessions.pop((server_id, s.id), None)
        s.id = sid
        self._sessions[(server_id, sid)] = (s, self.clock())
        self._sessions.move_to_end((server_id, sid))
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def pop(self, server_id: str, sid: str | None) -> None:
        if sid:
            self._sessions.pop((server_id, sid), None)

    def window_counts(self, server_id: str) -> Counter:
        """The call counter shared by session-less requests to `server_id` in the current window."""
        idx = int(self.clock() // self.window)
        cur = self._windows.get(server_id)
        if cur is None or cur[0] != idx:
            cur = (idx, Counter())
            self._windows[server_id] = cur
        return cur[1]

    def _expire(self) -> None:
        cutoff = self.clock() - self.idle
        while self._sessions:
            key, (_, last) = next(iter(self._sessions.items()))
            if last >= cutoff:
                break
            del self._sessions[key]
