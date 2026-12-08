"""Information-flow control between tool outputs and tool inputs.

A lightweight, deterministic take on the capability/flow idea of CaMeL and
Progent, applied at the protocol boundary instead of inside the agent:

- Tools carry labels from config (`labels:` globs and per-policy `labels`):
  `source_private` (returns private data), `source_untrusted` (returns
  third-party content), `sink` (sends data out).
- When a private source returns data (or any output contains a secret),
  the proxy remembers k-character shingles of it. A later call whose
  arguments contain one of those shingles -- in any normalised or decoded
  view -- is an exfiltration attempt if the call goes to a sink or to a
  different server than the one the data came from. It is blocked.
- Seeing an injection in a tool output taints the flow state; sinks then
  need operator confirmation (configurable).

The state is proxy-wide by default because one local MCPGuard serves one
agent across several servers; cross-server flows are the MCP-specific case.
With `flow.shared_path`, separate MCPGuard processes (stdio mode runs one per
server) share this state through a locked append-only file (_SharedLog). Each
record carries a timestamp; records older than `ttl` are ignored, a file idle
for longer than `ttl` is truncated at startup, and the file is compacted
(expired records dropped) when it grows past COMPACT_AT_BYTES.

Fail closed on capacity: a text is shingled whole; if the index would exceed
MAX_SHINGLES, or the shared file MAX_SHARED_BYTES, the state is marked as
overflowed and every sink call, and every call to another server than the one
whose data overflowed, needs operator confirmation.
Limitations: shingles shorter than k are not tracked; paraphrased or
summarised data is not detected (the agent can re-encode in ways we do not
decode); labels are configuration, not inferred.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Iterator

from . import normalize
from .canonical import walk_strings
from .config import Config, glob_match
from .scanner import Finding
from .store import atomic_write, file_lock

if TYPE_CHECKING:
    from .session import Session

log = logging.getLogger("mcpguard.flow")

MAX_SHINGLES = 2_000_000          # ~200 MB of index; beyond it the state overflows (fail closed)
MAX_SHARED_BYTES = 64 << 20       # shared file size beyond which shingles are no longer shared
COMPACT_AT_BYTES = 32 << 20       # compact (drop expired records) once the shared file is this big
DEFAULT_TTL = 43_200              # seconds (12 h): one working session; matches flow.ttl_seconds
_READ_CHUNK = 1 << 20

Source = tuple[str, str]          # (server, tool or other source name)


# ======================================================================== policy

def labels(cfg: Config, server_id: str, tool: str) -> set[str]:
    """Flow labels of a tool: from policies and from the `labels` globs."""
    out = set(cfg.labels(server_id, tool))
    for pat, labs in (cfg.get("labels") or {}).items():
        if glob_match(server_id, tool, pat):
            out.update(labs)
    return out


def record_output(cfg: Config, fs: FlowState, server_id: str, source: str, texts: Iterable[str],
                  findings: list[Finding], output_labels: set[str] | None = None) -> None:
    """Update the flow state from one output of `source`: a tool name, whose labels are looked
    up, or another source (e.g. `resources/read:<uri>`) whose `output_labels` are given."""
    labs = labels(cfg, server_id, source) if output_labels is None else output_labels
    texts = list(texts)
    has_secret = any(f.kind in ("secret", "canary") for f in findings)
    if "source_private" in labs or has_secret:
        fs.add_taint("private", server_id, source)
        for t in texts:
            fs.add_private(t, server_id, source)
    if "source_untrusted" in labs:
        fs.add_taint("untrusted", server_id, source)
    if any(f.kind in ("injection", "hidden") and f.severity in ("medium", "high") for f in findings):
        fs.add_taint("injection", server_id, source)


def check_call(cfg: Config, s: Session, tool: str, args) -> tuple[str, str, str] | None:
    """None to continue, or (block|confirm, reason, kind).

    `block_copy_to_sink` blocks private data copied into a sink; `block_copy_cross_server`
    blocks private data copied into another server's tool (unset or null: same as
    `block_copy_to_sink`)."""
    fs: FlowState = s.flow
    fs.sync()
    f = cfg["flow"]
    sink = "sink" in labels(cfg, s.server_id, tool)
    to_sink = f.get("block_copy_to_sink", True)
    cross = f.get("block_copy_cross_server")
    cross = to_sink if cross is None else cross

    def disallowed(src: Source) -> bool:
        return (sink and to_sink) or (cross and src[0] != s.server_id)

    if (sink and to_sink) or cross:
        bad = [x for x in fs.copied_from(args) if disallowed(x)]
        if bad:
            srv, t = sorted(bad)[0]
            return ("block", f"arguments contain data returned by `{t}` on server `{srv}` "
                             f"(private source -> {'sink' if sink else 'other server'})", "flow_copy")
    if fs.overflow and (sink or any(srv != s.server_id for srv in fs.overflow)):
        return ("confirm", f"private data from {sorted(fs.overflow)} exceeded the flow tracking capacity, so "
                           f"copies cannot be ruled out; this call needs confirmation", "flow_overflow")
    if not sink:
        return None
    if "injection" in fs.taint and f.get("confirm_sink_after_injection", True):
        return ("confirm", "a tool output in this session contained a prompt injection; sink calls need "
                           "confirmation", "flow_injection")
    if "private" in fs.taint and f.get("confirm_sink_after_private", False):
        return ("confirm", "private data was read in this session; sink calls need confirmation", "flow_private")
    if "untrusted" in fs.taint and f.get("confirm_sink_after_untrusted", False):
        return ("confirm", "untrusted content was read in this session; sink calls need confirmation",
                "flow_untrusted")
    return None


# ======================================================================== state

def _h(s: str) -> int:
    """Stable 64-bit hash (Python's hash() is randomised per process)."""
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big")


@dataclass
class FlowState:
    """Taint labels and an index of private-data shingles. With `shared_path`, the state is
    also written to and read from a _SharedLog, so cross-server flows are seen across the
    MCPGuard processes (one per stdio server) that share it."""
    k: int = 24
    shared_path: str | None = None
    ttl: float = DEFAULT_TTL
    taint: set = field(default_factory=set)              # private | untrusted | injection
    shingles: dict = field(default_factory=dict)         # hash -> bit mask of sources (see _bit)
    overflow: set = field(default_factory=set)           # servers whose private data was not fully tracked
    _srcs: list = field(default_factory=list)            # bit index -> (server, tool)
    _src_bit: dict = field(default_factory=dict)         # (server, tool) -> bit mask
    _log: _SharedLog | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.shared_path:
            self._log = _SharedLog(self.shared_path, self.ttl)

    # ---- updates
    def add_taint(self, label: str, server_id: str, tool: str) -> None:
        self.taint.add(label)
        self._share({"t": "taint", "label": label, "server": server_id, "tool": tool})

    def add_private(self, text: str, server_id: str, tool: str) -> None:
        """Remember every k-character shingle of `text` (the whole text: no prefix limit)."""
        self.sync()
        t = normalize.match_form(text)
        if len(t) < self.k:
            return
        hashes = (_h(t[i:i + self.k]) for i in range(len(t) - self.k + 1))
        new = self._index(hashes, (server_id, tool), share=True)
        if new:
            self._share({"t": "shingles", "server": server_id, "tool": tool, "h": new})
        self.sync()  # skip past our own records

    # ---- query
    def copied_from(self, args) -> set[Source]:
        """Sources whose private data appears in `args` (any view, any split): every source of
        every matching shingle."""
        self.sync()
        if not self.shingles:
            return set()
        strings = [s for p, s in walk_strings(args)]
        strings.append("".join(strings))
        acc = 0
        for s in strings:
            for view in normalize.views(s):
                v = normalize.match_form(view)
                for i in range(len(v) - self.k + 1):
                    acc |= self.shingles.get(_h(v[i:i + self.k]), 0)
        return self._decode(acc)

    # ---- sharing
    def sync(self) -> None:
        """Apply the records other processes appended since the last sync."""
        if self._log is None:
            return
        for rec in self._log.read_new():
            if rec["t"] == "taint":
                self.taint.add(rec["label"])
            elif rec["t"] == "overflow":
                self._mark_overflow(rec["server"], share=False)
            else:
                self._index(rec["h"], (rec["server"], rec["tool"]), share=False)

    def _share(self, rec: dict) -> None:
        if self._log is not None and not self._log.append(rec):
            self.overflow.add(rec["server"])

    # ---- index internals: one shingle can belong to several sources (no first-writer wins)
    def _bit(self, src: Source) -> int:
        if src not in self._src_bit:
            self._src_bit[src] = 1 << len(self._srcs)
            self._srcs.append(src)
        return self._src_bit[src]

    def _decode(self, mask: int) -> set[Source]:
        return {src for i, src in enumerate(self._srcs) if mask >> i & 1}

    def _mark_overflow(self, server_id: str, share: bool = True) -> None:
        if server_id not in self.overflow:
            log.warning("flow: tracking capacity exceeded for data from `%s`; sinks need confirmation", server_id)
        self.overflow.add(server_id)
        if share:
            self._share({"t": "overflow", "server": server_id})

    def _index(self, hashes: Iterable[int], src: Source, share: bool) -> list[int]:
        """Add shingle hashes for `src`; returns those new for this source. Stops and marks
        the overflow when the index is full."""
        bit, new = self._bit(src), []
        for h in hashes:
            m = self.shingles.get(h, 0)
            if m & bit:
                continue
            if not m and len(self.shingles) >= MAX_SHINGLES:
                self._mark_overflow(src[0], share=share)
                break
            self.shingles[h] = m | bit
            new.append(h)
        return new


# ======================================================================== shared log

def _valid_record(rec) -> bool:
    if not isinstance(rec, dict) or not isinstance(rec.get("ts"), (int, float)):
        return False
    if not (isinstance(rec.get("server"), str) and isinstance(rec.get("tool", ""), str)):
        return False
    t = rec.get("t")
    if t == "taint":
        return isinstance(rec.get("label"), str) and isinstance(rec.get("tool"), str)
    if t == "shingles":
        h = rec.get("h")
        return isinstance(h, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in h)
    return t == "overflow"


@contextlib.contextmanager
def _locked(path: str, exclusive: bool) -> Iterator[int]:
    """Open `path` and lock it. Retries if the file was replaced (compacted) while waiting
    for the lock, so nobody writes to an unlinked inode."""
    while True:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            with file_lock(fd, exclusive):
                try:
                    current = os.stat(path).st_ino == os.fstat(fd).st_ino
                except FileNotFoundError:
                    current = False
                if current:
                    yield fd
                    return
        finally:
            os.close(fd)


def _read_from(fd: int, offset: int) -> bytes:
    os.lseek(fd, offset, os.SEEK_SET)
    chunks = []
    while chunk := os.read(fd, _READ_CHUNK):
        chunks.append(chunk)
    return b"".join(chunks)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


class _SharedLog:
    """A JSONL file of timestamped records shared by several processes under a file lock.
    `append` adds one record; `read_new` returns the valid, unexpired records appended since
    the previous call (by anyone, this process included)."""

    def __init__(self, path: str, ttl: float):
        self.path, self.ttl = path, ttl
        self._offset = 0
        self._ino: int | None = None
        self._expire_stale_file()

    def _expire_stale_file(self) -> None:
        """A file nobody wrote to within `ttl` belongs to a past run: start empty."""
        try:
            if time.time() - os.stat(self.path).st_mtime <= self.ttl:
                return
        except FileNotFoundError:
            return
        with _locked(self.path, exclusive=True) as fd:
            if time.time() - os.fstat(fd).st_mtime > self.ttl:
                os.ftruncate(fd, 0)

    def append(self, rec: dict) -> bool:
        """Append one record (stamped with `ts`). The whole line is written with os.write before
        unlocking; a previous writer's partial line is terminated first so it cannot swallow
        ours. False if the file is full even after compaction: a `shingles` record is then
        replaced by an `overflow` record for its server, and the caller must mark it too."""
        rec["ts"] = time.time()
        line = (json.dumps(rec, separators=(",", ":")) + "\n").encode()
        with _locked(self.path, exclusive=True) as fd:
            size = os.fstat(fd).st_size
            if size and _read_from(fd, size - 1)[:1] != b"\n":
                line = b"\n" + line
            if size + len(line) <= COMPACT_AT_BYTES:
                _write_all(fd, line)
                return True
            kept = self._live_records(fd)
            written_as_given = True
            if rec["t"] == "shingles" and len(kept) + len(line) > MAX_SHARED_BYTES:
                written_as_given = False
                line = (json.dumps({"t": "overflow", "server": rec["server"], "ts": rec["ts"]}) + "\n").encode()
            try:
                # Compaction: replace the file while holding the old file's lock. Other processes
                # see a new inode and re-read it from the start (see _locked, read_new).
                atomic_write(self.path, kept + line.lstrip(b"\n"))
            except PermissionError:  # Windows: cannot replace a file other processes hold open
                _write_all(fd, line)
            return written_as_given

    def read_new(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        with _locked(self.path, exclusive=False) as fd:
            st = os.fstat(fd)
            if st.st_ino != self._ino or st.st_size < self._offset:   # replaced or truncated
                self._ino, self._offset = st.st_ino, 0
            data = _read_from(fd, self._offset)
        end = data.rfind(b"\n") + 1
        self._offset += end
        return self._live(data[:end].splitlines())

    def _live_records(self, fd: int) -> bytes:
        """Valid, unexpired lines of the whole file (caller holds the lock)."""
        lines = _read_from(fd, 0).split(b"\n")
        return b"".join(raw + b"\n" for raw, _ in self._live_lines(lines))

    def _live(self, lines: list[bytes]) -> list[dict]:
        return [rec for _, rec in self._live_lines(lines)]

    def _live_lines(self, lines: list[bytes]) -> Iterator[tuple[bytes, dict]]:
        cutoff = time.time() - self.ttl
        for raw in lines:
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if _valid_record(rec) and rec["ts"] >= cutoff:
                yield raw, rec
