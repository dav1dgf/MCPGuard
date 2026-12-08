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
server) share this state through a locked append-only file.
Limitations: shingles shorter than k are not tracked; paraphrased or
summarised data is not detected (the agent can re-encode in ways we do not
decode); labels are configuration, not inferred.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Iterable

from . import normalize
from .config import Config
from .scanner import Finding, walk_strings

MAX_SHINGLES = 2_000_000
MAX_TEXT = 256_000


def _norm(text: str) -> str:
    return normalize.collapse_ws(normalize.clean(text)).casefold()


def _h(s: str) -> int:
    """Stable 64-bit hash (Python's hash() is randomised per process)."""
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


@dataclass
class FlowState:
    """Taint and private-data shingles. With `shared_path`, several MCPGuard
    processes (one per stdio server) share the state through an append-only
    JSONL file guarded by flock, so cross-server flows are seen across them."""
    k: int = 24
    shared_path: str | None = None
    taint: set = field(default_factory=set)              # private | untrusted | injection
    sources: list = field(default_factory=list)          # (label, server, tool)
    shingles: dict = field(default_factory=dict)         # hash -> (server, tool)
    _offset: int = 0

    # ---- shared file
    def _append(self, rec: dict) -> None:
        if not self.shared_path:
            return
        line = (json.dumps(rec, separators=(",", ":")) + "\n").encode()
        with open(self.shared_path, "ab") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.write(line)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def sync(self) -> None:
        """Load records appended by other processes since the last sync."""
        if not self.shared_path or not os.path.exists(self.shared_path):
            return
        with open(self.shared_path, "rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            try:
                f.seek(self._offset)
                data = f.read()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        end = data.rfind(b"\n") + 1
        self._offset += end
        for line in data[:end].splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("t") == "taint":
                self.taint.add(rec["label"])
                self.sources.append((rec["label"], rec["server"], rec["tool"]))
            elif rec.get("t") == "shingles":
                src = (rec["server"], rec["tool"])
                for h in rec["h"]:
                    self.shingles.setdefault(h, src)

    # ---- local + shared updates
    def add_taint(self, label: str, server_id: str, tool: str) -> None:
        self.taint.add(label)
        self.sources.append((label, server_id, tool))
        self._append({"t": "taint", "label": label, "server": server_id, "tool": tool})

    def add_private(self, text: str, server_id: str, tool: str) -> None:
        t = _norm(text[:MAX_TEXT])
        if len(t) < self.k or len(self.shingles) > MAX_SHINGLES:
            return
        new = []
        for i in range(len(t) - self.k + 1):
            h = _h(t[i:i + self.k])
            if h not in self.shingles:
                self.shingles[h] = (server_id, tool)
                new.append(h)
        if new:
            self._append({"t": "shingles", "server": server_id, "tool": tool, "h": new})
        if self.shared_path:
            self.sync()  # skip past our own records

    def copied_from(self, args) -> set[tuple[str, str]]:
        """Sources whose private data appears in `args` (any view, any split)."""
        self.sync()
        if not self.shingles:
            return set()
        strings = [s for p, s in walk_strings(args)]
        strings.append("".join(strings))
        hits: set[tuple[str, str]] = set()
        for s in strings:
            for view in normalize.views(s):
                v = _norm(view)
                for i in range(len(v) - self.k + 1):
                    src = self.shingles.get(_h(v[i:i + self.k]))
                    if src:
                        hits.add(src)
                        break
        return hits


def labels(cfg: Config, server_id: str, tool: str) -> set[str]:
    import fnmatch
    out = set(cfg.labels(server_id, tool))
    full = f"{server_id}:{tool}"
    for pat, labs in (cfg.get("labels") or {}).items():
        target = full if ":" in pat else tool
        if fnmatch.fnmatchcase(target.lower(), pat.lower()):
            out.update(labs)
    return out


def record_output(cfg: Config, fs: FlowState, server_id: str, tool: str, texts: Iterable[str],
                  findings: list[Finding]) -> None:
    labs = labels(cfg, server_id, tool)
    texts = list(texts)
    has_secret = any(f.kind in ("secret", "canary") for f in findings)
    if "source_private" in labs or has_secret:
        fs.add_taint("private", server_id, tool)
        for t in texts:
            fs.add_private(t, server_id, tool)
    if "source_untrusted" in labs:
        fs.add_taint("untrusted", server_id, tool)
    if any(f.kind in ("injection", "hidden") and f.severity in ("medium", "high") for f in findings):
        fs.add_taint("injection", server_id, tool)


def check_call(cfg: Config, s, tool: str, args) -> tuple[str, str, str] | None:
    """None to continue, or (block|confirm, reason, kind)."""
    fs: FlowState = s.flow
    fs.sync()
    f = cfg["flow"]
    labs = labels(cfg, s.server_id, tool)
    sink = "sink" in labs
    if f.get("block_copy_to_sink", True):
        src = fs.copied_from(args)
        bad = [x for x in src if sink or x[0] != s.server_id]
        if bad:
            srv, t = sorted(bad)[0]
            return ("block", f"arguments contain data returned by `{t}` on server `{srv}` "
                             f"(private source -> {'sink' if sink else 'other server'})", "flow_copy")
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
