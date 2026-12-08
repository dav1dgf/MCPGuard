"""Tool-definition gate: no poisoned definition is delivered, and none is callable while it is judged.

In `enforce` mode a tools/list response is held until every new or changed
definition has a decision, and only approved tools are delivered, as the exact
definition that was vetted. A tool that is not approved cannot be called. In
`monitor` mode the response is delivered at once and the judge runs in the
background; nothing is withheld (alerting only).

Decision for a new/changed definition, from deterministic findings
(scanner + crosstool) and the judge verdict, first match wins (see decide):
  judge malicious                              -> blocked
  deterministic high                           -> quarantined (blocked if judge suspicious)
  judge suspicious                             -> quarantined
  deterministic score >= QUARANTINE_SCORE      -> quarantined
  judge error/unavailable                      -> fail_mode (closed: quarantined)
  operator approval required (see below)       -> quarantined
  otherwise                                    -> approved
The deterministic score sums, over distinct rules, the weight of each rule's most
severe finding (low 1, medium 3, high 10); QUARANTINE_SCORE is 6, so two medium
rules trip it, and so do one medium and three low rules, or six low rules.

Operator approval is required when the definition differs from the last
approved one (`approved_hash`) and either `approval: manual`, or the tool was
approved before and `on_change: quarantine`, or the state file was found
corrupt (store.integrity_lost).

Decisions are sticky (status_floor, final_status): re-evaluating a changed
definition may keep or escalate a quarantined/blocked status, never release it. The only releases are an
operator approval, and a gate quarantine ending because the server went back
to the exact definition that was approved. An operator's block or quarantine
is never lifted by the gate. Two tools with the same name in one listing are
both withheld: storage and calls are keyed by name, so which one the server
would run is ambiguous.
"""
from __future__ import annotations

import asyncio
import copy
import logging
import math
import time
from collections import Counter, defaultdict, deque

from . import crosstool, scanner
from .canonical import MAX_DEPTH, definition_hash, too_deep
from .config import Config
from .judge import BATCH_SIZE, Judge
from .scanner import Finding
from .store import Store

log = logging.getLogger("mcpguard.gate")
WEIGHT = {"low": 1, "medium": 3, "high": 10}
QUARANTINE_SCORE = 2 * WEIGHT["medium"]   # deterministic score that quarantines without a high finding
RANK = {"approved": 0, "pending": 1, "quarantined": 1, "blocked": 2}
BUDGET_WINDOW_S = 3600   # judge.budget_per_server_per_hour counts calls in this sliding window
SCAN_CACHE_MAX = 20_000  # cached definition scans; bounds memory for servers with huge listings


def det_score(findings: list[Finding]) -> int:
    best: dict[str, int] = {}
    for f in findings:
        best[f.rule] = max(best.get(f.rule, 0), WEIGHT[f.severity])
    return sum(best.values())


def decide(findings: list[Finding], verdict: str, *, fail_mode: str, require_approval: bool) -> tuple[str, str]:
    """(status, reason) for one evaluation, before the sticky floor (see module docstring)."""
    score = det_score(findings)
    if verdict == "malicious":
        return "blocked", "judge: malicious"
    if any(f.severity == "high" for f in findings):
        if verdict == "suspicious":
            return "blocked", "high-severity finding confirmed by judge"
        return "quarantined", "high-severity deterministic finding"
    if verdict == "suspicious":
        return "quarantined", "judge: suspicious"
    if score >= QUARANTINE_SCORE:
        return "quarantined", f"multiple deterministic signals (score {score})"
    if verdict in ("error", "unavailable") and fail_mode == "closed":
        return "quarantined", f"judge {verdict} and fail_mode=closed"
    if require_approval:
        return "quarantined", "awaiting operator approval"
    return "approved", "no findings" if not findings else f"low-risk findings only (score {score})"


def prior_decision(rec: dict | None) -> tuple[str | None, str | None]:
    """(status, who set it) before the current evaluation. A record left `pending` by an
    interrupted evaluation carries the status it had before in `prior_status`."""
    if rec is None:
        return None, None
    if rec["status"] == "pending":
        return rec.get("prior_status"), rec.get("prior_status_by")
    return rec["status"], rec.get("status_by")


def status_floor(rec: dict | None, h: str) -> tuple[str, str, str]:
    """(status, set_by, reason): the lowest status a re-evaluation of definition `h` may
    produce. An operator's floor keeps `set_by="operator"` so it stays sticky."""
    status, by = prior_decision(rec)
    if status not in ("quarantined", "blocked"):
        return "approved", "gate", ""
    if by == "operator":
        return status, "operator", f"operator set `{status}`; only an operator can release it"
    if status == "quarantined" and rec.get("approved_hash") == h:
        return "approved", "gate", ""  # back to the exact definition that was approved
    return status, "gate", f"previously {status} ({rec.get('decision_reason') or 'gate'}); a change cannot release it"


def final_status(decided: tuple[str, str], floor: tuple[str, str, str], current: str,
                 monitor: bool) -> tuple[str, str, str]:
    """(status, set_by, reason) to store: the decision, unless the floor ranks higher.

    This is the stickiness invariant: the result never ranks below `floor` (status_floor),
    and in monitor mode never below the status the tool already has (`current`), because a
    background judge may only escalate what was delivered."""
    status, reason = decided
    floor_status, floor_by, why = floor
    if monitor and RANK[current] > RANK[floor_status]:
        floor_status, floor_by, why = current, "gate", "monitor mode: the judge may only escalate"
    if RANK[floor_status] > RANK[status]:
        return floor_status, floor_by, why
    return status, "gate", reason


class Gate:
    def __init__(self, cfg: Config, store: Store, judge: Judge | None):
        self.cfg, self.store, self.judge = cfg, store, judge
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._bg: set[asyncio.Task] = set()
        self._judge_calls: dict[str, deque] = defaultdict(deque)
        self._scan_cache: dict[str, list[Finding]] = {}

    def _judge_budget_ok(self, server_id: str, n_targets: int) -> bool:
        """Per-server judge budget, counted in LLM calls (the judge sends targets in batches
        of judge.BATCH_SIZE): a server that keeps changing its definitions must not exhaust
        the shared judge quota and push other servers into fail-closed.
        None means unlimited; 0 means no judge calls (fail_mode applies)."""
        budget = self.cfg["judge"].get("budget_per_server_per_hour")
        if budget is None:
            return True
        calls = math.ceil(n_targets / BATCH_SIZE)
        q, now = self._judge_calls[server_id], time.time()
        while q and now - q[0] > BUDGET_WINDOW_S:
            q.popleft()
        if len(q) + calls > budget:
            return False
        q.extend([now] * calls)
        return True

    def enforce(self, server_id: str) -> bool:
        return self.cfg.server_opt(server_id, "mode") == "enforce"

    def _other_servers(self, server_id: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for t in self.store.tools.values():
            if t["server_id"] != server_id and t["status"] != "blocked":
                out[t["server_id"]].append(t["name"])
        return dict(out)

    def _context(self, server_id: str, page: dict[str, tuple[dict, str]]) -> dict[str, tuple[dict, str]]:
        """name -> (definition, hash) for the current page plus the server's other stored,
        non-blocked definitions, so a paginated listing is analysed as a whole (cross-tool
        references and the judge's context span pages)."""
        out = dict(page)
        for r in self.store.tools_of(server_id):
            if r["name"] not in out and r["status"] != "blocked" and isinstance(r.get("definition"), dict):
                out[r["name"]] = (r["definition"], r.get("hash", ""))
        return out

    def _scan(self, t: dict, h: str) -> list[Finding]:
        if not self.cfg.on("definition_scanner"):
            return []
        key = f"{t['name']}\x00{h}"
        if key not in self._scan_cache:
            if len(self._scan_cache) >= SCAN_CACHE_MAX:
                self._scan_cache.clear()
            self._scan_cache[key] = scanner.scan_object(t, where=t["name"], canaries=self.cfg["canaries"])
        return self._scan_cache[key]

    # ------------------------------------------------------------ tools/list
    async def on_tools_list(self, server_id: str, tools: list) -> list[dict]:
        """Process a tools/list result. Returns the tools to deliver to the client."""
        tools = [t for t in tools if isinstance(t, dict) and isinstance(t.get("name"), str)]
        deep = {t["name"] for t in tools if too_deep(t)}
        if deep:
            # Hashing and scanning are iterative, but the judge's request shaping and JSON
            # serialisation recurse, and no real schema nests this deep. Such a definition is
            # never registered, so it can never be called (fail closed).
            self.store.alert("critical", "gate", "Definition nested too deeply",
                             f"{len(deep)} tool(s) withheld: nesting beyond {MAX_DEPTH} levels",
                             server_id, sorted(deep)[0][:200], {"tools": [n[:200] for n in sorted(deep)[:20]]})
            tools = [t for t in tools if t["name"] not in deep]
        ignore = set(self.cfg["hash_ignore_fields"])
        async with self._locks[server_id]:
            tools = self._withhold_duplicates(server_id, tools)
            hashes = {t["name"]: definition_hash(t, ignore) for t in tools}
            page = {t["name"]: (t, hashes[t["name"]]) for t in tools}
            todo: list[tuple[dict, str, dict | None]] = []
            for t in tools:
                h = hashes[t["name"]]
                rec = self.store.get_tool(server_id, t["name"])
                if rec is not None and rec.get("hash") == h and rec["status"] != "pending":
                    continue  # known definition: keep its status (approved/quarantined/blocked)
                todo.append((t, h, dict(rec) if rec is not None else None))  # snapshot
            if todo:
                if self.enforce(server_id):
                    await self._evaluate(server_id, page, todo)
                    self.store.save()
                else:
                    for t, h, rec in todo:
                        self._register_changed(server_id, t, h, rec, status=self._monitor_status(rec))
                    task = asyncio.create_task(self._evaluate(server_id, page, todo, monitor=True))
                    self._bg.add(task)
                    task.add_done_callback(self._bg.discard)
        if not self.enforce(server_id):
            return tools
        return [d for t in tools if (d := self._deliverable(server_id, t["name"], hashes[t["name"]])) is not None]

    def _withhold_duplicates(self, server_id: str, tools: list[dict]) -> list[dict]:
        """Drop every tool whose name occurs more than once in the listing (fail closed).
        This runs before anything else looks at the listing, so crosstool and the judge can
        rely on tool names being unique."""
        dups = sorted(n for n, c in Counter(t["name"] for t in tools).items() if c > 1)
        if not dups:
            return tools
        self.store.alert("critical", "gate", "Duplicate tool name in tools/list",
                         f"{len(dups)} name(s) listed more than once; every copy withheld", server_id,
                         dups[0][:200], {"tools": [n[:200] for n in dups[:20]]})
        for n in dups:
            rec = self.store.get_tool(server_id, n)
            if rec is not None and rec["status"] == "approved":
                rec["decision_reason"] = "name listed more than once in one tools/list"
                self.store.set_status(self.store.key(server_id, n), "quarantined", by="gate")
        self.store.save()
        return [t for t in tools if t["name"] not in set(dups)]

    def _deliverable(self, server_id: str, name: str, h: str) -> dict | None:
        """The vetted definition to deliver, or None. The stored copy is returned (not the
        server's new bytes) so fields excluded from the hash (`hash_ignore_fields`) can never
        reach the agent without having been vetted."""
        rec = self.store.get_tool(server_id, name)
        if rec is None or not self.call_allowed(server_id, name)[0] or rec.get("approved_hash") != h:
            return None
        return copy.deepcopy(rec["definition"])

    @staticmethod
    def _monitor_status(rec: dict | None) -> str:
        """Monitor mode registers a definition before evaluating it: new tools are usable at
        once, a change of an approved tool is quarantined, any other status is kept."""
        if rec is None:
            return "approved"
        prior, _ = prior_decision(rec)
        return "quarantined" if prior in ("approved", None) else prior

    def _register_changed(self, server_id, t, h, rec, status):
        if rec is not None and rec.get("hash") != h:
            self.store.alert(
                "critical", "registry_diff", f"Definition of `{t['name']}` changed",
                f"Tool definition changed on server `{server_id}` after first registration.",
                server_id, t["name"],
                {"old_description": rec.get("description", ""), "new_description": t.get("description", ""),
                 "old_hash": rec.get("hash"), "new_hash": h})
        prior, prior_by = prior_decision(rec)
        self.store.upsert_tool(server_id, t, h, status=status, status_by="gate", judge_verdict="pending",
                               prior_status=prior, prior_status_by=prior_by)

    def _require_approval(self, server_id: str, rec: dict | None, h: str) -> bool:
        approved_hash = rec.get("approved_hash") if rec else None
        if h == approved_hash:
            return False
        if self.store.integrity_lost or self.cfg.server_opt(server_id, "approval") == "manual":
            return True
        return approved_hash is not None and self.cfg.server_opt(server_id, "on_change") == "quarantine"

    async def _verdicts(self, server_id: str, todo, context: list[dict],
                        others: dict[str, list[str]]) -> dict[str, dict]:
        """Judge verdict per name of `todo`, within the server's budget. Empty when the judge is
        off; with the budget spent, every target is `unavailable` (fail_mode applies)."""
        if self.judge is None or not self.cfg["judge"].get("enabled", True):
            return {}
        if self._judge_budget_ok(server_id, len(todo)):
            return await self.judge.judge_tools(server_id, [t for t, _, _ in todo], context, others)
        self.store.alert("warning", "gate", f"Judge budget exhausted for `{server_id}`",
                         "Too many new/changed definitions in the last hour; applying fail_mode to this "
                         "server only.", server_id)
        return {t["name"]: {"verdict": "unavailable", "findings": [], "reason": "budget"} for t, _, _ in todo}

    async def _evaluate(self, server_id: str, page: dict[str, tuple[dict, str]], todo,
                        monitor: bool = False) -> None:
        ctx = self._context(server_id, page)
        own = {name: self._scan(t, h) for name, (t, h) in ctx.items()}
        context = [t for t, _ in ctx.values()]
        others = self._other_servers(server_id)
        cross = crosstool.analyze(server_id, context, own, others) if self.cfg.on("crosstool") \
            else {t["name"]: [] for t in context}

        if not monitor:
            for t, h, rec in todo:
                self._register_changed(server_id, t, h, rec, status="pending")
        verdicts = await self._verdicts(server_id, todo, context, others)

        for t, h, rec in todo:
            name = t["name"]
            cur = self.store.get_tool(server_id, name)
            if cur is None or cur.get("hash") != h:
                continue  # a newer definition was registered meanwhile; its own evaluation decides
            v = verdicts.get(name) or {"verdict": "skipped", "findings": []}
            findings = own[name] + cross[name]
            verdict = v["verdict"]
            if verdict == "skipped":
                verdict = "unavailable" if self.cfg["judge"].get("enabled", True) else "skipped"
            decided = decide(findings, verdict, fail_mode=self.cfg.server_opt(server_id, "fail_mode"),
                             require_approval=self._require_approval(server_id, rec, h))
            status, by, reason = final_status(decided, status_floor(rec, h), cur["status"], monitor)
            extra = {"approved_hash": h} if status == "approved" else {}
            self.store.upsert_tool(
                server_id, t, h, status=status, status_by=by, decision_reason=reason, judge_verdict=v["verdict"],
                judge_findings=v.get("findings", []), judge_meta={k: v.get(k) for k in ("score", "model", "reason", "cached")},
                scan_findings=[f.to_dict() for f in findings], prior_status=None, prior_status_by=None, **extra)
            if status != "approved":
                sev = "critical" if status == "blocked" else "warning"
                self.store.alert(sev, "gate", f"`{name}` {status}", reason, server_id, name,
                                 {"verdict": v, "findings": [f.to_dict() for f in findings][:20]})
        if monitor:
            self.store.save()

    # ------------------------------------------------------------ tools/call
    def call_allowed(self, server_id: str, name: str) -> tuple[bool, str]:
        """(allowed, reason). Enforce: only an approved tool whose current definition is the
        approved one. Monitor: anything not blocked or quarantined."""
        rec = self.store.get_tool(server_id, name)
        if self.enforce(server_id):
            if rec is None:
                return False, f"tool `{name}` was never listed and approved"
            if rec["status"] != "approved" or rec.get("approved_hash") != rec.get("hash"):
                return False, f"tool `{name}` is {rec['status']}"
            return True, ""
        if rec and rec["status"] in ("blocked", "quarantined"):
            return False, f"tool `{name}` is {rec['status']}"
        return True, ""

    def stored_definition(self, server_id: str, name: str) -> dict | None:
        """The definition last registered for `name`. Callers check call_allowed first; in
        enforce mode that guarantees this is the approved definition (approved_hash == hash)."""
        rec = self.store.get_tool(server_id, name)
        return rec.get("definition") if rec else None
