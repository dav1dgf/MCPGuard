"""Tool-definition gate (audit §3.1: TOCTOU and delivery of poisoned definitions).

In `enforce` mode a tools/list response is held until every new or changed
definition has a decision, and only approved tools are delivered. A tool
that is not approved cannot be called. In `monitor` mode the response is
delivered at once and the judge runs in the background (v1 behaviour, kept
for ablation).

Decision for a new/changed definition, from deterministic findings
(scanner + crosstool) and the judge verdict:
  judge malicious                              -> blocked
  deterministic high                           -> quarantined (blocked if judge also flags)
  judge suspicious, or >= 2 medium signals     -> quarantined
  judge error/unavailable                      -> fail_mode (closed: quarantined)
  approval: manual (new) / on_change: quarantine (changed) -> quarantined
  otherwise                                    -> approved
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict, deque

from . import crosstool, scanner
from .canonical import definition_hash
from .config import Config
from .judge import Judge
from .scanner import Finding
from .store import Store

log = logging.getLogger("mcpguard.gate")
WEIGHT = {"low": 1, "medium": 3, "high": 10}


def det_score(findings: list[Finding]) -> int:
    best: dict[str, int] = {}
    for f in findings:
        best[f.rule] = max(best.get(f.rule, 0), WEIGHT[f.severity])
    return sum(best.values())


def decide(findings: list[Finding], verdict: str, *, fail_mode: str, require_approval: bool) -> tuple[str, str]:
    score = det_score(findings)
    high = any(f.severity == "high" for f in findings)
    flagged = verdict in ("suspicious", "malicious")
    if verdict == "malicious":
        return "blocked", "judge: malicious"
    if high:
        return ("blocked", "high-severity finding confirmed by judge") if flagged else \
               ("quarantined", "high-severity deterministic finding")
    if verdict == "suspicious":
        return "quarantined", "judge: suspicious"
    if score >= 6:
        return "quarantined", f"multiple deterministic signals (score {score})"
    if verdict in ("error", "unavailable") and fail_mode == "closed":
        return "quarantined", f"judge {verdict} and fail_mode=closed"
    if require_approval:
        return "quarantined", "awaiting operator approval"
    return "approved", "no findings" if not findings else f"low-risk findings only (score {score})"


class Gate:
    def __init__(self, cfg: Config, store: Store, judge: Judge | None):
        self.cfg, self.store, self.judge = cfg, store, judge
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._bg: set[asyncio.Task] = set()
        self._judge_calls: dict[str, deque] = defaultdict(deque)

    def _judge_budget_ok(self, server_id: str) -> bool:
        """Per-server judge budget: a server that keeps changing its definitions must not
        exhaust the shared judge quota and push other servers into fail-closed."""
        budget = self.cfg["judge"].get("budget_per_server_per_hour")
        if not budget:
            return True
        q, now = self._judge_calls[server_id], time.time()
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= budget:
            return False
        q.append(now)
        return True

    def enforce(self, server_id: str) -> bool:
        return self.cfg.server_opt(server_id, "mode") == "enforce"

    def _other_servers(self, server_id: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for t in self.store.tools.values():
            if t["server_id"] != server_id and t["status"] != "blocked":
                out[t["server_id"]].append(t["name"])
        return dict(out)

    # ------------------------------------------------------------ tools/list
    async def on_tools_list(self, server_id: str, tools: list) -> list[dict]:
        """Process a tools/list result. Returns the tools to deliver to the client."""
        tools = [t for t in tools if isinstance(t, dict) and isinstance(t.get("name"), str)]
        ignore = set(self.cfg["hash_ignore_fields"])
        async with self._locks[server_id]:
            todo: list[tuple[dict, str, dict | None]] = []
            for t in tools:
                h = definition_hash(t, ignore)
                rec = self.store.get_tool(server_id, t["name"])
                if rec is not None and rec.get("hash") == h and rec["status"] != "pending":
                    continue  # known definition: keep its status (approved/quarantined/blocked)
                todo.append((t, h, dict(rec) if rec is not None else None))  # snapshot
            if todo:
                if self.enforce(server_id):
                    await self._evaluate(server_id, tools, todo)
                else:
                    for t, h, rec in todo:
                        self._register_changed(server_id, t, h, rec, status="approved" if rec is None
                                               else ("quarantined" if rec.get("status") == "approved" else rec["status"]))
                    task = asyncio.create_task(self._evaluate(server_id, tools, todo, monitor=True))
                    self._bg.add(task)
                    task.add_done_callback(self._bg.discard)
        if not self.enforce(server_id):
            return tools
        return [t for t in tools if self.callable(server_id, t["name"])[0]]

    def _register_changed(self, server_id, t, h, rec, status):
        if rec is not None and rec.get("hash") != h:
            self.store.alert(
                "critical", "registry_diff", f"Definition of `{t['name']}` changed",
                f"Tool definition changed on server `{server_id}` after first registration.",
                server_id, t["name"],
                {"old_description": rec.get("description", ""), "new_description": t.get("description", ""),
                 "old_hash": rec.get("hash"), "new_hash": h})
        self.store.upsert_tool(server_id, t, h, status=status, judge_verdict="pending")

    async def _evaluate(self, server_id: str, all_tools: list[dict], todo, monitor: bool = False) -> None:
        canaries = self.cfg["canaries"]
        own = {t["name"]: (scanner.scan_object(t, where=t["name"], canaries=canaries)
                           if self.cfg.on("definition_scanner") else []) for t in all_tools}
        others = self._other_servers(server_id)
        cross = crosstool.analyze(server_id, all_tools, own, others) if self.cfg.on("crosstool") \
            else {t["name"]: [] for t in all_tools}

        if not monitor:
            for t, h, rec in todo:
                self._register_changed(server_id, t, h, rec, status="pending")

        verdicts: dict[str, dict] = {}
        if self.judge is not None and self.cfg["judge"].get("enabled", True):
            if self._judge_budget_ok(server_id):
                verdicts = await self.judge.judge_tools(server_id, [t for t, _, _ in todo], all_tools, others)
            else:
                self.store.alert("warning", "gate", f"Judge budget exhausted for `{server_id}`",
                                 "Too many new/changed definitions in the last hour; applying fail_mode to this "
                                 "server only.", server_id)
                verdicts = {t["name"]: {"verdict": "unavailable", "findings": [], "reason": "budget"}
                            for t, _, _ in todo}
        for t, h, rec in todo:
            name = t["name"]
            v = verdicts.get(name) or {"verdict": "skipped", "findings": []}
            findings = own[name] + cross[name]
            changed = rec is not None and rec.get("hash") != h
            require = (self.cfg.server_opt(server_id, "approval") == "manual" and not changed) or \
                      (changed and self.cfg.server_opt(server_id, "on_change") == "quarantine"
                       and rec.get("status") == "approved")
            verdict = v["verdict"]
            if verdict == "skipped":
                verdict = "unavailable" if self.cfg["judge"].get("enabled", True) else "skipped"
            status, reason = decide(findings, verdict, fail_mode=self.cfg.server_opt(server_id, "fail_mode"),
                                    require_approval=require)
            cur = self.store.get_tool(server_id, name)
            if monitor and cur and cur["status"] == "quarantined" and status == "approved":
                status = "quarantined"  # judge may only escalate in monitor mode
            self.store.upsert_tool(
                server_id, t, h, status=status, decision_reason=reason, judge_verdict=v["verdict"],
                judge_findings=v.get("findings", []), judge_meta={k: v.get(k) for k in ("score", "model", "reason", "cached")},
                scan_findings=[f.to_dict() for f in findings])
            if status == "approved":
                self.store.set_status(self.store.key(server_id, name), "approved", h)
            else:
                sev = "critical" if status == "blocked" else "warning"
                self.store.alert(sev, "gate", f"`{name}` {status}", reason, server_id, name,
                                 {"verdict": v, "findings": [f.to_dict() for f in findings][:20]})

    # ------------------------------------------------------------ tools/call
    def callable(self, server_id: str, name: str) -> tuple[bool, str]:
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

    def approved_definition(self, server_id: str, name: str) -> dict | None:
        rec = self.store.get_tool(server_id, name)
        return rec.get("definition") if rec else None
