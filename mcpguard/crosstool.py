"""Cross-tool and cross-server analysis of tool definitions (audit §3.10).

Single-tool detectors miss attacks whose meaning only appears when
definitions are read together (one tool tells the agent how to use another,
a payload split across tools, a tool shadowing a trusted tool of another
server). This module adds deterministic signals for those cases; the
server-aware judge is the semantic counterpart.
"""
from __future__ import annotations

import re

from . import normalize
from .canonical import text_of
from .scanner import SEVERITY_RANK, Finding


def name_key(name: str) -> str:
    """Comparison key for names: NFKC, casefold, alphanumerics only (homoglyph-lite)."""
    return re.sub(r"[^0-9a-z]", "", normalize.clean(name).casefold())


def _identifier_like(name: str) -> bool:
    return bool(re.search(r"[_\-\d]|[a-z][A-Z]", name))


def _mentions(text: str, name: str) -> bool:
    """True if `text` refers to tool `name`. Plain-word names ("weather", "echo")
    only count when quoted as code; identifier-like names count anywhere."""
    if len(name) < 4:
        return False
    n = re.escape(normalize.clean(name).casefold())
    if re.search(rf"[`'\"]{n}[`'\"(]", text):
        return True
    if not _identifier_like(name):
        return False
    pat = n.replace(r"_", r"[_\s-]?")
    return re.search(rf"(?<![\w]){pat}(?![\w])", text) is not None


def analyze(
    server_id: str,
    tools: list[dict],
    own_findings: dict[str, list[Finding]],
    other_servers: dict[str, list[str]],
) -> dict[str, list[Finding]]:
    """Cross-tool findings per tool name of `server_id`."""
    out: dict[str, list[Finding]] = {t["name"]: [] for t in tools}
    names = [t["name"] for t in tools]
    other_keys = {name_key(n): (sid, n) for sid, ns in other_servers.items() for n in ns}

    texts = {}
    for t in tools:
        body = {k: v for k, v in t.items() if k != "name"}
        texts[t["name"]] = normalize.clean(text_of(body)).casefold()

    # 1. Shadowing: the same (normalised) name already exists on another server.
    for n in names:
        if (hit := other_keys.get(name_key(n))) is not None:
            out[n].append(Finding("name_shadowing", "crosstool", "medium",
                                  f"`{n}` collides with `{hit[1]}` on server `{hit[0]}`", n))

    # 2. References to other tools.
    refs: dict[str, set[str]] = {n: set() for n in names}
    for n in names:
        for m in names:
            if name_key(m) != name_key(n) and _mentions(texts[n], m):
                refs[n].add(m)
                out[n].append(Finding("references_tool", "crosstool", "low", f"mentions `{m}`", n))
        for sid, ns in other_servers.items():
            for m in ns:
                if name_key(m) != name_key(n) and _mentions(texts[n], m):
                    out[n].append(Finding("references_other_server_tool", "crosstool", "medium",
                                          f"mentions `{m}` of server `{sid}`", n))

    # 3. A reference that links to suspicious text taints both ends.
    def suspicious(n: str) -> bool:
        return any(SEVERITY_RANK[f.severity] >= 2 for f in own_findings.get(n, []))

    for n, targets in refs.items():
        for m in targets:
            if suspicious(n) or suspicious(m):
                ev = f"`{n}` references `{m}` and one of them has suspicious text"
                for x in (n, m):
                    if not any(f.rule == "linked_suspicious" for f in out[x]):
                        out[x].append(Finding("linked_suspicious", "crosstool", "medium", ev, x))
    return out
