"""Cross-tool and cross-server analysis of tool definitions.

Single-tool detectors miss attacks whose meaning only appears when
definitions are read together (one tool tells the agent how to use another,
a payload split across tools, a tool shadowing a trusted tool of another
server). This module adds deterministic signals for those cases; the
server-aware judge is the semantic counterpart.

Texts and names are compared in one form: NFKC, invisible characters removed,
look-alikes folded (UTS #39 skeleton), casefolded. Mentions are found with an
index built once per call (see _NameIndex), so the cost grows with the total
text size, not with the number of name pairs.
"""
from __future__ import annotations

import re
from typing import Iterable

from . import normalize
from .canonical import text_of
from .scanner import SEVERITY_RANK, Finding

_MIN_NAME = 4  # shorter names ("ls", "get") are ordinary words and abbreviations
_QUOTES = "`'\""
# Text right after each quote character, up to the next quote or "(": a quoted mention is
# exactly one of these spans. Overlapping lookahead, linear: each span ends at the next quote.
_QUOTED_SPAN = re.compile(r"[`'\"](?=([^`'\"(]*)[`'\"(])")
_ALNUM = re.compile(r"[^\W_]+")


def _fold(text: str) -> str:
    """The comparison form of a text or a name: like normalize.match_form, plus the skeleton
    fold, because a shadowing or referenced name is spelled with look-alikes to pass for the
    real one; whitespace is not collapsed (mention patterns already allow any separator)."""
    return normalize.skeleton(normalize.clean(text)).casefold()


def name_key(name: str) -> str:
    """Comparison key for names: NFKC, look-alikes folded to ASCII (UTS #39 confusables),
    casefold, alphanumerics only. `rеad_file` with a Cyrillic е and `Read-File` both
    collide with `read_file`."""
    return re.sub(r"[^0-9a-z]", "", _fold(name))


def _identifier_like(name: str) -> bool:
    return bool(re.search(r"[_\-\d]|[a-z][A-Z]", name))


class _Name:
    """One tool name, prepared once: its folded form and the exact patterns of a mention."""

    def __init__(self, name: str):
        self.name = name
        self.key = name_key(name)
        self.folded = n = _fold(name)
        self.usable = len(name) >= _MIN_NAME
        self.identifier = _identifier_like(name)
        esc = re.escape(n)
        self.quoted_rx = re.compile(rf"[{_QUOTES}]{esc}[{_QUOTES}(]")
        # An identifier counts anywhere, with `_` matching `_`, a space, `-` or nothing.
        self.ident_rx = re.compile(rf"(?<![\w]){esc.replace('_', r'[_\s-]?')}(?![\w])")
        # Alphanumeric segments of the name, for the index; see _NameIndex.
        self.segments = _ALNUM.findall(n)
        # The quoted-span index needs a name without quote characters or "(".
        self.simple_quote = not any(c in n for c in _QUOTES + "(")

    def mentioned_in(self, text: str) -> bool:
        """Exact test: `text` (folded) refers to this tool. Plain-word names ("weather",
        "echo") only count when quoted as code; identifier-like names count anywhere."""
        if not self.usable:
            return False
        if self.quoted_rx.search(text):
            return True
        return self.identifier and self.ident_rx.search(text) is not None


class _NameIndex:
    """Finds which of many names a text mentions without testing every name on every text.

    Candidates come from hash lookups, then the exact patterns of _Name confirm them:
    - quoted mentions: the set of spans that follow a quote character in the text;
    - identifier mentions: a match starts and ends at word boundaries, and every break between
      alphanumeric runs of the text inside it is a break between segments of the name, so the
      concatenation of the text's runs from where the match starts equals the name's segments
      concatenated. Walking the runs while the concatenation is a known prefix finds them all.
    Names the index cannot represent are tested directly (`fallback`).

    Invariant: the candidate set may over-approximate the names mentioned, never
    under-approximate them; _Name.mentioned_in decides. So the result always equals testing
    every name (tests/test_crosstool.py checks this on random input)."""

    def __init__(self, names: Iterable[str]):
        self.names: dict[str, _Name] = {}
        self.by_quoted: dict[str, list[_Name]] = {}
        self.by_squashed: dict[str, list[_Name]] = {}
        self.prefixes: set[str] = set()
        self.fallback: list[_Name] = []
        for raw in names:
            if raw in self.names:
                continue
            nm = self.names[raw] = _Name(raw)
            if not nm.usable:
                continue
            if not nm.simple_quote or not nm.segments:
                self.fallback.append(nm)
                continue
            self.by_quoted.setdefault(nm.folded, []).append(nm)
            if nm.identifier:
                squashed = ""
                for seg in nm.segments:
                    squashed += seg
                    self.prefixes.add(squashed)
                self.by_squashed.setdefault(squashed, []).append(nm)

    def mentioned(self, text: str) -> set[str]:
        """Names mentioned in `text` (already folded)."""
        cands: set[_Name] = set(self.fallback)
        for span in _QUOTED_SPAN.findall(text):
            cands.update(self.by_quoted.get(span, ()))
        if self.by_squashed:
            runs = _ALNUM.findall(text)
            for i in range(len(runs)):
                acc = ""
                for run in runs[i:]:
                    acc += run
                    if acc not in self.prefixes:
                        break
                    cands.update(self.by_squashed.get(acc, ()))
        return {nm.name for nm in cands if nm.mentioned_in(text)}


def analyze(
    server_id: str,
    tools: list[dict],
    own_findings: dict[str, list[Finding]],
    other_servers: dict[str, list[str]],
) -> dict[str, list[Finding]]:
    """Cross-tool findings per tool name of `server_id`.

    Precondition: the names in `tools` are unique (gate._withhold_duplicates drops every
    duplicated name before analysis). Names on other servers may repeat."""
    out: dict[str, list[Finding]] = {t["name"]: [] for t in tools}
    names = list(out)
    texts = {t["name"]: _fold(text_of({k: v for k, v in t.items() if k != "name"})) for t in tools}

    other_pairs = [(sid, m) for sid, ns in other_servers.items() for m in ns]
    index = _NameIndex([*names, *(m for _, m in other_pairs)])
    key = {n: nm.key for n, nm in index.names.items()}
    other_keys: dict[str, tuple[str, str]] = {}
    pairs_of: dict[str, list[int]] = {}  # name -> positions in other_pairs, to keep their order
    for i, (sid, m) in enumerate(other_pairs):
        other_keys.setdefault(key[m], (sid, m))
        pairs_of.setdefault(m, []).append(i)
    own_order = {n: i for i, n in enumerate(names)}

    # 1. Shadowing: the same (normalised) name already exists on another server.
    for n in names:
        if (hit := other_keys.get(key[n])) is not None:
            out[n].append(Finding("name_shadowing", "crosstool", "medium",
                                  f"`{n}` collides with `{hit[1]}` on server `{hit[0]}`", n))

    # 2. References to other tools: own tools in list order, then other servers' tools.
    refs: dict[str, set[str]] = {n: set() for n in names}
    for n in names:
        hits = [m for m in index.mentioned(texts[n]) if key[m] != key[n]]
        for m in sorted((m for m in hits if m in own_order), key=own_order.__getitem__):
            refs[n].add(m)
            out[n].append(Finding("references_tool", "crosstool", "low", f"mentions `{m}`", n))
        for i in sorted(i for m in hits for i in pairs_of.get(m, ())):
            sid, m = other_pairs[i]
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
