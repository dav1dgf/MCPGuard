"""Redaction of injected instructions out of one text.

The text is split into units (sentences and lines); the units that carry an injection marker are
located by scanning groups of units and descending only into the flagged ones, then removed. The
kept units, and the separators between them, are delivered as sent except for payload-capable
invisible characters. What is left is re-scanned around the seams, so an instruction that spans
a sentence boundary, or one formed by the removal, makes the whole text withheld instead.
"""
from __future__ import annotations

import itertools
import re
from typing import Iterator

from . import normalize, scanner
from .scanner import Finding

# `oversized`: text too long to scan in full. It is treated like an injection finding, so an
# output whose tail was never inspected is flagged instead of passed through.
INJECTION_KINDS = ("injection", "hidden", "invisible", "oversized")
_PSEUDO_BLOCK = re.compile(r"<\s*(important|system|instructions?|admin|secret)[^>]*>.*?<\s*/\s*\1[^>]*>[ \t]*",
                           re.I | re.S)
# Separators between redaction units: a line break (with the blanks around it) or the blanks
# after a sentence end. Captured and re-used verbatim, so kept text keeps its layout. The
# lookbehind makes each blank run start one match attempt only (linear time).
_SEPARATOR = re.compile(r"(?<![ \t\r])[ \t\r]*\n\s*|(?<=[.!?])\s+")
# Longest text one detection rule can match: their gaps are bounded (at most 80 characters
# plus a few words). Seams are re-checked with this much context on each side.
SPAN = 1024
# Groups per level when locating flagged sentences in a long text: each level rescans 1/FANOUT
# of the previous one, so one injection in 1 MB costs about 1.07 MB of scanning.
FANOUT = 16
# Glue between excerpts scanned as one text: longer than any rule's gap, so no match spans it.
CUT = "\n" * 256


def injection_findings(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.kind in INJECTION_KINDS and f.severity in ("medium", "high")]


def must_cut(findings: list[Finding]) -> bool:
    """True if a passage carries an injection marker. Zero-width joiners and similar (medium
    `invisible_characters`) are ordinary in emoji and several scripts and carry no payload once
    tag, bidi and variation-selector characters are stripped, so they alone do not count."""
    return any(not (f.rule == "invisible_characters" and f.severity == "medium")
               for f in injection_findings(findings))


def strip_payload_chars(text: str) -> str:
    """Remove the invisible characters that can carry a hidden payload (tag characters, bidi
    controls, runs of two or more variation selectors) and nothing else: a single variation
    selector (emoji presentation), zero-width joiners and non-joiners are legitimate text."""
    if text.isascii():
        return text
    out: list[str] = []
    run: list[str] = []
    for ch in text:
        cls = normalize._invisible_class(ch)
        if cls == "variation_selector" and normalize._vs_value(ord(ch)) is not None:
            run.append(ch)
            continue
        if len(run) == 1:
            out.append(run[0])
        run = []
        if cls not in ("tag", "bidi"):
            out.append(ch)
    if len(run) == 1:
        out.append(run[0])
    return "".join(out)


def scan_all(text: str, **kw) -> list[Finding]:
    """scan_text over all of `text`: chunks of MAX_SCAN_CHARS overlapping by 2*SPAN, so a
    long text is never cut short (scan_text alone only looks at the head)."""
    size = scanner.MAX_SCAN_CHARS
    if len(text) <= size:
        return scanner.scan_text(text, **kw)
    out: list[Finding] = []
    for a in range(0, len(text), size - 2 * SPAN):
        out += scanner.scan_text(text[a:a + size], **kw)
    return out


def _windows(text: str, seams: list[int]) -> str:
    """The text around each seam (SPAN on each side), merged, joined with CUT."""
    spans: list[list[int]] = []
    for p in sorted(seams):
        a, b = max(0, p - SPAN), min(len(text), p + SPAN)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    return CUT.join(text[a:b] for a, b in spans)


def _locate(t: str, units: list[tuple[int, int]], lo: int, hi: int, drop: set[int], piece: list[int],
            ids: Iterator[int]) -> None:
    """Find the units in [lo, hi) that carry an injection marker, scanning groups of units and
    descending only into the flagged ones. Units of a clean group share a piece id."""
    step = -(-(hi - lo) // FANOUT)
    for a in range(lo, hi, step):
        b = min(a + step, hi)
        if not must_cut(scanner.scan_text(t[units[a][0]:units[b - 1][1]], secrets=False)):
            pid = next(ids)
            for i in range(a, b):
                piece[i] = pid
        elif b - a == 1:
            drop.add(a)
        else:
            _locate(t, units, a, b, drop, piece, ids)


def redact(text: str) -> tuple[str | None, int]:
    """Cut the passages that carry injection markers out of `text`.

    Returns (kept text, passages removed). Units are sentences and lines; the separators of
    kept units are re-used verbatim and kept units are not normalised, so legitimate data is
    delivered as sent (minus payload-capable invisible characters). Returns (None, n) when the
    text must be withheld instead: nothing could be removed, or the kept text still matches a
    rule (an instruction that spans a sentence boundary, or one formed by the removal)."""
    t = strip_payload_chars(text)
    removed = int(t != text)
    t, k = _PSEUDO_BLOCK.subn("", t)
    removed += k
    seps = list(_SEPARATOR.finditer(t))
    units = list(zip([0] + [m.end() for m in seps], [m.start() for m in seps] + [len(t)]))
    drop: set[int] = set()
    piece = [0] * len(units)
    _locate(t, units, 0, len(units), drop, piece, itertools.count(1))
    removed += len(drop)
    if not removed:
        return None, 0
    parts: list[str] = []
    seams: list[int] = []
    pos, prev = 0, None
    for i, (a, b) in enumerate(units):
        if i in drop:
            continue
        if prev is not None:
            sep = seps[i - 1].group()   # the separator before a dropped unit goes with it
            parts.append(sep)
            pos += len(sep)
            if piece[i] != piece[prev]:
                seams.append(pos)
        parts.append(t[a:b])
        pos += b - a
        prev = i
    kept = "".join(parts)
    # Every piece was scanned clean on its own, so a remaining match must cross a seam.
    check = kept if 2 * SPAN * len(seams) >= len(kept) else _windows(kept, seams)
    if seams and must_cut(scan_all(check, secrets=False)):
        return None, removed
    return kept, removed
