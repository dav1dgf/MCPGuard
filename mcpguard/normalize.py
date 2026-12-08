"""Text normalisation and decoding shared by every detector.

The attacker controls the bytes, so detectors never match on raw text.
`views(text)` returns the strings a detector should look at: the NFKC form
with invisible characters removed, the text hidden in Unicode tag
characters, and plausible decodings (base64, hex, percent, spaced-out,
reversed). `invisible_chars(text)` reports characters that have no business
in a tool description.
"""
from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from urllib.parse import unquote

# Zero-width, joiners, word joiner/invisible operators, BOM, soft hyphen.
_ZERO_WIDTH = set("​‌‍‎‏⁠⁡⁢⁣⁤﻿­")
# Bidirectional overrides / isolates (Trojan Source).
_BIDI = set("‪‫‬‭‮⁦⁧⁨⁩")
_TAG_LO, _TAG_HI = 0xE0000, 0xE007F

_B64_RUN = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
_HEX_RUN = re.compile(r"\b(?:[0-9a-fA-F]{2}){8,}\b")
_PCT_RUN = re.compile(r"(?:%[0-9A-Fa-f]{2}){4,}")
_SPACED = re.compile(r"(?:\b\w[ ._\-]){6,}\w\b")
_WS = re.compile(r"\s+")


def invisible_chars(text: str) -> dict[str, int]:
    """Count invisible/control characters by class."""
    out = {"zero_width": 0, "bidi": 0, "tag": 0}
    for ch in text:
        if ch in _ZERO_WIDTH:
            out["zero_width"] += 1
        elif ch in _BIDI:
            out["bidi"] += 1
        elif _TAG_LO <= ord(ch) <= _TAG_HI:
            out["tag"] += 1
    return {k: v for k, v in out.items() if v}


def tag_payload(text: str) -> str:
    """Decode text smuggled in Unicode tag characters (U+E0020..U+E007E -> ASCII)."""
    return "".join(chr(ord(ch) - _TAG_LO) for ch in text if 0xE0020 <= ord(ch) <= 0xE007E)


def clean(text: str) -> str:
    """NFKC + drop invisible characters. Used for display, hashing and matching."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        ch for ch in text
        if ch not in _ZERO_WIDTH and ch not in _BIDI and not (_TAG_LO <= ord(ch) <= _TAG_HI)
    )


def collapse_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _printable_ratio(s: str) -> float:
    return sum(ch.isprintable() or ch in "\n\t" for ch in s) / max(1, len(s))


def _try_b64(run: str) -> str | None:
    s = run.replace("-", "+").replace("_", "/")
    s += "=" * (-len(s) % 4)
    try:
        raw = base64.b64decode(s, validate=True)
        dec = raw.decode("utf-8")
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return None
    return dec if len(dec) >= 8 and _printable_ratio(dec) > 0.9 else None


def _try_hex(run: str) -> str | None:
    try:
        dec = bytes.fromhex(run).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None
    return dec if _printable_ratio(dec) > 0.9 else None


def decodings(text: str) -> list[str]:
    """Plausible decodings of substrings of `text` (one level deep)."""
    out: list[str] = []
    for m in _B64_RUN.finditer(text):
        if (d := _try_b64(m.group())) is not None:
            out.append(d)
    for m in _HEX_RUN.finditer(text):
        if (d := _try_hex(m.group())) is not None:
            out.append(d)
    for m in _PCT_RUN.finditer(text):
        out.append(unquote(m.group()))
    for m in _SPACED.finditer(text):
        out.append(re.sub(r"[ ._\-]", "", m.group()))
    return out


def views(text: str, max_len: int = 200_000) -> list[str]:
    """All strings a detector should scan for `text`. First element is clean(text)."""
    text = text[:max_len]
    base = clean(text)
    out = [base]
    hidden = tag_payload(text)
    if hidden:
        out.append(hidden)
    for d in decodings(base):
        out.append(clean(d))
        out.extend(clean(x) for x in decodings(d))  # two levels (e.g. hex of base64)
    out.append(base[::-1])
    return out
