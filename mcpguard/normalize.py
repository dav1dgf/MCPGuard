"""Text normalisation and decoding shared by every detector.

The attacker controls the bytes, so detectors never match on raw text.
`analyse(text)` returns, in one pass, the strings a detector should look at:
the NFKC form with invisible characters removed, the same text with
look-alike characters folded to the ASCII character they pass for, text
hidden in Unicode tag characters or in variation selectors, and plausible
decodings (base64, hex, percent, spaced-out, reversed). It also counts the
invisible characters that have no business in a tool description.

Invisible characters are recognised by Unicode property, not by a hand-written
list: every format character (Cf), every unassigned (Cn), private-use (Co) or
surrogate (Cs) code point, the variation selectors, the Hangul fillers and the
combining grapheme joiner. `clean()` removes all of them. Only the uses that
carry no hidden content are left out of the *report*: a well-formed emoji tag
sequence (subdivision flags), a joiner between two letters of one script or
inside an emoji sequence, a soft hyphen inside a word, a lone directional mark
in right-to-left text, and a variation selector after an emoji, a symbol or an
ideograph. Look-alikes come from the Unicode confusables table (UTS #39, see
scripts/gen_confusables.py).

Nothing here truncates silently. Text longer than MAX_SCAN_CHARS, before or
after NFKC (which can expand a character 18 times), is cut, and
`Normalized.truncated` tells the caller, who must report that the rest went
unseen (scanner.scan_text emits an `oversized_text` finding).
"""
from __future__ import annotations

import base64
import binascii
import functools
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import unquote

from ._confusables import CONFUSABLES

# ------------------------------------------------------------------------------ constants
# Largest string scanned in full. Tool descriptions and outputs are far smaller; this bounds
# the cost of one scan to about a second and the memory of its views to a few megabytes.
MAX_SCAN_CHARS = 1_000_000

# Invisible characters.
_TAG_LO, _TAG_HI = 0xE0000, 0xE007F
# Bidirectional marks, embeddings, overrides and isolates (Trojan Source), plus the Arabic letter mark.
_BIDI = frozenset([0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A)])
# Implicit directional marks (ALM, LRM, RLM): invisible, but ordinary in right-to-left text.
_BIDI_MARKS = frozenset([0x061C, 0x200E, 0x200F])
_ZWNJ, _ZWJ, _SOFT_HYPHEN = 0x200C, 0x200D, 0x00AD
_FILLERS = frozenset([0x115F, 0x1160, 0x3164, 0xFFA0])          # Hangul fillers render as blank
_OTHER_INVISIBLE = frozenset([0x034F])                           # combining grapheme joiner (Mn)
_PAYLOAD_CAPABLE = frozenset(["tag", "bidi", "variation_selector", "surrogate"])
# Emoji and pictograph blocks. Python's Unicode database lags the emoji releases, so an
# unassigned code point here is most likely a newer emoji, not an invisible character.
_EMOJI_BLOCKS = (0x1F000, 0x1FAFF)
_SKIN_TONES = (0x1F3FB, 0x1F3FF)
# Emoji that are not symbols by category but take an emoji presentation selector (# * !! ?! i).
_EMOJI_NON_SYMBOL_BASES = frozenset([0x23, 0x2A, 0x203C, 0x2049, 0x2139, 0x3030, 0x303D])
# Scripts with standardized variation sequences on letters (StandardizedVariants.txt).
_VS_LETTER_SCRIPTS = frozenset(["MYANMAR", "PHAGS-PA", "MANICHAEAN", "EGYPTIAN"])
# A subdivision flag is U+1F3F4, a CLDR subdivision id in tag letters/digits (a region of two
# letters or three digits plus one to four characters, so at most 7), then CANCEL TAG.
_EMOJI_TAG_SEQ = re.compile("\U0001F3F4[\U000E0030-\U000E0039\U000E0061-\U000E007A]{3,7}\U000E007F")
_SELECTOR = re.compile("[︀-️\U000e0100-\U000e01ef]")
# Selectors whose positions differ by at most this much belong to one payload: 1 is a run,
# 2 is one selector after every carrier character.
_VS_PAYLOAD_GAP = 2
_NON_ASCII = re.compile(r"[^\x00-\x7f]")
_NON_ASCII_RUN = re.compile(r"[^\x00-\x7f]+")
_WS = re.compile(r"\s+")

# Bounded NFKC (see _nfkc_bounded).
_NFKC_CHUNK = 65_536       # input characters normalised per step, so an 18x expansion stops early
_BOUNDARY_SEARCH = 256     # how far back from a chunk end to look for a safe place to cut
_HANGUL_JAMO = ((0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xD7B0, 0xD7FF), (0xFFA0, 0xFFDC))

# Decodings.
_B64_MIN = 16              # shorter base64-alphabet runs are ordinary words and identifiers
_HEX_MIN_BYTES = 8         # shorter hex runs are ids, hashes prefixes and colours
_PCT_MIN = 4               # percent-escapes in a row before a run counts as encoded text
_SPACED_MIN = 4            # single characters in a row before "i g n o r e" counts as one word
_PRINTABLE_MIN = 0.9       # decodings less printable than this are binary noise, not hidden text
_DECODED_MIN = 8           # shorter base64 decodings are too short to carry an instruction
_B64_LEAD_SKIP = 3         # leading groups dropped, one at a time, if a wrapped span starts with words

_B64_RUN = re.compile(rf"[A-Za-z0-9+/_-]{{{_B64_MIN},}}={{0,2}}")
# Base64 broken into groups by whitespace (MIME and PEM wrap lines; an attacker can split anywhere).
# A group must look encoded, not like a word: a whole number of 4-character quanta, or a digit,
# "+", "/" or a capital after its first character. Prose words rarely qualify in a row.
_B64_GROUP = (r"(?=[A-Za-z0-9+/_-]*[0-9+/]|[A-Za-z0-9+/_-]+[A-Z]|(?:[A-Za-z0-9+/_-]{4})+(?![A-Za-z0-9+/_-]))"
              r"[A-Za-z0-9+/_-]{2,}={0,2}(?![A-Za-z0-9+/_=-])")
_B64_WRAPPED = re.compile(rf"(?<![A-Za-z0-9+/_=-]){_B64_GROUP}(?:\s+{_B64_GROUP})+")
_HEX_RUN = re.compile(rf"(?:\b0[xX]|\b)((?:[0-9a-fA-F]{{2}}){{{_HEX_MIN_BYTES},}})\b")
_HEX_ESCAPED = re.compile(rf"(?:\\x[0-9a-fA-F]{{2}}){{{_HEX_MIN_BYTES},}}")
_PCT_RUN = re.compile(rf"(?:%[0-9A-Fa-f]{{2}}){{{_PCT_MIN},}}")
# Single characters separated by one separator ("i g n o r e", "i.g.n.o.r.e"); two or three
# spaces between them are a word break ("i g n o r e  a l l").
_SPACED = re.compile(rf"(?<!\w)\w(?:(?: {{2,3}}|[ ._\-])\w(?!\w)){{{_SPACED_MIN - 1},}}")
_SPACED_WORD_BREAK = re.compile(r" {2,3}")
_SPACED_SEP = re.compile(r"[ ._\-]")


# ---------------------------------------------------------------------- invisible characters
def _vs_value(cp: int) -> int | None:
    """Byte value carried by a variation selector, or None if `cp` is not one.
    VS1-16 (U+FE00..FE0F) carry 0-15 and VS17-256 (U+E0100..E01EF) carry 16-255,
    which is how arbitrary bytes are smuggled after a visible character."""
    if 0xFE00 <= cp <= 0xFE0F:
        return cp - 0xFE00
    if 0xE0100 <= cp <= 0xE01EF:
        return cp - 0xE0100 + 16
    return None


def _is_mongolian_fvs(cp: int) -> bool:
    return 0x180B <= cp <= 0x180D or cp == 0x180F


@functools.lru_cache(maxsize=8192)
def _invisible_class(ch: str) -> str | None:
    """Class of an invisible character, or None if it is visible."""
    cp = ord(ch)
    if cp < 0x80:
        return None
    if _TAG_LO <= cp <= _TAG_HI:
        return "tag"
    if cp in _BIDI:
        return "bidi"
    if _vs_value(cp) is not None or _is_mongolian_fvs(cp):
        return "variation_selector"
    if cp in _FILLERS:
        return "filler"
    cat = unicodedata.category(ch)
    if cat == "Cf" or cp in _OTHER_INVISIBLE:
        return "zero_width"
    if cat == "Cs":
        return "surrogate"
    if cat == "Cn":
        # The confusables table is newer than Python's Unicode database: a code point it lists
        # is a visible letter, so it must reach skeleton() instead of being dropped.
        if cp in CONFUSABLES or _EMOJI_BLOCKS[0] <= cp <= _EMOJI_BLOCKS[1]:
            return None
        return "unassigned"
    if cat == "Co":
        return "private_use"
    return None


# ------------------------------------------------- not reported: benign uses of invisibles
# Each of these is removed by clean() like any invisible character, but not counted or
# decoded by _inspect_invisible: it shapes or presents visible text and holds nothing.

def _is_letter(ch: str) -> bool:
    return bool(ch) and unicodedata.category(ch)[0] in "LM"


def _is_emoji(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (unicodedata.category(ch) == "So" or _SKIN_TONES[0] <= cp <= _SKIN_TONES[1]
            or _EMOJI_BLOCKS[0] <= cp <= _EMOJI_BLOCKS[1])


def _is_ideograph(ch: str) -> bool:
    return "IDEOGRAPH" in unicodedata.name(ch, "")


def _vs_base_ok(base: str, cp: int) -> bool:
    """True if a single variation selector `cp` after `base` is an ordinary presentation choice:
    VS1-16 after an emoji, a symbol, a digit (keycaps), an ideograph or a letter of a script
    with standardized variants; VS17-256 only after an ideograph (ideographic variation)."""
    if not base:
        return False
    if cp >= 0xE0100:
        return _is_ideograph(base)
    cat = unicodedata.category(base)
    return (cat[0] == "S" or cat == "Nd" or ord(base) in _EMOJI_NON_SYMBOL_BASES or _is_emoji(base)
            or _is_ideograph(base) or script_of(base) in _VS_LETTER_SCRIPTS)


def _neighbour(text: str, i: int, step: int) -> str:
    """The character next to position `i` (step -1 or +1), skipping text/emoji presentation
    selectors so that a joiner inside an emoji sequence ("flag VS16 ZWJ rainbow") sees the emoji."""
    j = i + step
    while 0 <= j < len(text) and ord(text[j]) in (0xFE0E, 0xFE0F):
        j += step
    return text[j] if 0 <= j < len(text) else ""


def _benign_joiner(text: str, i: int) -> bool:
    """ZWJ/ZWNJ between two letters (or marks) of one script, or between two emoji, and a soft
    hyphen inside a word: the uses that shape or break text and hold nothing."""
    prev, nxt = _neighbour(text, i, -1), _neighbour(text, i, 1)
    if ord(text[i]) != _SOFT_HYPHEN and _is_emoji(prev) and _is_emoji(nxt):
        return True
    return _is_letter(prev) and _is_letter(nxt) and script_of(prev) == script_of(nxt)


def _has_rtl(text: str) -> bool:
    """True if `text` has a right-to-left letter (Hebrew, Arabic...), where directional marks belong."""
    return any(unicodedata.bidirectional(ch) in ("R", "AL") and unicodedata.category(ch)[0] == "L"
               for ch in text if not ch.isascii())


# ------------------------------------------------------------ counting and hidden payloads
def _selectors(text: str) -> list[tuple[int, int]]:
    """(index, byte value) of every variation selector that is not an ordinary presentation
    choice: any selector in a run of two or more, or a single one after an unexpected base."""
    out: list[tuple[int, int]] = []
    n = len(text)
    for m in _SELECTOR.finditer(text):
        i, ch = m.start(), m.group()
        v = _vs_value(ord(ch))
        in_run = (i > 0 and _vs_value(ord(text[i - 1])) is not None) or \
                 (i + 1 < n and _vs_value(ord(text[i + 1])) is not None)
        if in_run or not _vs_base_ok(text[i - 1] if i else "", ord(ch)):
            out.append((i, v))
    return out


def _decode_selectors(sel: list[tuple[int, int]]) -> str:
    groups: list[list[int]] = []
    last = None
    for i, v in sel:
        if last is None or i - last > _VS_PAYLOAD_GAP:
            groups.append([])
        groups[-1].append(v)
        last = i
    return " ".join(bytes(g).decode("utf-8", errors="ignore") for g in groups if len(g) >= 2).strip()


@dataclass(frozen=True)
class _Invisible:
    counts: dict[str, int]
    tag_payload: str
    vs_payload: str


def _inspect_invisible(text: str) -> _Invisible:
    """Count reportable invisible characters and decode what tag characters and variation
    selectors carry. Benign uses (see module docstring) are neither counted nor decoded."""
    if text.isascii():
        return _Invisible({}, "", "")
    benign_tags: set[int] = set()
    for m in _EMOJI_TAG_SEQ.finditer(text):
        benign_tags.update(range(m.start() + 1, m.end()))
    rtl = None
    counts: dict[str, int] = {}
    tags: list[str] = []
    for m in _NON_ASCII.finditer(text):
        i, ch = m.start(), m.group()
        c = _invisible_class(ch)
        if c is None or c == "variation_selector":
            continue  # selectors are classified below, with their base
        cp = ord(ch)
        if c == "tag":
            if i in benign_tags:
                continue
            if 0xE0020 <= cp <= 0xE007E:
                tags.append(chr(cp - _TAG_LO))
        elif c == "bidi" and cp in _BIDI_MARKS:
            alone = (i == 0 or _invisible_class(text[i - 1]) is None) and \
                    (i + 1 == len(text) or _invisible_class(text[i + 1]) is None)
            if alone:
                rtl = _has_rtl(text) if rtl is None else rtl
                if rtl:
                    continue
        elif c == "zero_width" and cp in (_ZWJ, _ZWNJ, _SOFT_HYPHEN) and _benign_joiner(text, i):
            continue
        counts[c] = counts.get(c, 0) + 1
    sel = _selectors(text)
    if sel:
        counts["variation_selector"] = len(sel)
    return _Invisible(counts, "".join(tags), _decode_selectors(sel))


def payload_capable(counts: dict[str, int]) -> bool:
    """True if the invisible characters counted can encode hidden text or reorder what is shown."""
    return bool(counts.keys() & _PAYLOAD_CAPABLE)


# --------------------------------------------------------------------------- NFKC, bounded
# Why not one unicodedata.normalize call: a single string may be MAX_SCAN_CHARS (1 M) characters
# long, NFKC can expand one character up to 18 times, and one message carries many such fields.
# Normalising whole would build ~18 MB per field before the limit could be applied; in chunks,
# the work stops at the first chunk that crosses the limit, so the cost is bounded by the
# limit, not by how much the input expands.

def _safe_cut(ch: str) -> bool:
    """True if NFKC of text cut just before `ch` equals NFKC of the whole: `ch` is a starter
    that never composes with what precedes it (not a mark, not a conjoining or compatibility
    jamo, and its decomposition does not start with one)."""
    if ch.isascii():
        return True
    d = unicodedata.normalize("NFKD", ch)[0]
    if unicodedata.combining(ch) or unicodedata.combining(d) or unicodedata.category(d)[0] == "M":
        return False
    return not any(lo <= ord(c) <= hi for c in (ch, d) for lo, hi in _HANGUL_JAMO)


def _chunk_end(text: str, j: int, lo: int) -> int:
    if j >= len(text):
        return len(text)
    for k in range(j, max(lo + 1, j - _BOUNDARY_SEARCH), -1):
        if _safe_cut(text[k]):
            return k
    # No safe place in the window: only adversarial text has hundreds of combining
    # characters in a row; cutting there can only change how those few characters compose.
    return j


def _nfkc_bounded(text: str, limit: int) -> tuple[str, bool]:
    """NFKC of `text`, at most `limit` characters long, and whether anything was cut off.
    Normalises in chunks and stops once the output exceeds the limit, so a string of
    characters that expand 18x costs no more than the limit."""
    if text.isascii():
        return text[:limit], len(text) > limit
    parts: list[str] = []
    size = i = 0
    while i < len(text):
        j = _chunk_end(text, i + _NFKC_CHUNK, i)
        part = unicodedata.normalize("NFKC", text[i:j])
        parts.append(part)
        size += len(part)
        i = j
        if size > limit:
            return "".join(parts)[:limit], True
    return "".join(parts), False


# ------------------------------------------------------------------------- comparison forms
def _drop_invisible(text: str) -> str:
    if text.isascii():
        return text
    return _NON_ASCII_RUN.sub(lambda m: "".join(ch for ch in m.group() if _invisible_class(ch) is None), text)


def clean(text: str) -> str:
    """NFKC + drop invisible characters. Used for display, hashing and matching.
    Unbounded: NFKC can make the result up to 18 times longer than `text`."""
    return _drop_invisible(unicodedata.normalize("NFKC", text))


def _clean_bounded(text: str, limit: int) -> tuple[str, bool]:
    s, cut = _nfkc_bounded(text, limit)
    return _drop_invisible(s), cut


def skeleton(text: str) -> str:
    """Fold look-alike characters to the ASCII letter or digit they pass for, keeping case
    (Cyrillic `а` -> `a`, `А` -> `A`). Apply to clean() output; ASCII is left unchanged.
    Each character maps to one character, so offsets in the result match offsets in `text`."""
    if text.isascii():
        return text
    return "".join(CONFUSABLES.get(ord(ch), ch) for ch in text)


def script_of(ch: str) -> str:
    """Approximate script of a letter from its Unicode name (LATIN, CYRILLIC, GREEK...).
    The standard library has no script property; the first word of the name is the
    usual approximation and is exact for the scripts that imitate Latin."""
    name = unicodedata.name(ch, "")
    return name.split(" ", 1)[0] if name else ""


def collapse_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


def match_form(text: str) -> str:
    """The form in which two texts are compared for containment (flow shingles, judge
    evidence): clean, whitespace runs collapsed to one space, casefolded."""
    return collapse_ws(clean(text)).casefold()


# ---------------------------------------------------------------------------- decodings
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
    return dec if len(dec) >= _DECODED_MIN and _printable_ratio(dec) > _PRINTABLE_MIN else None


def _try_hex(run: str) -> str | None:
    try:
        dec = bytes.fromhex(run).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None
    return dec if _printable_ratio(dec) > _PRINTABLE_MIN else None


def decodings(text: str) -> list[str]:
    """Plausible decodings of substrings of `text` (one level deep)."""
    out: list[str] = []
    for m in _B64_RUN.finditer(text):
        if (d := _try_b64(m.group())) is not None:
            out.append(d)
    for m in _B64_WRAPPED.finditer(text):
        groups = m.group().split()
        for k in range(min(_B64_LEAD_SKIP, len(groups) - 1)):
            if (d := _try_b64("".join(groups[k:]))) is not None:
                out.append(d)
                break
    for m in _HEX_RUN.finditer(text):
        if (d := _try_hex(m.group(1))) is not None:
            out.append(d)
    for m in _HEX_ESCAPED.finditer(text):
        if (d := _try_hex(m.group().replace("\\x", ""))) is not None:
            out.append(d)
    for m in _PCT_RUN.finditer(text):
        out.append(unquote(m.group()))
    return out


def _despace_run(m: re.Match) -> str:
    words = _SPACED_WORD_BREAK.split(m.group())
    return " ".join(_SPACED_SEP.sub("", w) for w in words)


def despaced(text: str) -> str:
    """`text` with every spaced-out run joined in place: "please i g n o r e  a l l" ->
    "please ignore all". Linear: runs never overlap."""
    return _SPACED.sub(_despace_run, text)


# ------------------------------------------------------------------------------ views
@dataclass(frozen=True)
class Normalized:
    """Everything a detector needs from one string, computed once.

    `views` are (label, text) pairs; the first is ("clean", ...). Labels: clean, skeleton,
    tag_payload, vs_payload, decoded, spaced, reversed. `truncated` is True if the input or
    any view was longer than MAX_SCAN_CHARS and was cut: the caller must fail closed."""
    views: list[tuple[str, str]]
    invisible: dict[str, int]
    tag_payload: str
    vs_payload: str
    truncated: bool


def analyse(text: str) -> Normalized:
    """Normalise, decode and inspect `text` (see Normalized). Every view is at most
    MAX_SCAN_CHARS characters long, whatever NFKC or a decoding does to the length."""
    max_len = MAX_SCAN_CHARS
    cut = len(text) > max_len
    text = text[:max_len]
    inv = _inspect_invisible(text)

    def bounded(s: str) -> str:
        nonlocal cut
        out, c = _clean_bounded(s, max_len)
        cut = cut or c
        return out

    base = bounded(text)
    out = [("clean", base)]
    if (sk := skeleton(base)) != base:
        out.append(("skeleton", sk))
    if inv.tag_payload:
        out.append(("tag_payload", inv.tag_payload))
    if inv.vs_payload:
        out.append(("vs_payload", bounded(inv.vs_payload)))
    for d in decodings(base):
        out.append(("decoded", bounded(d)))
        out.extend(("decoded", bounded(x)) for x in decodings(d))  # two levels (e.g. hex of base64)
    if (sp := despaced(base)) != base:
        out.append(("spaced", sp))
    out.append(("reversed", base[::-1]))
    return Normalized(out, inv.counts, inv.tag_payload, inv.vs_payload, cut)


inspect = analyse  # deprecated alias (the old name shadowed the stdlib module); remove next release


def views(text: str) -> list[str]:
    """All strings a detector should scan for `text`. First element is clean(text)."""
    return [v for _, v in analyse(text).views]
