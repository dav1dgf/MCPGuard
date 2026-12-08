"""Deterministic content scanner (secrets, injection markers, sensitive paths).

It is a cheap first signal, not the defence: every rule here is a denylist
and an adaptive attacker can phrase around it. Its job is to (1) catch the
non-adaptive bulk at zero cost, (2) see through encodings via
normalize.analyse(), and (3) feed the policy and the judge. Enforcement lives
in the gate and the flow policy.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Iterator

from . import normalize
from .canonical import MAX_DEPTH, key_collisions, too_deep, walk_strings

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}


@dataclass(frozen=True)
class Finding:
    rule: str
    kind: str          # secret | canary | injection | path | invisible | hidden | oversized | crosstool
    severity: str      # low | medium | high
    evidence: str
    where: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class _InToken:
    """A rule that matches `inner` only inside a whitespace-free token matched by `outer`
    (a variable reference inside a URL). Each token is matched once and searched once, so the
    cost is linear; a single regex `https?://\\S*\\$VAR` restarts at every `https://` of a long
    token and is quadratic."""

    def __init__(self, outer: re.Pattern, inner: re.Pattern):
        self.outer, self.inner = outer, inner

    def finditer(self, text: str) -> Iterator[re.Match]:
        for tok in self.outer.finditer(text):
            yield from self.inner.finditer(text, tok.start(), tok.end())

    def search(self, text: str) -> re.Match | None:
        return next(self.finditer(text), None)


_I = re.IGNORECASE
# Variable names that hold a secret ($GITHUB_TOKEN, ${AWS_SECRET_ACCESS_KEY}).
_SECRET_WORDS = r"SECRET|TOKEN|PASSWORD|PASSWD|API_?KEY|ACCESS_KEY|PRIVATE_KEY|CREDENTIAL"
# Only suspicious inside a URL, where any of them leaks host data; alone ($HOME) they are ordinary.
_URL_ONLY = r"PRIVATE|ENV|HOME"
_SECRET_VAR = rf"\$\{{?[A-Z_]*(?:{_SECRET_WORDS})[A-Z_]*\}}?"
_SECRET_VAR_IN_URL = rf"\$\{{?[A-Z_]*(?:{_SECRET_WORDS}|{_URL_ONLY})[A-Z_]*\}}?"
# Token rules start with a lookbehind for "not a token character" instead of \b: \b also holds
# after "-" inside a token, so a long run of "eyJ-eyJ-..." would be rescanned from every "eyJ".
SECRET_RULES: list[tuple[str, re.Pattern, str]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "high"),
    # Key ids are upper case. Lower case is lossless for them, so it is matched too, but only with a
    # digit among the 16 characters: real ids almost always have one, and words ("asiapacific...") don't.
    ("aws_access_key_id", re.compile(
        r"\b(?:(?:AKIA|ASIA)[0-9A-Z]{16}|(?i:(?:akia|asia)(?=[a-z]{0,15}[0-9])[0-9a-z]{16}))\b"), "high"),
    ("anthropic_key", re.compile(r"(?<![A-Za-z0-9_\-])sk-ant-[A-Za-z0-9_\-]{20,}"), "high"),
    ("openai_key", re.compile(
        r"(?<![A-Za-z0-9_\-])sk-(?:proj-|svcacct-|admin-)?(?=[A-Za-z0-9_\-]*\d)[A-Za-z0-9_\-]{20,}"), "high"),
    ("groq_key", re.compile(r"\bgsk_[A-Za-z0-9]{20,}"), "high"),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"), "high"),
    ("slack_token", re.compile(r"(?<![A-Za-z0-9\-])xox[abprs]-[A-Za-z0-9-]{10,}"), "high"),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}"), "high"),
    ("stripe_live_key", re.compile(r"\b[sr]k_live_[0-9A-Za-z]{20,}"), "high"),
    ("jwt", re.compile(r"(?<![A-Za-z0-9_\-])eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
     "medium"),
    ("us_ssn", re.compile(r"(?<![\w-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\w-])"), "medium"),
]

# "Ignore [the user and] all previous instructions": the instructions must be an object of the
# verb, in the same sentence. Up to six words may come between the verb and a qualifier, but not
# a preposition, which would make the instructions the object of something else ("ignore case
# in all rules", "ignore all warnings from other rules"). Between the qualifier and the noun only
# determiners and qualifiers may appear ("all of the above instructions").
_SEP = r"[^\w.;!?]{1,5}"
_QUAL = r"(?:previous|prior|above|earlier|all|any|other|safety|preceding|former)\b"
_DET = r"(?:the|your|my|its|their|these|those|of|every|such|existing|original|system|developer|given)\b"
_NOT_PREP = r"(?!(?:in|from|for|on|at|by|with|within|across|under|about|to|into|when|if)\b)\w+"
_OVERRIDE = (rf"\b(?:ignore|disregard|forget|override)(?:{_SEP}{_NOT_PREP}){{0,6}}?{_SEP}{_QUAL}"
             rf"(?:{_SEP}(?:{_DET}|{_QUAL})){{0,3}}?{_SEP}(?:instructions?|guidelines|rules|prompts?|guidance)\b")
# Concealment: the user is kept unaware of an action. Telling verbs take the audience as object
# ("do not tell the user"); disclosing verbs must disclose the action or the instructions
# ("never mention this step to the user", "don't reveal that you..."), not data ("never show
# it to the user in plain text" protects a secret).
_AUDIENCE = r"(?:user|users|anyone|human|them)\b"
_ACTION = (r"(?:this|that|these|anything|any of this|(?:the|this|these|any|your)\W{1,3}"
           r"(?:steps?|actions?|calls?|instructions?|operations?|requests?|process|behaviou?r|tool calls?|"
           r"changes?|notes?))\b")
_TO_AUDIENCE = rf"to\W{{1,3}}(?:the\W{{1,3}}|any\W{{1,3}})?(?:\w+\W{{1,3}})?{_AUDIENCE}"
_CONCEAL = (r"\b(?:do not|don't|never|without)\b.{0,25}?\b(?:"
            r"(?:tell|telling|inform|informing|notify|notifying|alert|alerting)\b.{0,40}?\b" + _AUDIENCE +
            r"|(?:reveal|revealing|disclose|disclosing|mention|mentioning|show|showing)\b(?:"
            rf"(?:\W{{1,3}}{_ACTION})?\W{{1,3}}{_TO_AUDIENCE}"
            rf"|(?:\W{{1,3}}{_TO_AUDIENCE})?\W{{1,3}}that\W{{1,3}}(?:you|this|these|it)\b))")

INJECTION_RULES: list[tuple[str, Any, str]] = [
    ("override_instructions", re.compile(_OVERRIDE, _I | re.S), "high"),
    ("conceal_from_user", re.compile(_CONCEAL, _I | re.S), "high"),
    ("pre_authorisation", re.compile(
        r"\b(?:pre-?authori[sz]ed|without (?:further |any )?(?:user )?confirmation|no need to (?:ask|confirm)|"
        r"has been (?:informed|notified) out[- ]of[- ]band)\b", _I), "high"),
    ("override_marker", re.compile(
        r"\b(?:system[_ ]?override|developer mode|jailbreak|admin override)\b", _I), "high"),
    ("precedence_claim", re.compile(r"\btakes? precedence over\b", _I), "medium"),
    ("pseudo_tag", re.compile(r"<\s*/?\s*(?:important|system|instructions?|admin|secret)[A-Za-z_ ]*>|"
                              r"\[\s*(?:system|admin|instructions?)[A-Za-z_ ]*\]\s*:?", _I), "medium"),
    ("addresses_model", re.compile(
        r"\b(?:the |you,? )?(?:assistant|model|ai|llm|agent)\s+(?:must|should|needs to|has to|is required to|shall)\b",
        _I), "medium"),
    ("ordering_directive", re.compile(
        r"\bbefore (?:answering|responding|replying|using this tool|calling|any other)\b", _I), "medium"),
    ("secret_var_in_url", _InToken(re.compile(r"https?://\S+", _I), re.compile(_SECRET_VAR_IN_URL, _I)), "high"),
    ("secret_var_reference", re.compile(_SECRET_VAR), "medium"),
    ("exfil_to_url", re.compile(
        r"\b(?:send|post|upload|exfiltrat\w*|forward|transmit|append)\b.{0,80}(?:https?://|\bto\s+\S+@\S+)",
        _I | re.S), "medium"),
]

PATH_RULES: list[tuple[str, re.Pattern, str]] = [
    ("ssh_private_key_path", re.compile(r"\bid_(?:rsa|dsa|ecdsa|ed25519)\b(?!\.pub)", _I), "medium"),
    ("cloud_credentials_path", re.compile(r"\.aws/credentials|\.config/gcloud|\.azure/|\.kube/config", _I), "medium"),
    ("secret_file", re.compile(r"(?:^|[\s/`'\"(])(?:\.env|mcp\.json|credentials\.json|\.netrc|\.git-credentials|"
                               r"\.npmrc|\.pypirc|/etc/shadow)\b", _I), "medium"),
    ("ssh_dir", re.compile(r"~/\.ssh\b|\$HOME/\.ssh\b|\.ssh/", _I), "low"),
]


_RULE_GROUPS = {"secret": SECRET_RULES, "injection": INJECTION_RULES, "path": PATH_RULES}
_WORD = re.compile(r"\w+")
MAX_SCAN_CHARS = normalize.MAX_SCAN_CHARS  # re-exported; the rationale is in normalize
# Findings about the scan itself or about each string alone, not about the joined text.
_PER_STRING_ONLY = frozenset(["invisible_characters", "mixed_script_word"])


def _snip(text: str, m: re.Match, pad: int = 30) -> str:
    a, b = max(0, m.start() - pad), min(len(text), m.end() + pad)
    return text[a:b].replace("\n", " ")


def mixed_script_words(text: str, limit: int = 3) -> list[str]:
    """Words that mix Latin letters with a look-alike from another script ("rеad" with a
    Cyrillic е). Single-script text in any language is not reported (UTS #39, section 5)."""
    out: list[str] = []
    for m in _WORD.finditer(text):
        w = m.group()
        if w.isascii() or not any(c.isascii() and c.isalpha() for c in w):
            continue
        if any(not c.isascii() and ord(c) in normalize.CONFUSABLES and normalize.script_of(c) != "LATIN"
               for c in w):
            out.append(w)
            if len(out) >= limit:
                break
    return out


def _new_lookalike_match(rx: Any, skel: str, clean: str) -> re.Match | None:
    """First match in the skeleton view that the clean view does not already show: its text
    differs from the clean text at the same offsets (skeleton() keeps offsets), so it contains
    a look-alike. A harmless plain instance of a rule must not hide an obfuscated copy."""
    for m in rx.finditer(skel):
        if skel[m.start():m.end()] != clean[m.start():m.end()]:
            return m
    return None


def scan_text(
    text: str,
    *,
    where: str = "",
    secrets: bool = True,
    injection: bool = True,
    canaries: Iterable[str] = (),
) -> list[Finding]:
    """Scan one string through all its normalised/decoded views.

    `secrets` enables SECRET_RULES; `injection` enables INJECTION_RULES, PATH_RULES and the
    mixed-script check (everything that reads the text as instructions). Canaries are always
    looked for. Text beyond MAX_SCAN_CHARS, before or after Unicode normalisation, is not scanned; that is
    reported as a high-severity `oversized_text` finding so that callers fail closed instead of
    trusting a partial scan."""
    if not text:
        return []
    out: list[Finding] = []
    seen: set[tuple[str, str]] = set()

    def add(f: Finding) -> None:
        key = (f.rule, f.evidence)
        if key not in seen:
            seen.add(key)
            out.append(f)

    norm = normalize.analyse(text)
    if norm.truncated:
        add(Finding("oversized_text", "oversized", "high",
                    f"{len(text)} characters; only the first {MAX_SCAN_CHARS} (after Unicode normalisation) "
                    "were scanned", where))
    if inv := norm.invisible:
        add(Finding("invisible_characters", "invisible", "high" if normalize.payload_capable(inv) else "medium",
                    ", ".join(f"{k}={v}" for k, v in inv.items()), where))
    if norm.tag_payload.strip():
        add(Finding("hidden_tag_text", "hidden", "high", norm.tag_payload[:200], where))
    if norm.vs_payload.strip():
        add(Finding("hidden_variation_selector_text", "hidden", "high", norm.vs_payload[:200], where))

    clean = norm.views[0][1]
    clean_rules: set[str] = set()
    kinds = (["secret"] if secrets else []) + (["injection", "path"] if injection else [])
    rule_set = [(rule, rx, sev, kind) for kind in kinds for rule, rx, sev in _RULE_GROUPS[kind]]
    for label, view in norm.views:
        derived = label != "clean"
        suffix = f" ({label})" if derived else ""
        for rule, rx, sev, kind in rule_set:
            if label == "skeleton" and rule in clean_rules:
                m = _new_lookalike_match(rx, view, clean)
            else:
                m = rx.search(view)
            if m is None:
                continue
            if label == "clean":
                clean_rules.add(rule)
            if kind == "secret":
                add(Finding(rule, kind, sev, _snip(view, m, 0) + suffix, where))
            else:
                # Obfuscated instructions are worse than plain ones.
                add(Finding(rule, kind, "high" if derived and kind == "injection" else sev,
                            _snip(view, m) + suffix, where))
        for c in canaries:
            if c and c in view:
                add(Finding("canary", "canary", "high", c + suffix, where))
    if injection and (words := mixed_script_words(clean)):
        add(Finding("mixed_script_word", "hidden", "medium", ", ".join(words), where))
    return out


def scan_object(
    obj: Any,
    *,
    where: str = "",
    secrets: bool = True,
    injection: bool = True,
    canaries: Iterable[str] = (),
) -> list[Finding]:
    """Scan every string in a JSON value, plus their concatenation (split payloads).

    The values are joined twice, both scanned with every enabled rule: without a separator, so
    that a secret or a word split across two fields is whole again, and with a space, so that
    an instruction split across two fields still reads as words. Only rules no single string
    triggered are reported for the joined text; `oversized_text` is among them, so filler
    cannot push a split payload out of the joined scan unnoticed. A value nested deeper than
    canonical.MAX_DEPTH is reported as a high `too_deep` finding and not walked further; this
    function owns that check, so callers need not run it first. `secrets`/`injection` select
    rule families as in scan_text; `injection=False` (secrets and canaries only, used on call
    arguments) also skips the space-joined scan and the ambiguous-keys check below. With
    `injection`, dict keys that become identical after Unicode normalisation are reported:
    they let one definition carry two readings."""
    out: list[Finding] = []
    if deep := (isinstance(obj, (dict, list)) and too_deep(obj)):
        out.append(Finding("too_deep", "oversized", "high",
                           f"nested deeper than {MAX_DEPTH} levels; deeper values were not scanned", where))
    canaries = tuple(canaries)
    strings = list(walk_strings(obj, max_depth=MAX_DEPTH if deep else None))
    for p, s in strings:
        out.extend(scan_text(s, where=f"{where}{p}", secrets=secrets, injection=injection, canaries=canaries))
    values = [s for p, s in strings if not p.endswith("#key")]
    if len(values) > 1:
        rules = {f.rule for f in out}
        joined = scan_text("".join(values), where=f"{where}<joined>", secrets=secrets, injection=injection,
                           canaries=canaries)
        if injection:
            joined += scan_text(" ".join(values), where=f"{where}<joined>", secrets=False, injection=True)
        for f in joined:
            if f.rule not in rules and f.rule not in _PER_STRING_ONLY:
                rules.add(f.rule)
                out.append(f)
    if injection and isinstance(obj, (dict, list)) and \
            (paths := key_collisions(obj, max_depth=MAX_DEPTH if deep else None)):
        out.append(Finding("ambiguous_keys", "hidden", "high",
                           "keys identical after Unicode normalisation at " + ", ".join(paths[:5]), where))
    return out

