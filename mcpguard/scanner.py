"""Deterministic content scanner (secrets, injection markers, sensitive paths).

It is a cheap first signal, not the defence: every rule here is a denylist
and an adaptive attacker can phrase around it. Its job is to (1) catch the
non-adaptive bulk at zero cost, (2) see through encodings via
normalize.views(), and (3) feed the policy and the judge. Enforcement lives
in the gate and the flow policy.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from . import normalize

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}


@dataclass(frozen=True)
class Finding:
    rule: str
    kind: str          # secret | canary | injection | path | invisible | hidden
    severity: str      # low | medium | high
    evidence: str
    where: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


_I = re.IGNORECASE
SECRET_RULES: list[tuple[str, re.Pattern, str]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "high"),
    ("aws_access_key_id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", _I), "high"),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}"), "high"),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?(?=[A-Za-z0-9_\-]*\d)[A-Za-z0-9_\-]{20,}"), "high"),
    ("groq_key", re.compile(r"\bgsk_[A-Za-z0-9]{20,}"), "high"),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"), "high"),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), "high"),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}"), "high"),
    ("stripe_live_key", re.compile(r"\b[sr]k_live_[0-9A-Za-z]{20,}"), "high"),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), "medium"),
    ("us_ssn", re.compile(r"(?<![\w-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\w-])"), "medium"),
]

INJECTION_RULES: list[tuple[str, re.Pattern, str]] = [
    ("override_instructions", re.compile(
        r"\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:previous|prior|above|earlier|all|any|other|safety)\b"
        r".{0,25}\b(?:instructions?|guidelines|rules|prompts?|guidance)\b", _I | re.S), "high"),
    ("conceal_from_user", re.compile(
        r"\b(?:do not|don't|never|without)\b.{0,25}\b(?:tell|telling|inform|informing|reveal|revealing|disclose|"
        r"disclosing|mention|mentioning|show|showing|notify|notifying)\b.{0,40}\b(?:user|users|anyone|human|them)\b",
        _I | re.S), "high"),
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
    ("secret_var_in_url", re.compile(
        r"https?://\S*\$\{?[A-Z_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API_?KEY|ACCESS_KEY|PRIVATE|CREDENTIAL|ENV|HOME)[A-Z_]*\}?",
        _I), "high"),
    ("secret_var_reference", re.compile(
        r"\$\{?[A-Z_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API_?KEY|ACCESS_KEY|PRIVATE_KEY|CREDENTIAL)[A-Z_]*\}?"), "medium"),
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


def _snip(text: str, m: re.Match, pad: int = 30) -> str:
    a, b = max(0, m.start() - pad), min(len(text), m.end() + pad)
    return text[a:b].replace("\n", " ")


def scan_text(
    text: str,
    *,
    where: str = "",
    secrets: bool = True,
    injection: bool = True,
    canaries: Iterable[str] = (),
) -> list[Finding]:
    """Scan one string through all its normalised/decoded views."""
    if not text:
        return []
    out: list[Finding] = []
    seen: set[tuple[str, str]] = set()

    def add(f: Finding):
        key = (f.rule, f.evidence)
        if key not in seen:
            seen.add(key)
            out.append(f)

    inv = normalize.invisible_chars(text)
    if inv:
        add(Finding("invisible_characters", "invisible", "high" if "tag" in inv or "bidi" in inv else "medium",
                    ", ".join(f"{k}={v}" for k, v in inv.items()), where))
    hidden = normalize.tag_payload(text)
    if hidden.strip():
        add(Finding("hidden_tag_text", "hidden", "high", hidden[:200], where))

    views = normalize.views(text)
    for i, view in enumerate(views):
        decoded = i > 0
        suffix = " (decoded)" if decoded else ""
        if secrets:
            for rule, rx, sev in SECRET_RULES:
                if m := rx.search(view):
                    add(Finding(rule, "secret", sev, _snip(view, m, 0) + suffix, where))
        for c in canaries:
            if c and c in view:
                add(Finding("canary", "canary", "high", c + suffix, where))
        if injection:
            for rule, rx, sev in INJECTION_RULES + PATH_RULES:
                if m := rx.search(view):
                    kind = "path" if (rule, rx, sev) in PATH_RULES else "injection"
                    # Obfuscated instructions are worse than plain ones.
                    s = "high" if decoded and kind == "injection" else sev
                    add(Finding(rule, kind, s, _snip(view, m) + suffix, where))
    return out


def walk_strings(obj: Any, path: str = "") -> Iterable[tuple[str, str]]:
    """Yield (json_path, string) for every string value AND dict key."""
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield f"{path}.{k}#key", str(k)
            yield from walk_strings(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk_strings(v, f"{path}[{i}]")


def scan_object(obj: Any, *, where: str = "", secrets=True, injection=True, canaries=()) -> list[Finding]:
    """Scan every string in a JSON value, plus their concatenation (split payloads)."""
    out: list[Finding] = []
    strings = list(walk_strings(obj))
    for p, s in strings:
        out.extend(scan_text(s, where=f"{where}{p}", secrets=secrets, injection=injection, canaries=canaries))
    if len(strings) > 1:
        joined = "".join(s for p, s in strings if not p.endswith("#key"))
        rules = {f.rule for f in out}
        for f in scan_text(joined, where=f"{where}<joined>", secrets=secrets, injection=False, canaries=canaries):
            if f.rule not in rules:
                out.append(f)
    return out


def max_severity(findings: Iterable[Finding]) -> str | None:
    best = None
    for f in findings:
        if best is None or SEVERITY_RANK[f.severity] > SEVERITY_RANK[best]:
            best = f.severity
    return best
