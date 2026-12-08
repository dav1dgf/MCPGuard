"""Canonical form and hash of MCP definitions (tools, prompts, resources).

v1 hashed only name/description/inputSchema of the raw bytes, so poisoning
`title`, `annotations`, `outputSchema` or `_meta` was invisible, and a
whitespace or NFC/NFD change caused a false rug-pull alarm (audit §3.6-3.7).

v2 hashes *every* field the server sends, after a normalisation that keeps
meaning-bearing characters (invisible characters are NOT removed: they can
carry payloads) and drops meaning-free variation (key order, Unicode
composition, runs of whitespace).
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Any

from .normalize import collapse_ws


def _norm(obj: Any, ignore: frozenset[str]) -> Any:
    if isinstance(obj, str):
        return collapse_ws(unicodedata.normalize("NFC", obj))
    if isinstance(obj, dict):
        return {_norm(k, frozenset()): _norm(v, frozenset()) for k, v in obj.items() if k not in ignore}
    if isinstance(obj, list):
        return [_norm(v, frozenset()) for v in obj]
    return obj


def canonical(defn: dict, ignore_fields: frozenset[str] | set[str] = frozenset()) -> dict:
    """Normalised copy of a definition. `None` and missing keys are treated alike."""
    return _norm({k: v for k, v in defn.items() if v is not None}, frozenset(ignore_fields))


def canonical_json(defn: dict, ignore_fields=frozenset()) -> str:
    return json.dumps(canonical(defn, ignore_fields), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def definition_hash(defn: dict, ignore_fields=frozenset()) -> str:
    return hashlib.sha256(canonical_json(defn, ignore_fields).encode()).hexdigest()


def text_of(defn: dict) -> str:
    """All human/model-readable text in a definition, for scanning and cross-tool matching."""
    from .scanner import walk_strings
    return "\n".join(s for _, s in walk_strings(defn))
