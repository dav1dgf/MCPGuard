"""Canonical form and hash of MCP definitions (tools, prompts, resources).

The hash covers *every* field the server sends, not only name, description and
inputSchema: poisoning `title`, `annotations`, `outputSchema` or `_meta` must
count as a change. It is taken after a normalisation that keeps meaning-bearing
characters (invisible characters are NOT removed: they can carry payloads) and
drops meaning-free variation (key order, Unicode composition, runs of
whitespace), so reformatting a definition is not reported as a rug pull.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Any, Iterator

from .normalize import collapse_ws


def _norm_str(s: str) -> str:
    return collapse_ws(unicodedata.normalize("NFC", s))


MAX_DEPTH = 64  # JSON nesting accepted in definitions; real schemas use fewer than ten levels
_PATH_CUT = "…"


def _norm_dict_keys(obj: dict, ignore: frozenset[str]) -> list[tuple[str, Any]]:
    """(normalised key, value) pairs of a dict. Keys that only differ in meaning-free ways
    would merge and drop one value from the hash, so a change to it would go unnoticed: each
    one is kept apart, under a key derived from its exact code points."""
    items = [(k, v) for k, v in obj.items() if k not in ignore]
    groups: dict[str, int] = {}
    for k, _ in items:
        nk = _norm_str(str(k))
        groups[nk] = groups.get(nk, 0) + 1
    out = []
    for k, v in items:
        nk = _norm_str(str(k))
        if groups[nk] > 1:
            nk = f"{nk}\x00{str(k).encode('unicode_escape').decode('ascii')}"
        out.append((nk, v))
    return out


def _norm(root: Any, ignore: frozenset[str]) -> Any:
    """Normalised copy of a JSON value. Iterative, so no nesting depth overflows the stack;
    `ignore` applies to the top-level keys only."""
    holder: list[Any] = [None]
    stack: list[tuple[Any, Any, Any, frozenset[str]]] = [(root, holder, 0, ignore)]
    while stack:
        obj, parent, slot, ign = stack.pop()
        if isinstance(obj, str):
            parent[slot] = _norm_str(obj)
        elif isinstance(obj, dict):
            parent[slot] = d = {}
            for nk, v in _norm_dict_keys(obj, ign):
                d[nk] = None  # keep insertion order; the value is filled in when popped
                stack.append((v, d, nk, frozenset()))
        elif isinstance(obj, list):
            parent[slot] = lst = [None] * len(obj)
            stack.extend((v, lst, i, frozenset()) for i, v in enumerate(obj))
        else:
            parent[slot] = obj
    return holder[0]


def child_path(path: str, segment: str, depth: int) -> str:
    """JSON path of a child at `depth`. Paths stop growing past MAX_DEPTH levels and end in
    "…", so walking a pathologically deep value costs linear, not quadratic, time and memory."""
    if depth < MAX_DEPTH:
        return path + segment
    return path if path.endswith(_PATH_CUT) else path + _PATH_CUT


def iter_containers(obj: Any, path: str = "", *, max_depth: int | None = None,
                    paths: bool = True) -> Iterator[tuple[dict | list, str, int]]:
    """Yield (container, json_path, depth) for every dict and list in `obj`, in document order
    (pre-order). Containers at depth `max_depth` or deeper are neither yielded nor entered.
    Iterative, so no input depth can overflow the stack; with `paths=False` every path is ""
    (callers that only need depth or size skip building them)."""
    stack: list[tuple[Any, str, int]] = [(obj, path, 0)]
    while stack:
        o, p, depth = stack.pop()
        if not isinstance(o, (dict, list)) or (max_depth is not None and depth >= max_depth):
            continue
        yield o, p, depth
        if isinstance(o, dict):
            children = [(v, child_path(p, f".{k}", depth) if paths else "", depth + 1) for k, v in o.items()]
        else:
            children = [(v, child_path(p, f"[{i}]", depth) if paths else "", depth + 1) for i, v in enumerate(o)]
        stack.extend(reversed(children))


def too_deep(obj: Any, limit: int = MAX_DEPTH) -> bool:
    """True if `obj` nests dicts/lists deeper than `limit`. Safe on any input."""
    return any(depth >= limit for _, _, depth in iter_containers(obj, paths=False))


def key_collisions(obj: Any, path: str = "", *, max_depth: int | None = None) -> list[str]:
    """JSON paths of objects that hold two keys made identical by normalisation.
    Containers at depth `max_depth` or deeper are not examined."""
    out: list[str] = []
    for o, p, _ in iter_containers(obj, path, max_depth=max_depth):
        if isinstance(o, dict):
            seen: set[str] = set()
            for k in o:
                nk = _norm_str(str(k))
                if nk in seen:
                    out.append(f"{p or '$'}.{nk}")
                seen.add(nk)
    return out


def _children(obj: dict | list, path: str, depth: int) -> Iterator[tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = child_path(path, f".{k}", depth)
            yield f"{p}#key", str(k)
            yield p, v
    else:
        for i, v in enumerate(obj):
            yield child_path(path, f"[{i}]", depth), v


def walk_strings(obj: Any, path: str = "", *, max_depth: int | None = None) -> Iterator[tuple[str, str]]:
    """Yield (json_path, string) for every string value AND dict key, in document order.

    Iterative, so no input depth can overflow the stack. Containers at depth `max_depth` or
    deeper are not entered: callers that pass it must report too_deep() themselves
    (scanner.scan_object does). Paths stop growing past MAX_DEPTH levels and end in "…",
    which keeps a walk of a pathologically deep value linear."""
    stack: list[Iterator[tuple[str, Any]]] = [iter(((path, obj),))]
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
            continue
        p, o = item
        if isinstance(o, str):
            yield p, o
        elif isinstance(o, (dict, list)):
            depth = len(stack) - 1
            if max_depth is None or depth < max_depth:
                stack.append(_children(o, p, depth))


def canonical(defn: dict, ignore_fields: frozenset[str] | set[str] = frozenset()) -> dict:
    """Normalised copy of a definition. `None` and missing keys are treated alike."""
    return _norm({k: v for k, v in defn.items() if v is not None}, frozenset(ignore_fields))


def canonical_json(defn: dict, ignore_fields: frozenset[str] | set[str] = frozenset()) -> str:
    return json.dumps(canonical(defn, ignore_fields), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def definition_hash(defn: dict, ignore_fields: frozenset[str] | set[str] = frozenset()) -> str:
    # surrogatepass: JSON input can carry a lone surrogate (\ud800), which strict UTF-8 refuses.
    return hashlib.sha256(canonical_json(defn, ignore_fields).encode("utf-8", "surrogatepass")).hexdigest()


def text_of(defn: dict) -> str:
    """All human/model-readable text in a definition, for scanning and cross-tool matching."""
    return "\n".join(s for _, s in walk_strings(defn))
