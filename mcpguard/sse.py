"""Minimal Server-Sent Events parsing and serialisation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import AsyncIterator


@dataclass
class Event:
    event: str | None = None
    data: str = ""
    id: str | None = None
    retry: str | None = None


async def parse(lines: AsyncIterator[str], max_event_bytes: int = 8 * 1024 * 1024) -> AsyncIterator[Event]:
    ev, data, eid, retry, size = None, [], None, None, 0
    async for line in lines:
        if line == "":
            if data or ev or eid is not None or retry is not None:
                yield Event(ev, "\n".join(data), eid, retry)
            ev, data, eid, retry, size = None, [], None, None, 0
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            ev = value
        elif field == "data":
            size += len(value)
            if size > max_event_bytes:
                raise ValueError("SSE event too large")
            data.append(value)
        elif field == "id":
            eid = value
        elif field == "retry":
            retry = value
    if data:
        yield Event(ev, "\n".join(data), eid, retry)


def serialize(event: str | None, data: str, eid: str | None = None, retry: str | None = None) -> bytes:
    parts = []
    if event:
        parts.append(f"event: {event}")
    if eid is not None:
        parts.append(f"id: {eid}")
    if retry is not None:
        parts.append(f"retry: {retry}")
    parts.extend(f"data: {line}" for line in data.split("\n"))
    return ("\n".join(parts) + "\n\n").encode()


def message(obj, eid: str | None = None, event: str | None = "message") -> bytes:
    return serialize(event, json.dumps(obj, ensure_ascii=False, separators=(",", ":")), eid)
