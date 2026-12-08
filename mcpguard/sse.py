"""Minimal Server-Sent Events parsing and serialisation.

Security properties:
  - memory per stream is bounded: lines are split from the raw byte stream by our own splitter,
    which refuses a line longer than the cap *before* buffering more of it, so an upstream that
    never sends a newline cannot grow the proxy's memory (httpx's aiter_lines buffers the whole line);
  - serialisation goes through wire.dumps (ASCII-only), and the frame is encoded with
    backslashreplace, so no payload can crash the encoder.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import AsyncIterator

from .wire import MAX_MESSAGE_BYTES, TooLarge, dumps

SSE_TYPE = "text/event-stream"
KEEPALIVE_SECONDS = 15         # comment interval on idle streams, below common proxy idle timeouts (30-60 s)
KEEPALIVE = b": keepalive\n\n"

_EOL = re.compile(rb"\r\n|\r|\n")


@dataclass
class Event:
    event: str | None = None
    data: str = ""
    id: str | None = None
    retry: str | None = None


async def lines(chunks: AsyncIterator[bytes], max_line: int) -> AsyncIterator[str]:
    """Split a byte stream into SSE lines (CRLF, CR or LF), refusing any line over `max_line` bytes."""
    buf = bytearray()
    async for chunk in chunks:
        scan = max(0, len(buf) - 1)   # a CR at the end of the previous chunk may pair with an LF now
        buf += chunk
        start = 0
        for m in _EOL.finditer(buf, scan):
            if m.group() == b"\r" and m.end() == len(buf):
                break                 # wait for the next chunk: this CR may be the first half of CRLF
            yield buf[start:m.start()].decode("utf-8", "replace")
            start = m.end()
        del buf[:start]
        if len(buf) > max_line:
            raise TooLarge(f"SSE line exceeds {max_line} bytes")
    if buf:
        yield buf.rstrip(b"\r").decode("utf-8", "replace")


async def parse(chunks: AsyncIterator[bytes], max_event_bytes: int = MAX_MESSAGE_BYTES) -> AsyncIterator[Event]:
    """Parse SSE events from raw bytes (e.g. `response.aiter_bytes()`); raises TooLarge past the cap."""
    ev, data, eid, retry, size = None, [], None, None, 0
    async for line in lines(chunks, max_event_bytes):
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
                raise TooLarge("SSE event too large")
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
    return ("\n".join(parts) + "\n\n").encode("utf-8", "backslashreplace")


def message(obj, eid: str | None = None, event: str | None = "message") -> bytes:
    return serialize(event, dumps(obj), eid)
