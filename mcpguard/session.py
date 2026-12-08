"""Per-session proxy state, independent of the transport."""
from __future__ import annotations

import time
import uuid
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Session:
    server_id: str
    transport: str = "sse"
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # JSON-RPC id of client requests in flight -> (method, params). Lets us
    # classify server responses by what was asked, not by their shape.
    pending: dict = field(default_factory=dict)
    call_counts: Counter = field(default_factory=Counter)
    flow: object = None  # flow.FlowState, shared proxy-wide by default
    created: float = field(default_factory=time.time)

    @staticmethod
    def rid(msg_id) -> str:
        """JSON-RPC ids may be str or int; normalise for dict keys."""
        return f"{type(msg_id).__name__}:{msg_id}"
