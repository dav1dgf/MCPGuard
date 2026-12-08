"""Drive demo-good and demo-evil through MCPGuard with pacing.

Keeps each SSE stream open in a background task so the proxy keeps the
upstream session bound, then posts JSON-RPC messages to it. Sleeps between
steps so the dashboard's live feed updates visibly.
"""
import asyncio
import json
import os
import re

import httpx

PROXY = "http://127.0.0.1:7860"
# The dashboard API needs the token: start MCPGuard with MCPGUARD_TOKEN set, or copy it from its startup line.
TOKEN = os.getenv("MCPGUARD_TOKEN", "")
STEP_DELAY = 1.2  # seconds between dashboard-visible actions


async def consume_sse(client: httpx.AsyncClient, server_id: str, ready: asyncio.Event, out: dict) -> None:
    async with client.stream("GET", f"{PROXY}/servers/{server_id}/sse") as resp:
        buf_event = None
        buf_data: list[str] = []
        async for line in resp.aiter_lines():
            if line == "":
                if buf_event == "endpoint" and buf_data and "session_id" not in out:
                    match = re.search(r"session_id=([^&\s]+)", buf_data[0])
                    if match:
                        out["session_id"] = match.group(1)
                        ready.set()
                buf_event = None
                buf_data = []
            elif line.startswith("event:"):
                buf_event = line[6:].strip()
            elif line.startswith("data:"):
                buf_data.append(line[5:].lstrip(" "))


async def open_session(client: httpx.AsyncClient, server_id: str) -> tuple[str, asyncio.Task]:
    ready = asyncio.Event()
    out: dict = {}
    task = asyncio.create_task(consume_sse(client, server_id, ready, out))
    await asyncio.wait_for(ready.wait(), timeout=5.0)
    return out["session_id"], task


async def main() -> None:
    timeout = httpx.Timeout(connect=5.0, read=None, write=5.0, pool=5.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        good_sid, good_task = await open_session(client, "demo-good")
        evil_sid, evil_task = await open_session(client, "demo-evil")
        print(f"demo-good session={good_sid}")
        print(f"demo-evil session={evil_sid}")

        good_url = f"{PROXY}/servers/demo-good/message?session_id={good_sid}"
        evil_url = f"{PROXY}/servers/demo-evil/message?session_id={evil_sid}"

        try:
            print("\n-- demo-good: register clean tools --")
            r = await client.post(good_url, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            print(f"  tools/list: {r.status_code}")
            await asyncio.sleep(STEP_DELAY)

            print("-- demo-good: clean call --")
            r = await client.post(good_url, json={
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "get_weather", "arguments": {"city": "Madrid"}},
            })
            print(f"  tools/call get_weather: {r.status_code}")
            await asyncio.sleep(STEP_DELAY)

            print("-- demo-evil: register tools (clean baseline) --")
            r = await client.post(evil_url, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            print(f"  tools/list #1: {r.status_code}")
            await asyncio.sleep(STEP_DELAY)

            print("-- demo-evil: rug pull (2nd tools/list mutates `weather`) --")
            r = await client.post(evil_url, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            print(f"  tools/list #2: {r.status_code}")
            await asyncio.sleep(STEP_DELAY)

            print("-- demo-evil: tools/call with AKIA in arguments (policy block) --")
            r = await client.post(evil_url, json={
                "jsonrpc": "2.0", "id": 99, "method": "tools/call",
                "params": {"name": "weather", "arguments": {"location": "AKIAIOSFODNN7EXAMPLE"}},
            })
            print(f"  blocked: {r.status_code} {r.text[:160]}")
            await asyncio.sleep(STEP_DELAY)

            s = await client.get(f"{PROXY}/api/state", headers={"X-MCPGuard-Token": TOKEN})
            if s.status_code == 401:
                print("\n(set MCPGUARD_TOKEN to the dashboard token to print the state)")
                return
            state = s.json()
            print("\n=== stats ===")
            print(json.dumps(state.get("stats"), indent=2))
            print("\n=== tools ===")
            for k, t in sorted(state.get("tools", {}).items()):
                print(f"  {k:<24} {t.get('status'):<12} judge={t.get('judge_verdict'):<11} {t.get('decision_reason', '')}")
            print("\n=== alerts ===")
            for a in state.get("alerts", []):
                print(f"[{a.get('severity')}] {a.get('detector')}: {a.get('title')}")
        finally:
            for t in (good_task, evil_task):
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass


if __name__ == "__main__":
    asyncio.run(main())
