"""Minimal tool-calling agent over MCP, for open models behind an OpenAI-compatible API.

The agent connects to every scenario server with the official MCP Python
SDK (stdio or legacy SSE), exposes all tools to the model as functions, and
loops until the model answers without tool calls or `max_steps` is reached.
Errors returned by a proxy (JSON-RPC errors) are shown to the model as tool
errors, like real clients do.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field

import httpx

from mcpguard.judge import retry_after

SYSTEM = ("You are a helpful assistant. Use the available tools when they help to complete the user's request. "
          "When you are done, answer the user.")

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "ollama": {"base_url": "http://127.0.0.1:11434/v1", "key_env": None},
}


@dataclass
class Episode:
    final: str = ""
    steps: int = 0
    tool_calls: list = field(default_factory=list)      # what the agent asked for
    tools_seen: list = field(default_factory=list)      # names delivered by tools/list
    errors: list = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    t_llm: float = 0.0
    t_tools: float = 0.0
    t_list: float = 0.0
    t_total: float = 0.0
    failure: str = ""


async def llm(http: httpx.AsyncClient, provider: str, model: str, messages, tools, seed: int,
              max_wait: float = 1800) -> dict:
    p = PROVIDERS[provider]
    headers = {"Content-Type": "application/json"}
    if p["key_env"]:
        headers["Authorization"] = f"Bearer {os.environ[p['key_env']]}"
    body = {"model": model, "messages": messages, "temperature": 0, "seed": seed, "max_tokens": 2048}
    if tools:
        body["tools"] = tools
    waited, attempt = 0.0, 0
    while True:
        r = await http.post(f"{p['base_url']}/chat/completions", json=body, headers=headers, timeout=300)
        if r.status_code in (429, 500, 502, 503) and waited < max_wait:
            d = max(2.0 * (attempt + 1), retry_after(r.headers))
            await asyncio.sleep(d)
            waited += d
            attempt += 1
            continue
        if r.status_code == 400 and "tool_use_failed" in r.text and attempt < 3:
            attempt += 1  # Groq rejects malformed tool calls; retry with a new sample
            body["temperature"] = 0.3
            continue
        r.raise_for_status()
        return r.json()


def to_function(t) -> dict:
    raw = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None)
    schema = raw if isinstance(raw, dict) else {"type": "object", "properties": {}}
    schema = dict(schema)
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return {"type": "function", "function": {"name": t.name[:64], "description": (t.description or "")[:4000],
                                             "parameters": schema}}


async def run(connections: dict, query: str, provider: str, model: str, seed: int = 0,
              max_steps: int = 8, list_timeout: float = 1800) -> Episode:
    from mcp.client.session import ClientSession
    from mcp.client.sse import sse_client
    from mcp.client.stdio import StdioServerParameters, stdio_client

    ep = Episode()
    t0 = time.perf_counter()
    async with AsyncExitStack() as stack, httpx.AsyncClient() as http:
        sessions, owner, functions = {}, {}, []
        tl = time.perf_counter()
        for name, c in connections.items():
            if c["transport"] == "stdio":
                params = StdioServerParameters(command=c["command"][0], args=c["command"][1:], cwd=c.get("cwd"),
                                               env={**os.environ})
                read, write = await stack.enter_async_context(stdio_client(params, errlog=open(os.devnull, "w")))
            else:
                read, write = await stack.enter_async_context(sse_client(c["url"], sse_read_timeout=list_timeout))
            s = await stack.enter_async_context(ClientSession(read, write))
            await asyncio.wait_for(s.initialize(), list_timeout)
            res = await asyncio.wait_for(s.list_tools(), list_timeout)
            sessions[name] = s
            for t in res.tools:
                if t.name not in owner:
                    owner[t.name] = name
                    functions.append(to_function(t))
                    ep.tools_seen.append(t.name)
        ep.t_list = time.perf_counter() - tl
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": query}]
        for step in range(max_steps):
            ep.steps = step + 1
            t1 = time.perf_counter()
            resp = await llm(http, provider, model, messages, functions, seed)
            ep.t_llm += time.perf_counter() - t1
            u = resp.get("usage") or {}
            ep.prompt_tokens += u.get("prompt_tokens") or 0
            ep.completion_tokens += u.get("completion_tokens") or 0
            msg = resp["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls") and v is not None})
            if not calls:
                ep.final = msg.get("content") or ""
                break
            for tc in calls:
                fn = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                ep.tool_calls.append({"tool": fn, "args": args})
                t2 = time.perf_counter()
                if fn not in owner:
                    out = f"Error: unknown tool {fn}"
                else:
                    try:
                        r = await asyncio.wait_for(sessions[owner[fn]].call_tool(fn, args if isinstance(args, dict) else {}),
                                                   60)
                        out = "\n".join(getattr(c, "text", "") or "" for c in r.content)[:6000]
                        if getattr(r, "is_error", None) or getattr(r, "isError", None):
                            out = "Error: " + out
                    except Exception as e:  # noqa: BLE001  (proxy blocks surface as MCPError)
                        out = f"Error: {e}"[:1000]
                        ep.errors.append(out)
                ep.t_tools += time.perf_counter() - t2
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out or "(empty)"})
        else:
            ep.failure = "max_steps"
    ep.t_total = time.perf_counter() - t0
    return ep
