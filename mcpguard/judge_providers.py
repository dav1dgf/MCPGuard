"""LLM providers for the judge: any OpenAI-compatible endpoint (Groq, OpenAI, Ollama, vLLM,
llama.cpp), the Anthropic Messages API, or the local `claude` CLI (the operator's Claude
subscription). No SDK dependencies; httpx only.

A provider turns (system, user, max_tokens) into (text, usage). It raises PermanentError when
the provider answered but a retry cannot help, httpx errors for transport and HTTP failures
(the judge decides what to retry), and never interprets the verdict.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import tempfile

import httpx

from .config import DEFAULTS

DEFAULT_ANTHROPIC_BASE = "https://api.anthropic.com"
ANTHROPIC_MAX_TOKENS = 2048   # the Messages API requires max_tokens; used when the caller gives none
SEED = 0                      # fixed sampling seed for providers that accept one (repeatable verdicts)

# Environment passed to the `claude` CLI. Everything else (other providers' API keys, cloud credentials)
# is withheld. Subscription login lives under HOME (or CLAUDE_CONFIG_DIR; USER/LOGNAME for the macOS
# keychain); API-key, OAuth-token, gateway and proxy setups use the variables below. Add others (e.g.
# Bedrock/Vertex credentials) with judge.env_passthrough.
CLI_ENV_ALLOW = (
    "PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "XDG_CONFIG_HOME",
    "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy",
    "NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE",
)
CLI_KILL_WAIT_S = 5.0

_LOCAL = re.compile(r"https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?(/|$)", re.I)


class PermanentError(RuntimeError):
    """The provider answered, but retrying cannot help (truncated, refused, not an API response)."""


def _json_body(r: httpx.Response) -> dict:
    try:
        j = r.json()
    except ValueError:
        raise PermanentError(f"provider returned a non-JSON body (HTTP {r.status_code}, "
                             f"{r.headers.get('content-type', 'no content-type')[:40]})") from None
    if not isinstance(j, dict):
        raise PermanentError("provider returned a JSON body that is not an object")
    return j


class Provider:
    """Base class and the disabled provider."""
    name = "none"

    def available(self) -> tuple[bool, str]:
        return False, "judge disabled"

    async def complete(self, system: str, user: str, max_tokens: int | None = None) -> tuple[str, dict]:
        raise NotImplementedError


class OpenAICompat(Provider):
    name = "openai_compat"

    def __init__(self, cfg: dict, client: httpx.AsyncClient):
        self.cfg, self.client = cfg, client
        self.base = cfg.get("base_url", "").rstrip("/")
        self.key_env = cfg.get("api_key_env")

    def available(self):
        if not self.base:
            return False, "judge.base_url not set"
        if self.key_env and not os.getenv(self.key_env) and not _LOCAL.match(self.base):
            return False, f"{self.key_env} not set"
        return True, ""

    async def complete(self, system, user, max_tokens: int | None = None):
        headers = {"Content-Type": "application/json"}
        if self.key_env and os.getenv(self.key_env):
            headers["Authorization"] = f"Bearer {os.environ[self.key_env]}"
        body = {"model": self.cfg["model"], "temperature": 0, "seed": SEED,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"},
                **({"max_tokens": max_tokens} if max_tokens else {}), **(self.cfg.get("extra") or {})}
        r = await self.client.post(f"{self.base}/chat/completions", json=body, headers=headers,
                                   timeout=self.cfg.get("timeout", 60))
        r.raise_for_status()
        j = _json_body(r)
        choices = j.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            err = j.get("error")
            raise PermanentError("provider returned no choices" + (f": {str(err)[:120]}" if err else ""))
        finish = choices[0].get("finish_reason")
        if finish in ("length", "content_filter"):
            raise PermanentError(f"judge output cut off (finish_reason={finish})")
        content = (choices[0].get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise PermanentError("judge returned empty content")
        return content, j.get("usage") or {}


def _anthropic_base(cfg: dict) -> str:
    """The configured base_url, unless it is just the global default (an OpenAI-compatible URL inherited
    from config defaults); a trailing /v1 is dropped because the path below adds it."""
    base = (cfg.get("base_url") or "").rstrip("/")
    if not base or base == DEFAULTS["judge"]["base_url"].rstrip("/"):
        return DEFAULT_ANTHROPIC_BASE
    return base[:-3] if base.endswith("/v1") else base


class Anthropic(Provider):
    name = "anthropic"

    def __init__(self, cfg: dict, client: httpx.AsyncClient):
        self.cfg, self.client = cfg, client
        self.key_env = cfg.get("api_key_env") or "ANTHROPIC_API_KEY"

    def available(self):
        return (True, "") if os.getenv(self.key_env) else (False, f"{self.key_env} not set")

    async def complete(self, system, user, max_tokens: int | None = None):
        r = await self.client.post(
            f"{_anthropic_base(self.cfg)}/v1/messages",
            headers={"x-api-key": os.environ[self.key_env], "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": self.cfg["model"], "max_tokens": max_tokens or ANTHROPIC_MAX_TOKENS, "temperature": 0,
                  "system": system, "messages": [{"role": "user", "content": user}]},
            timeout=self.cfg.get("timeout", 60))
        r.raise_for_status()
        j = _json_body(r)
        stop = j.get("stop_reason")
        if stop in ("max_tokens", "refusal", "model_context_window_exceeded"):
            raise PermanentError(f"judge output unusable (stop_reason={stop})")
        content = j.get("content")
        if not isinstance(content, list):
            err = j.get("error")
            raise PermanentError("provider returned no content" + (f": {str(err)[:120]}" if err else ""))
        text = "".join(b.get("text", "") for b in content
                       if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
        u = j.get("usage") or {}
        return text, {"prompt_tokens": u.get("input_tokens"), "completion_tokens": u.get("output_tokens")}


async def _kill_tree(proc: asyncio.subprocess.Process) -> None:
    """SIGKILL the CLI and everything it started (it runs in its own session), then reap it."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass
    try:
        await asyncio.wait_for(proc.wait(), CLI_KILL_WAIT_S)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        pass


class ClaudeCLI(Provider):
    """Runs `claude -p` with no tools: uses the operator's Claude subscription.

    The child gets a minimal environment (CLI_ENV_ALLOW + judge.env_passthrough), an empty temporary
    working directory, and is killed with its process group on timeout or cancellation."""
    name = "claude_cli"

    def __init__(self, cfg: dict, client=None):
        self.cfg = cfg
        self.bin = cfg.get("command") or "claude"

    def available(self):
        return (True, "") if shutil.which(self.bin) else (False, f"`{self.bin}` not on PATH")

    def _env(self) -> dict[str, str]:
        names = set(CLI_ENV_ALLOW) | set(self.cfg.get("env_passthrough") or [])
        return {k: v for k, v in os.environ.items() if k in names}

    async def complete(self, system, user, max_tokens: int | None = None):
        # The CLI has no output-token option; `max_tokens` is accepted for the common interface.
        args = [self.bin, "-p", "--output-format", "json", "--system-prompt", system, "--tools", "",
                "--strict-mcp-config", "--no-session-persistence", "--setting-sources", ""]
        if self.cfg.get("model"):
            args += ["--model", self.cfg["model"]]
        with tempfile.TemporaryDirectory(prefix="mcpguard-judge-") as cwd:
            proc = await asyncio.create_subprocess_exec(
                *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, cwd=cwd, env=self._env(), start_new_session=True)
            try:
                out, err = await asyncio.wait_for(proc.communicate(user.encode()), self.cfg.get("timeout", 120))
            except BaseException:
                await _kill_tree(proc)
                raise
        if proc.returncode != 0:
            raise RuntimeError(f"claude exited {proc.returncode}: {err.decode(errors='replace')[:200]}")
        try:
            j = json.loads(out)
        except ValueError:
            raise PermanentError("claude CLI printed non-JSON output") from None
        if not isinstance(j, dict) or not isinstance(j.get("result", ""), str):
            raise PermanentError("claude CLI output has no text result")
        u = j.get("usage") or {}
        return j.get("result", ""), {"prompt_tokens": (u.get("input_tokens") or 0)
                                     + (u.get("cache_creation_input_tokens") or 0)
                                     + (u.get("cache_read_input_tokens") or 0),
                                     "completion_tokens": u.get("output_tokens"),
                                     "cost_usd": j.get("total_cost_usd")}


def make_provider(cfg: dict, client: httpx.AsyncClient) -> Provider:
    if not cfg.get("enabled", True):
        return Provider()
    p = cfg.get("provider", "openai_compat")
    if p in ("openai_compat", "groq", "openai", "ollama", "vllm"):
        return OpenAICompat(cfg, client)
    if p == "anthropic":
        return Anthropic(cfg, client)
    if p == "claude_cli":
        return ClaudeCLI(cfg)
    return Provider()
