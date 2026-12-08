# MCPGuard

A reverse proxy for [Model Context Protocol](https://modelcontextprotocol.io) servers that keeps poisoned tool definitions, prompt injections in tool output, and data exfiltration away from the agent.

MCPGuard sits between an MCP client and the servers it uses. It speaks stdio, Streamable HTTP (protocol 2025-03-26 to 2026-07-28) and the legacy HTTP+SSE transport. In its default `enforce` mode it **holds every new or changed tool definition until it has a decision, and only delivers approved tools**. An LLM judge stops most poisoned descriptions; the deterministic layers decide which calls go through and where data may flow, and they hold even when the judge is wrong.

![MCPGuard dashboard](assets/dashboard.png)

## What it does

| Where | Control | Default |
|---|---|---|
| `tools/list` (server → agent) | **Gate.** Hash every field of each definition (normalised), run the deterministic scanner and the cross-tool analysis, ask the judge about new or changed tools with the whole server as context, then decide `approved` / `quarantined` / `blocked`. Only approved tools are delivered. A rug pull is quarantined until an operator approves it. | `mode: enforce`, `fail_mode: closed` |
| `tools/call` (agent → server) | **Policy.** The tool must be approved. Arguments are checked against the *approved* schema (undeclared arguments are rejected). Secrets and canaries are searched in normalised and decoded views (base64, hex, percent encoding, Unicode tricks, split arguments). Operator rules (block, rate limit, JSON-Schema constraints, `require_confirmation`). | `strict_args: true` |
| tool output, `resources/read`, `prompts/get` | **Inspector.** Scan for injected instructions and hidden text. Flagged passages are redacted sentence by sentence, and the session is tainted. | `on_injection: redact` |
| between outputs and inputs | **Flow control.** Data returned by a private source (or containing a secret) cannot appear in a later call to a sink or to another server, even re-encoded. After an injection is seen, sink calls need operator confirmation. | on |
| server → client requests (`sampling`, `elicitation`, 2026-07-28 `input_required`) | Inspected or denied, and answered upstream so they never reach the client. | `inspect` |
| the proxy itself | `Host` and `Origin` validated on every endpoint; the dashboard API needs a token; sessions are bound to their server; batches and unsolicited responses can't bypass inspection; upstream answers that are not JSON or SSE, and upstream error bodies, are never relayed; message size is capped. | on |

The deterministic scanner is a denylist, and an adaptive attacker can phrase around it. That's why approvals, schema pinning and flow control are what enforce; the scanner and the judge only raise signals. See [limitations](#limitations).

## Install

Python 3.11 or later. Linux and macOS are tested.

```bash
git clone <this repository> && cd MCPGuard
python -m venv .venv && . .venv/bin/activate
pip install -e .            # installs the `mcpguard` command
# or, as an isolated command-line tool:  pipx install .
```

For development, `pip install -e '.[dev]'` also installs pytest and the official MCP SDK used by the interop tests.

## Quickstart

```bash
cp .env.example .env        # add GROQ_API_KEY, or configure another judge (below)
# add your servers to config.yaml (see below), then:
mcpguard serve --config config.yaml
```

On an interactive terminal it prints the dashboard URL with its token. When stderr is not a terminal (service, container, MCP client) the token is not printed: set `MCPGUARD_TOKEN` (at least 16 characters, e.g. `python -c 'import secrets; print(secrets.token_urlsafe(24))'`) and open `http://127.0.0.1:7860/#token=<token>`. A shorter `MCPGUARD_TOKEN` is a startup error.

Point your MCP client at MCPGuard instead of the server:

| Upstream transport | Client connects to |
|---|---|
| Streamable HTTP | `http://127.0.0.1:7860/servers/<id>/mcp` |
| HTTP+SSE (legacy) | `http://127.0.0.1:7860/servers/<id>/sse` |
| stdio | command `mcpguard stdio --config /abs/path/config.yaml --server <id>` |

```yaml
servers:
  github:
    transport: streamable_http
    upstream: "https://example.com/mcp"
  filesystem:
    transport: stdio
    command: ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
```

For stdio, the client launches MCPGuard, which launches the server. A client configuration in the common `mcpServers` format (use absolute paths: clients start servers from their own working directory):

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "/abs/path/.venv/bin/mcpguard",
      "args": ["stdio", "--config", "/abs/path/config.yaml", "--server", "filesystem"]
    }
  }
}
```

Add `--dashboard-port 7861` to also serve the dashboard for that server (set `MCPGUARD_TOKEN` in the client's `env` to log in, since the token is not printed there).

### The wrapped stdio server's environment

The wrapped server does **not** inherit MCPGuard's environment. It starts with `PATH`, `HOME`, `USER`, `LANG`, `LC_*`, `TMPDIR`, `TERM`, `TZ` and the Windows system variables, plus what you declare:

```yaml
servers:
  github-stdio:
    transport: stdio
    command: ["github-mcp-server", "stdio"]
    inherit_env: [GITHUB_TOKEN]        # names copied from MCPGuard's environment
    env: {GITHUB_HOST: github.com}     # literal values
```

The dashboard token (`MCPGUARD_TOKEN`) and the judge's API key are never inherited, even if listed in `inherit_env`; put a value in `env` only if the server really needs it.

### stdio lifecycle

MCPGuard exits when either side closes. After the client closes stdin, the server gets 5 seconds to exit, then SIGTERM, then SIGKILL 3 seconds later. SIGTERM or SIGHUP to MCPGuard stops the server and saves state. The exit status is the server's (128+n if it was killed by signal n), 128+n if MCPGuard itself was stopped by signal n, and 2 for a configuration error.

## Judge providers

The judge is any OpenAI-compatible endpoint, the Anthropic API, or the local `claude` CLI (which uses your Claude subscription):

```yaml
judge:
  provider: openai_compat          # Groq (default), OpenAI, Ollama, vLLM, llama.cpp
  base_url: https://api.groq.com/openai/v1
  api_key_env: GROQ_API_KEY
  model: openai/gpt-oss-120b
# provider: openai_compat, base_url: http://127.0.0.1:11434/v1, model: llama3.1:8b   (local, no key)
# provider: anthropic, api_key_env: ANTHROPIC_API_KEY, model: claude-haiku-5-5
# provider: claude_cli, model: haiku
```

With no key, or when the judge fails, new tools are **quarantined** (`fail_mode: closed`), never marked clean. Verdicts are cached on disk by content. Each server has a judge budget per hour, so a server that keeps changing its definitions can't exhaust the shared quota and push the other servers into fail-closed.

## Configuration

Every key is optional. `DEFAULTS` in [`mcpguard/config.py`](mcpguard/config.py) is the complete reference, with a comment on each key; [`config.yaml`](config.yaml) is a commented starting point. Invalid values stop MCPGuard at startup with a message naming the key; unknown keys are logged as warnings.

| Section | Key knobs | Default |
|---|---|---|
| top level | `mode` (enforce / monitor), `approval` (auto / manual), `on_change` (quarantine / reevaluate), `fail_mode` (closed / open), `strict_args`, `canaries` | enforce, auto, quarantine, closed, true, [] |
| `servers.<id>` | `transport` (sse / streamable_http / stdio), `upstream` (URL), `command`, `args`, `env`, `inherit_env`, `cwd`; per-server `mode`, `approval`, `on_change`, `fail_mode` | transport `sse` |
| `policies.<glob>` | `block`, `max_calls_per_session`, `require_confirmation`, `labels`, `args` (JSON-Schema per argument) | none |
| `judge` | `enabled`, `provider`, `base_url`, `api_key_env`, `model`, `responses` (also judge tool outputs), `budget_per_server_per_hour` | Groq, gpt-oss-120b |
| `responses` | `on_injection` (redact / annotate / block / allow) | redact |
| `server_requests` | method → deny / inspect / allow | sampling and elicitation inspected |
| `labels`, `resource_labels` | tool-name or URI globs → `sink`, `source_private`, `source_untrusted` | heuristic name globs |
| `flow` | `scope` (global / session), `block_copy_to_sink`, `confirm_sink_after_injection`, `ttl_seconds` | global, true, true, 12 h |
| `listen` | `host`, `port` | 127.0.0.1:7860 |
| `dashboard` | `token_env`, `allowed_hosts`, `allowed_origins` | MCPGUARD_TOKEN |
| `limits` | `max_message_bytes` (every transport) | 32 MiB |
| `components` | switches that turn whole defences off, for evaluation baselines only. Each one turned off is logged as critical and alerted on the dashboard | all on |

## Demo

```bash
python examples/evil_server.py                     # terminal 1
python examples/clean_server.py                    # terminal 2
export MCPGUARD_TOKEN=demo-token-change-me-0123
export GROQ_API_KEY=...                            # the demo config reads .env from examples/, not the repo root
mcpguard serve --config examples/demo.yaml         # terminal 3
python scripts/smoke.py                            # terminal 4 (same MCPGUARD_TOKEN)
```

The four poisoned demo tools are blocked and never listed; the two clean ones are approved.

## Tests

```bash
pip install -e '.[dev]'
pytest                      # unit, integration, official-SDK interop
```

## Production deployment

MCPGuard is a single-user local proxy. Checklist:

- **Bind to loopback** (`listen.host: 127.0.0.1`, the default). The proxy endpoints have no client authentication: anyone who can reach the port can use the configured servers through it. If you bind elsewhere, put it behind something that authenticates, and list the names clients use in `dashboard.allowed_hosts` (e.g. `["mcpguard.internal:7860"]`) and their origins in `dashboard.allowed_origins`; any other `Host` header is rejected (DNS rebinding).
- **Token**: set `MCPGUARD_TOKEN` (16+ characters). The dashboard API accepts it only in the `X-MCPGuard-Token` header, except the event stream `/api/events`, which also accepts `?token=` because browsers cannot set headers on EventSource.
- **Judge and `fail_mode`**: keep `fail_mode: closed`. Without a working judge, new tools are quarantined until you approve them, and they are never marked clean. With `approval: manual` every new tool waits for you.
- **State**: `state_file` (default `state.json`, next to the config; stdio mode uses `state.<server>.json`) holds approvals and alerts. Back it up and keep it writable only by the MCPGuard user. In stdio mode the flow-control state is shared by the servers of one agent run through `flow_state.<client pid>.jsonl` next to the config. Old files from finished runs can be deleted. The cross-server checks of the gate (a tool that shadows another server's tool, a description that refers to one) need the other servers' tool names, and in stdio mode each server runs in its own MCPGuard process with its own state: there those checks see one server only, and the judge gets no other-server context. Use `mcpguard serve` when you need them.
- **Limits**: messages larger than `limits.max_message_bytes` (default 32 MiB) are refused, on every transport. Upstream answers that are not `application/json` or `text/event-stream` are refused with a 502, and upstream 4xx/5xx bodies are replaced by MCPGuard's own JSON-RPC error.
- **Health**: `GET /healthz` returns `{"status": "ok"}` without a token, for supervisors and load balancers.
- **Shutdown**: SIGTERM, SIGINT or SIGHUP stop `serve` gracefully. Open streams get 5 seconds, then the state is saved.

What is **not** protected: traffic that does not go through MCPGuard (servers configured directly in the client), the upstream server itself (MCPGuard does not sandbox it), paraphrased exfiltration (see below), and anyone with access to the dashboard token or the state file.

## Limitations

- **The detectors are not robust to an adaptive attacker.** The scanner is regex over normalised text, and the judge is an LLM that can be steered. An evaluation against public benchmarks and adaptive attacks found that the judge carries the protection against poisoned descriptions and that its verdicts can change between runs on the same definition, while the flow control carries the protection against exfiltration and also blocks legitimate tasks that copy private data to another server. Treat MCPGuard as a strong layer, not a guarantee.
- **Enforcement costs latency the first time.** A new definition waits for the judge (seconds; under free-tier rate limits, tens of seconds). Afterwards it is cached.
- **Flow control** detects literal or re-encoded copies of at least 24 characters, not paraphrases or summaries. Labels (`sink`, `source_private`) come from configuration and name globs, and the defaults are heuristics.
- **stdio** runs one MCPGuard process per server. Cross-server flow tracking between them goes through a shared file keyed by the client process, so it only spans servers launched by the same client process.
- **Session-less rate limits.** On Streamable HTTP, `max_calls_per_session` counts per session the upstream issued at `initialize`. Requests with no such session (the stateless 2026-07-28 protocol, or unknown session ids) share one counter per server per hour.
- Single-tenant: one local proxy per user.

## Evaluation

The paper is "What Can an MCP Proxy Enforce? Measuring a Judge-Gated Security Proxy Against Tool Poisoning and Exfiltration" ([doi:10.5281/zenodo.24985330](https://doi.org/10.5281/zenodo.24985330)). Its source, the evaluation harness and the saved results are on the branch [`paper`](../../tree/paper). It was run on the code tagged `v2.0-eval`. This branch holds the released code, which was refactored and hardened after the evaluation; `paper/results/hardening/` on that branch compares the two on the same tools.

## License

MIT
