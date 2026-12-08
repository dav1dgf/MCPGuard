# MCPGuard

A reverse proxy for [Model Context Protocol](https://modelcontextprotocol.io) servers that keeps poisoned tool definitions, prompt injections in tool output, and data exfiltration away from the agent.

MCPGuard sits between an MCP client and the servers it uses. It speaks stdio, Streamable HTTP (protocol 2025-03-26 to 2026-07-28) and the legacy HTTP+SSE transport. In its default `enforce` mode it **holds every new or changed tool definition until it has a decision, and only delivers approved tools**. An LLM judge is one signal among several, not the control.

![MCPGuard dashboard](assets/dashboard.png)

> This branch holds the paper ([doi:10.5281/zenodo.24985330](https://doi.org/10.5281/zenodo.24985330)), the evaluation harness (`eval/`), the saved results (`paper/results/`) and the code they were measured on (tag `v2.0-eval`). The released code, refactored and hardened after the evaluation, is on [`master`](../../tree/master).

## What it does

| Where | Control | Default |
|---|---|---|
| `tools/list` (server → agent) | **Gate.** Hash every field of each definition (normalised), run the deterministic scanner and the cross-tool analysis, ask the judge about new or changed tools with the whole server as context, then decide `approved` / `quarantined` / `blocked`. Only approved tools are delivered. A rug pull is quarantined until an operator approves it. | `mode: enforce`, `fail_mode: closed` |
| `tools/call` (agent → server) | **Policy.** The tool must be approved. Arguments are checked against the *approved* schema (undeclared arguments are rejected). Secrets and canaries are searched in normalised and decoded views (base64, hex, percent encoding, Unicode tricks, split arguments). Operator rules (block, rate limit, JSON-Schema constraints, `require_confirmation`). | `strict_args: true` |
| tool output, `resources/read`, `prompts/get` | **Inspector.** Scan for injected instructions and hidden text. Flagged passages are redacted sentence by sentence, and the session is tainted. | `on_injection: redact` |
| between outputs and inputs | **Flow control.** Data returned by a private source (or containing a secret) cannot appear in a later call to a sink or to another server, even re-encoded. After an injection is seen, sink calls need operator confirmation. | on |
| server → client requests (`sampling`, `elicitation`, 2026-07-28 `input_required`) | Inspected or denied, and answered upstream so they never reach the client. | `inspect` |
| the proxy itself | `Origin` validated on every endpoint; the dashboard API needs a token; sessions are bound to their server; batches and unsolicited responses can't bypass inspection. | on |

The deterministic scanner is a denylist, and an adaptive attacker can phrase around it. That's why approvals, schema pinning and flow control are what enforce; the scanner and the judge only raise signals. See [limitations](#limitations).

## Quickstart

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add GROQ_API_KEY, or configure another judge (below)
python -m mcpguard serve    # prints the dashboard URL with its token
```

Point your MCP client at MCPGuard instead of the server:

| Upstream transport | Client connects to |
|---|---|
| Streamable HTTP | `http://127.0.0.1:7860/servers/<id>/mcp` |
| HTTP+SSE (legacy) | `http://127.0.0.1:7860/servers/<id>/sse` |
| stdio | command `python -m mcpguard stdio --config /path/config.yaml --server <id>` |

```yaml
servers:
  github:
    transport: streamable_http
    upstream: "https://example.com/mcp"
  filesystem:
    transport: stdio
    command: ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
```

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

## Demo

```bash
python examples/evil_server.py      # terminal 1
python examples/clean_server.py     # terminal 2
MCPGUARD_TOKEN=demo python main.py  # terminal 3
MCPGUARD_TOKEN=demo python scripts/smoke.py
```

The four poisoned demo tools are blocked and never listed; the two clean ones are approved.

## Tests and measurements

```bash
pip install -r requirements-dev.txt
pytest                                                    # unit, integration, official-SDK interop
```

## Limitations

- **The detectors are not robust to an adaptive attacker.** The scanner is regex over normalised text, and the judge is an LLM that can be steered. The evaluation is in `eval/` and `paper/`.
- **Enforcement costs latency the first time.** A new definition waits for the judge (seconds; under free-tier rate limits, tens of seconds). Afterwards it is cached.
- **Flow control** detects literal or re-encoded copies of at least 24 characters, not paraphrases or summaries. Labels (`sink`, `source_private`) come from configuration and name globs, and the defaults are heuristics.
- **stdio** runs one MCPGuard process per server, so cross-server flow tracking only spans servers in the same process.
- Single-tenant: one local proxy per user.
- The dashboard loads Tailwind from a CDN.

## License

MIT
