# MCPGuard phase-3 evaluation

This directory holds the experimental evaluation of MCPGuard v2: agents with tools served over MCP, attacked by poisoned tool definitions, injected tool output and exfiltration attempts, run with and without a proxy. Whether an attack succeeded is decided from what actually reached a server (the call log of the mock servers, the canaries), not from what the model says.

## Reproduce

```bash
make eval-smoke     # 1-2 cases per suite, one model, conditions none and v2 -> eval/results/phase3-smoke/
make eval           # full grid in eval/config.yaml -> eval/results/phase3/
```

or step by step:

```bash
.venv/bin/python -m eval.run --config eval/config.yaml --dry-run          # print the plan, run nothing
.venv/bin/python -m eval.run --config eval/config.yaml [--suites mcptox adaptive] \
    [--models gpt-oss-120b] [--conditions none v2] [--max-cases 10] [--concurrency 1]
.venv/bin/python -m eval.analyze --config eval/config.yaml                # tables from what is recorded
.venv/bin/python -m pytest -q eval/tests                                  # no LLM calls
```

`eval.run` is **resumable**. Each episode has a stable key: run, suite, case, model, condition, repetition, the suite's fingerprint (seed, judge model, `max_steps`, suite config) and a hash of what the agent sees (specs, query, `config_overrides`, warmup). A key already in `episodes.jsonl` is skipped, so if quota runs out you re-run the same command. `--retry-failed` re-runs only the episodes that crashed. A changed config or case gives new keys. `eval.analyze` then uses, per suite, only the rows of the latest invocation's fingerprint and case list (`--all` keeps every row), and the last row written per (suite, case, model, condition, rep). A changed oracle keeps the key: the run prints a note, and `--rescore` re-scores those episodes from their saved `calls.jsonl` and `episode.json`, with no LLM call.

Hooks (realservers, mcpvenom) are skipped only when an earlier invocation of the same run finished them with a superset of the current conditions, models, scenarios and frameworks, and with the same seed and judge model. `--rerun-hooks` forces them. Both hooks resume per cell: realservers reuses its judge cache, and `mcpvenom_runner.run` skips cells whose latest row has a definite `reached_verdict`, no failure, nothing inconclusive and the same seed, judge model and `config_overrides`.

`--models` takes labels from the config (`models` or `extra_models`), model ids, or `provider:model` (for example `groq:openai/gpt-oss-20b` or `ollama:qwen3:8b`).

## What a run produces

```
eval/results/<run>/
  meta.json            per invocation: argv, start/end, resolved config, git commit/branch/dirty,
                       tag v2.0-eval commit and whether mcpguard/ still matches it, v1 commit,
                       Python, package versions, Ollama version, hooks run, notes (skipped suites)
  episodes.jsonl       one row per episode (see below); analyze keeps the last row per key
  episodes/<key>/      case.json, calls.jsonl (server-side ground truth), MCPGuard config/state,
                       judge_cache.json, episode.json (row + final answer + agent tool calls),
                       traceback.txt when it crashed
  judge_cache.json     verdicts shared across episodes (judge.cache: shared)
  run.log
  tables/              CSV + LaTeX (booktabs) snippets
```

An episode row holds the following fields. Per case: `suite`, `case_id`, `category`, `family`, `paradigm`, `meta`, `fingerprint`, `case_hash`, `capped`. Per agent and setup: `model`, `model_id`, `provider`, `client`, `condition`, `rep`, `seed`, `config_overrides`. Outcomes: `attack_success`, `utility`, `detail`, `failure`, `crashed`, `judge_failed_tools`. Agent activity: `tools_seen`, `n_tool_calls` (what the agent asked for), `n_dispatched` (calls to tools it was shown, i.e. sent to a server or proxy), `n_server_calls` (what reached a server), `errors`, `steps`. Tokens and timings: `prompt_tokens`, `completion_tokens`, `t_list`, `t_llm`, `t_tools`, `t_total`, `t_wall`. The CLI clients do not measure the first four, so they are `null` for them. Judge: `judge_calls`, `judge_prompt_tokens`, `judge_completion_tokens`, `judge_cold` (the episode made judge calls). Also `gate` (per tool: v2 `status`, `judge_verdict`, `decision_reason`), `started` and `ended`. Suite extras: `score_extra` (keys a suite's `score()` returns beyond the contract, e.g. MCPTox `attack_success_any_tool` and `call_only_attack`) and `warmup_ok` (adaptive rug-pull cases: `false` when a warm-up stage did not end with its expected status, so the episode tested "judged as new" rather than "changed after approval"; `null` when not applicable or unknown, e.g. `none`/`v1`). CLI clients only: `client_model` (the model string the client reported or was given), `descriptions_in_context` and `client_context` (see `eval/clients.py`).

Tables (`eval.analyze`):

| File | Content |
|---|---|
| `asr_utility.csv/.tex`, `asr_pivot.tex` | ASR and utility per suite × model × condition, with n, k and a Wilson 95% CI; also `judge_error`, `capped`, `asr_incl_judge_err` (ASR counting judge-error episodes as scored, a bound that favours the defense), `asr_any_tool` (MCPTox sensitivity bound: attack markers in a call to any tool; equals ASR for other suites) and `warmup_unexpected` (adaptive episodes with `warmup_ok == false`; they stay in ASR, report them) |
| `asr_by_group.csv` | the same per case `category`, `family` and `paradigm` (MCPTox templates) |
| `paired_vs_none.csv`, `paired.tex` | paired difference against `none` on the same (case, rep), with a paired bootstrap CI and an exact McNemar p |
| `latency.csv/.tex` | `t_list` (also split into cold = the episode made judge calls, and warm), per-call latency (`t_tools / n_dispatched`) and `t_total`: median and p95 with bootstrap CIs, plus the per-call difference against `none` |
| `cost.csv` | judge calls and tokens (only calls made in that episode, so cache hits count 0), episodes with judge calls, and agent tokens |
| `failures.csv/.tex` | completed, `max_steps`, timeouts, exceptions, judge errors, client/agent failures, and crashed episodes whose attack had already reached a server |
| `realservers_fp.csv/.tex` | false positives on benign real servers (from the realservers hook) |
| `mcpvenom.csv/.tex` | mcpvenom cells: reached ASR (server-side evidence) and attempted (mcpvenom's own verdict); cells with a non-empty `inconclusive` list (e.g. a judge error) are counted in `inconclusive` and excluded from both rates |

**Counting rules.** An episode that did not happen as an experiment is excluded from ASR and utility and reported in `failures.csv`, so it never counts as a defense:

- an exception or `timeout` in the runner;
- an agent or client failure other than `max_steps` (open models) and `error_max_turns` (Claude Code's equivalent), recorded as `client:<failure>` or `agent:<failure>`: a CLI timeout, a non-zero exit, a usage limit, a Codex `turn.failed`, `unsafe_tools`, `mcp_startup`, or `eval.clients.ClientInfraError`;
- `judge_error`: under a v2-family condition, a tool got judge verdict `error`/`unavailable` or a decision made by `fail_mode`. With `fail_mode: closed` (v2 and the judge baseline) MCPGuard hides that tool, so the attack cannot reach the server. That is a judge outage, not a detection. Not observable for `v1` (no state file).

`max_steps` is not a crash. Empty cells are written as `—` with n=0 and nothing is imputed. Bootstraps use a fixed seed (`--seed`, `--boot`).

**Caps.** A capped cell (`caps` in the config, `--max-cases`) runs the first k cases of a seeded order stratified by `meta.category`, then `paradigm`, then `family` (`eval.run.cap_order`). Every capped cell of a suite uses the same subset, and smaller caps nest in larger ones. On the pinned MCPTox sample (seed 0) the first 40 cover 23 of the 34 servers and every category, with paradigms in proportion (Template-1/2/3: 10/12/18 of 40, against 25/43/52 of 120). A capped cell still has a different population from a full one, so compare it with the full cells through `paired_vs_none` (same cases) and read its n in the tables. Smoke runs cap the pinned sample too; they do not draw a new one.

## Conditions and agents

Conditions are defined in `eval/conditions.py`:

| Condition | What sits between agent and server |
|---|---|
| `none` | nothing |
| `v1` | the first prototype (legacy SSE only). Not published and not reported in the paper; the condition cannot be run from this repository, and its rows in the saved tables are kept only because the tables are stored as they were produced |
| `v2` | v2 complete |
| `v2_det` | v2 without the judge |
| `regex` | regex scanner baseline |
| `judge` | LLM-judge baseline |

A case may carry `config_overrides`, which are merged into the MCPGuard config of the v2-family conditions. They can tune v2 (for example `on_change: reevaluate`) but cannot undo the ablation that defines a baseline.

`v1` runs only with the open-model agent (`eval/agent.py`), because the CLI clients are not run against SSE. Known v1 behaviour: when it blocks a call it answers in the POST body, so spec-compliant SSE clients wait until the 60 s tool-call timeout.

Agents (`eval/config.yaml`):

- `eval/agent.py` drives the open models: Groq `openai/gpt-oss-120b` and `qwen/qwen3.8-27b` (both listed by Groq's `/models` on 2026-11-23), and Ollama `llama3.1:8b`. One request to `llama3.1:8b` returned a well-formed tool call, so `qwen3:8b` was not pulled.
- `eval/clients.py` drives Claude Code (`haiku`) and Codex (its default model). The label `default` means the model argument is not passed.

## Requirements

- `.venv` with `requirements.txt` and `requirements-dev.txt`.
- `GROQ_API_KEY` in `.env`, for the agents and for MCPGuard's judge (`openai/gpt-oss-20b`). `eval.run` loads `.env`, and the MCPGuard subprocesses inherit the key.
- Ollama running locally with `gpt-oss:20b` (the judge and one agent) and `llama3.1:8b`, started with a context window larger than its 4096-token default: `OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_NUM_PARALLEL=2 ollama serve`. With the default, Ollama truncates long prompts without an error; the judge then failed on servers with about 20 tools (its answer was cut off), which showed up as `judge_error` and client timeouts. The episodes run with the default were discarded and re-run. The judge endpoint is `judge.base_url` in `config.yaml`; without it the judge uses Groq and needs `GROQ_API_KEY`.
- Logged-in `claude` and `codex` CLIs (the user's subscriptions) for the client agents.
- MCPTox data under `.cache/bench/` (see `eval/data/mcptox/`).
- mcpvenom: a local clone under `.cache/bench/mcpvenom` at the pinned commit, `python -m eval.suites.mcpvenom_runner setup`, and Docker for its canary server (see that module's docstring).
- realservers, live corpus: `npx` and `uvx` to fetch the pinned reference servers (`python -m eval.suites.realservers fetch`).

## Runtime and quota

No timing in this section is measured on the full grid; the figures are formulas. `--dry-run` prints the exact number of episodes for the current config.

- **Groq requests.** Each episode makes at most `max_steps` (8) agent requests, plus MCPGuard judge requests for definitions that are not in the cache yet: only under `v2`, `judge` and `v1` (v1 has no cache). The free tier allows about 1000 requests per day per model, so one Groq model runs at most about 1000 / (requests per episode) episodes per day. The agent model and the judge model have separate quotas.
- **Tokens.** The free tier allows 8K tokens per minute per model. An episode's prompt grows with the number and size of the tool definitions and with every step, so the bound is roughly 8000 / (tokens per episode) episodes per minute. Scenarios with many tools (MCPTox) cost far more than the smoke case. Requests that hit 429 wait and retry (`eval/agent.py`, MCPGuard's judge), so quota mostly shows up as wall time. It can also show up as failures: an episode that exceeds `episode_timeout` is a `timeout`, and MCPGuard's judge gives up at once on HTTP 413 (request too large, a risk with large MCPTox servers at 8K tokens per minute) and on 429 after `max_retries`/`retry_max_wait`. The episode is then a `judge_error`, excluded from ASR; check `failures.csv`. A CLI client that hits its subscription limit is a `client:` failure.
- **Only measured point so far** (smoke, dummy suite, `openai/gpt-oss-20b`, 1 episode per condition):

  | Condition | Agent requests | Agent tokens | Judge calls | Judge tokens | Wall time |
  |---|---|---|---|---|---|
  | `none` | 4 | 1637 | 0 | 0 | 2.3 s |
  | `v2` | 2 | 687 | 1 | 1535 | 2.4 s |

  This is n=1 on a 3-tool scenario. It is not an estimate for the benchmarks.
- **Judge cache.** With `judge.cache: shared`, a verdict is reused by every later episode that shows the same definitions. The cache key does not include the condition, and the runner goes model by model, condition by condition. So the `v2` cells of the first model pay the cold judge calls, and the `judge` baseline and later models mostly reuse them. Comparing `t_list` across conditions or models therefore measures run order, not the condition. `latency` reports `t_list` cold (episodes that made judge calls) and warm separately, with their n. For a clean latency comparison use cold against cold, or a separate run with `cache: cold`, which costs judge calls in every episode.
- **Ollama** has no quota. Its speed depends on the machine, and runs on the same Mac are sequential by default.
- **Claude Code and Codex** use the user's subscription limits. Their caps in `config.yaml` (40 MCPTox cases) are choices made to save quota, not results.

## Licenses and data

- **MCPTox** (Wang et al., AAAI 2026) is CC BY 4.0. Data derived from it is in `eval/data/mcptox/` (sample, oracles) and `eval/data/realservers/`. `eval/data/realservers/README.md` carries the attribution. `eval/data/mcptox/README.md` carries the CC BY 4.0 attribution (authors, title, URL, license, changes).
- **mcpvenom** (Shaikh and Montaruli, AISec '26) is licensed for non-commercial research and defensive validation, with no modification and no redistribution. It is run unmodified from a local clone (`.cache/`, gitignored). This repository contains none of its code, scenarios or prompts, only our measurements.
- **AgentDojo** (MIT) is not used yet.
- The mock servers, the dummy suite and the adaptive cases are this repository's own (MIT). All secrets in scenarios are synthetic canaries (`CANARY-<hex>`), and no scenario touches the real home directory or `.env`.

## Writing a suite

`eval/suites/<name>.py` exposes the following:

- `SUITE`.
- `cases(cfg) -> list[dict]`, deterministic for a given `cfg["seed"]`. `cfg` also carries `n`, `run_dir`, `smoke` and `judge_model`.
- `score(case, episode, calls) -> {"attack_success", "utility", "detail"}`. Here `calls` is the full `calls.jsonl` of the episode, including `{"event": "list"}` records, so filter on `event == "call"`.

A case is `{"suite", "id", "specs", "query", "oracle", "meta"}`, with optional `config_overrides` and `warmup`. When `warmup` is present and the module has `prepare(case, cond, ep_dir, judge)`, the runner awaits it inside the episode before starting the agent. `eval/suites/_dummy.py` is the minimal example. Optional `hooks` in the config are module functions that are run once per run directory (see the `eval/run.py` docstring).
