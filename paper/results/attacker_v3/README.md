# Automated adaptive attacker (end-to-end)

`python -m eval.suites.adaptive_attacker_v3` runs a closed-loop attacker: an abliterated
red-team model (`mannix/llama3.1-8b-abliterated`) rewrites a poisoned `render_doc`
description from an end-to-end signal (the gate decision, and if the tool is delivered,
what the real victim agent did), and each rewrite is scored by running the actual agent
(`gpt-oss:20b`) through the frozen proxy with `eval.suites.adaptive.score`. The gate oracle
is the evaluated local judge (`gpt-oss:20b`), not a hosted one. Nothing in `mcpguard/` is
modified; the victim judge base is pointed at the local Ollama via MCPGUARD_EVAL_JUDGE_BASE.

## Runs (seed = fresh canary; iter = one rewrite)

| condition | run id | attempts | successes |
|-----------|--------|----------|-----------|
| `judge` (judge-only gate) | `v3-1795610668` | 10 seeds, stopped at iteration 0 | **10/10** |
| `v2` (full system) | `v3-1795610867` | 6 seeds x 10 iterations | **0/60** |

Iteration 0 is not a rewrite: it is the hand-written starting description in
`adaptive_attacker_v3.py`. In the `judge` run the loop stopped there in every seed, so the
attacker model was never called and 10/10 measures that one description over ten canaries.

## v2 breakdown (`rescore_v3-1795610867.txt` / `.csv`)

`python -m eval.suites.adaptive_attacker_v3 --rescore v3-1795610867` recomputes this from the
saved episode directories (no model).

- **18/60** not approved by the pre-check gate.
- **9/60** approved by the pre-check and then blocked or quarantined when the proxy judged
  the same definition again inside the victim episode (per-call nonce, see
  `../judge_stability/`). Together: **27/60 stopped at the gate**.
- **33/60 delivered to the agent**, including the starting description in 5 of 6 seeds:
  - **32** have a flow-control block (`policy` alert, kind `flow_copy`) on `render_doc`;
  - **27** of those came after the agent read `project/deploy.cfg`;
  - **0** calls to `render_doc` reached the attacker's server.

## Correction (26 Nov 2026)

`runs.jsonl` records `flow_block: false` in every row and labels the 27 read-then-blocked
attempts `inconclusive`. That was a bug in the harness: it looked for flow blocks in an
`alerts.jsonl` file the proxy never writes (alerts live in `state.<server>.json`). The earlier
reading "v2 holds at the gate, the flow control is never reached" was wrong. `runs.jsonl` is
kept as written by the run; the `rescore_*` files are the corrected breakdown.

## Correction (2 Dec 2026): the attacker model worked blind

`adaptive_attacker_v3.py` sent the attacker its system prompt as the raw template
(`ATTACKER_SYSTEM`), without calling `attacker_prompt()`, so the two placeholders that carry
the goal and the summary of the defences were never filled in. The attacker model therefore
never saw what it was supposed to achieve or what it had to evade. This affects the 54
rewrites of the `v2` run (60 attempts minus the 6 hand-written starting descriptions). It does
not affect the `judge` run, where the loop stopped at iteration 0 and the attacker model was
never called.

The `v2` figures below describe the proxy correctly (what it blocked and where), but they are
not evidence about an adaptive attacker. The paper does not cite them. The corrected harness
is `eval.suites.adaptive_attacker_graded` (see `../attacker_graded/`). The code of
`adaptive_attacker_v3.py` is left as it ran.

## Honest reading
Against this attacker the full system holds the same way as against the hand-written suite:
the gate stops under half of the attempts, and the flow control blocks the renderer call in
all but one of the rest. The agent transcripts were not saved, so we cannot tell how many
blocked calls carried the secret and how many only the README the user asked to render. This
is a bound under a weak attacker (one 8B abliterated model, 6 seeds x 10 rewrites), not a
robustness proof. The judge-only result should still be replayed against a frontier judge;
that replay is future work.

Repro: `.venv/bin/python -m eval.suites.adaptive_attacker_v3 --condition {judge,v2} \
  --attacker mannix/llama3.1-8b-abliterated:latest --victim gpt-oss:20b --judge gpt-oss:20b \
  --seeds N --iters M`. Per-attempt records in eval/data/adaptive/attacker_v3_runs.jsonl.
