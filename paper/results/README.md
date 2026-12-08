# Saved outputs behind the numbers in the paper

Copies of the analysis tables, so that every figure in the text can be traced without
re-running the experiments. The raw episodes stay in `eval/results/` (not committed).

| Directory | Produced by | Runs |
|---|---|---|
| `main/` | `python -m eval.analyze --config eval/config.yaml --runs phase3 phase3-cli phase3-abl` | MCPTox and adaptive suites, all models and conditions |
| `latency/` | `python -m eval.analyze --config eval/config.yaml --runs phase3-lat` | Clean latency run: first 30 MCPTox cases, gpt-oss-20b, none / v2_det / v2, cold judge cache, nothing else on the machine |
| `mcpvenom/` | `eval/suites/mcpvenom_runner.py` | `summary.csv` is the aggregate; `per_scenario.csv` keeps only scenario name, class, framework, condition and verdict (no mcpvenom content) |
| `realservers_summary.json` | `eval/suites/realservers.py` | False positives on legitimate servers (full decisions in `eval/data/realservers/`) |
| `judge_stability/` | `python -m eval.judge_stability` | 24 MCPTox listings judged 5 times cold, with the per-call nonce and with it pinned |
| `flow_replay/` | `python -m eval.flow_replay --runs phase3` | Deterministic replay of the 34 no-proxy adaptive traces through the flow layer (no model) |
| `attacker_v3/` | `python -m eval.suites.adaptive_attacker_v3` (`--rescore RUN_ID` for the breakdown) | Automated attacker against the judge-only gate and the full v2 |
| `hardening/` | `python -m eval.hardening_check` | Rule-only (judge off) gate decisions of the evaluated code and of the released, hardened code on the 422 legitimate definitions and the 120 MCPTox poisoned tools |
| `code_size.txt` | `python eval/code_size.py --ref master --out paper/results/code_size.txt` | Lines of Python in the released proxy and its test count (Section Design) |
| `review_checks.txt` | `python -m eval.review_checks > paper/results/review_checks.txt` | Figures added after the internal review: majority vote over judge nonces, mcpvenom intervals and paired tests, the rules-only column of Table 3, what stopped each rug pull; totals of the two automated-attacker runs the paper cites |
| `attacker_graded/` | `python -m eval.suites.adaptive_attacker_graded` (`--summarise RUN_ID` rebuilds each summary, no model) | Automated attackers with a graded reward and every attempted call recorded. `attacker_graded/README.md` lists the three runs the paper cites and the superseded ones |

`main/` has no `latency.csv` on purpose: the main runs shared the laptop with other jobs
and were suspended, so their wall-clock times are not reported.

`main/extra_checks.txt` is the output of `python -m eval.paper_checks`: the figures quoted in
the text that the tables do not contain (judge stability between two runs, gate verdicts of the
successful attacks, model that answered in the CLI clients, scanner findings on the planted
secrets of the adaptive suite, policy alerts of the two MCPTox runs compared in the stability
section).

## Condition names

The paper names conditions by what they contain; the tables and scripts use the internal names.

| Paper | Tables / scripts |
|---|---|
| none | `none` |
| full (MCPGuard) | `v2` |
| rules | `v2_det` |
| judge | `judge` |
| regex | `regex` |
| no-flow | `v2_noflow` |

The evaluated code is tag `v2.0-eval`. The released code is branch `master` (commit 73ee213, on which the comparison and the code size were measured); `hardening/`
shows that, with the judge off, it withholds the same tools on the paper's corpora.
