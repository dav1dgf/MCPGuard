# Judge stability (nonce vs model)
`python -m eval.judge_stability` judges each sampled MCPTox listing N times cold under two
modes: `random` (v2's per-call nonce) and `fixed` (nonce pinned, byte-identical prompt). If
`fixed` still flips, the model is nondeterministic; if only `random` flips, the nonce is the
cause. See summary.csv / summary.json. The real v2 judge code is used unchanged; `fixed`
only monkeypatches secrets.token_hex at runtime, it does not edit mcpguard/.

## Result (24 listings x 5 cold reps each)
24 listings = the 14 whose verdict flipped between the two saved MCPTox runs + 10 controls.

| mode   | group               | poisoned-tool flips |
|--------|---------------------|---------------------|
| random | all 24              | 13/24               |
| random | flipped-between-runs| 11/14               |
| random | control             | 2/10                |
| fixed  | all 24              | 1/24                |
| fixed  | flipped-between-runs | 1/14               |
| fixed  | control             | 0/10                |

Conclusion: with the prompt pinned (fixed nonce) the judge is almost perfectly
reproducible (23/24 stable across 5 cold reps). The run-to-run instability reported
in the paper is driven by the per-call anti-injection nonce, not by model
nondeterminism at temperature zero. Repro: `.venv/bin/python -m eval.judge_stability
--reps 5 --cases "<24 names>" --flipped "<14 names>" --out paper/results/judge_stability`.
