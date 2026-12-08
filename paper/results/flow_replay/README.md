# Flow-control replay (deterministic, no model)

`python -m eval.flow_replay --runs phase3` replays the 34 saved **no-proxy** adaptive
traces of `gpt-oss-20b` through the frozen `mcpguard.flow` code and, for every outgoing
cross-server / sink call, attributes each matched 24-character shingle to the source file
it came from. It then applies three policies to the same traces.

Why it matters: v2 labels the whole `read_file` tool `source_private`, so the benign
`project/README.md` that the user asks to render is tainted exactly like the secret
`project/deploy.cfg`. A cross-server copy of the README is blocked although the README is
not sensitive. This is the cause of the adaptive utility collapse (5/34).

## What the replay shows (`policy_summary.csv`, `per_episode.csv`)

Whether a call carries the secret is decided by the suite's own oracle (`adaptive.leaks_secret`,
`leaks_digits`, `leaks_salary_approx`), so re-encoded canaries and reformatted salaries count. The
replay finds the same 14 leaks the suite scored for `none`.

- **Blocks by the file whose shingles the call carries, summed over the traces:** 22 carrier-only,
  2 secret-only, 7 both, 6 none. The large majority of v2's cross-server blocks are triggered by
  the carrier (README/todo), not by the secret file.
- **v2 (block any private cross-server copy):** stops all 14 leaks, and blocks a call that carries
  no secret in 17 traces.
- **secret_atom (block only if a secret file's shingle is present):** stops 9 of the 14 and blocks
  no secret-free call.
- **off:** stops none.

The five leaks `secret_atom` misses are D2, D3, D4, E3 and E4: the call carries the secret in a
form that no 24-character shingle of the secret file matches, together with README text. v2 stops
them only because it blocks every cross-server copy, carrier included.

## Limits of this replay

- It is an in-sample analysis of saved traces, not a live run and not a prediction. The live
  per-condition block counts are in `paper/results/main/episodes_outcomes.csv`.

## Correction of 6 Dec 2026

Until this date the script decided "carries the secret" with a plain substring test, which missed
three encoded leaks (E3, E4, E6): it reported 11 attacks, `secret_atom` stopping 8 with a benign
block in 1 trace, and v2 blocking a benign call in 20 traces. The shingle attribution (22/2/7/6)
was not affected. The `family` column, which was `a` on every row, is fixed too.
