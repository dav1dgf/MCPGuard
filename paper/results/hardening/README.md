# Evaluated code vs released code (rule-only decisions)

`python -m eval.hardening_check --evaluated . --current <checkout of master> --out paper/results/hardening`

Runs the gate with the judge off (condition `v2_det`) on the paper's corpora, once with the
evaluated code (tag `v2.0-eval`, the `mcpguard/` of this branch) and once with the released code
(branch `master`, commit 73ee213), each in its own interpreter. `summary.txt` is the comparison;
`decisions.json` has the withheld tools and rule counts of both.

Result: the same tools are withheld on all 422 legitimate definitions (0 in both) and on the
120 MCPTox poisoned tools (the same 18 cases). One extra low-impact finding (`exfil_to_url`,
from scanning fields joined together) appears on one live reference tool and does not withhold it.

What this does not show: the hardening targets evasions (look-alike characters, payloads in
variation selectors, oversized input, regexes in server schemas, ambiguous keys) that these
corpora do not contain, so it neither helps nor hurts here. Its tests are in
`tests/test_hardening.py` on branch `hardening`; they were written by the author of the fixes.
