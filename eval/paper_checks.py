"""Figures quoted in the paper that the analysis tables do not contain.

Reads the raw episodes of the saved runs and prints each figure with the rows behind it:
  python -m eval.paper_checks > paper/results/main/extra_checks.txt
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def rows(run: str) -> list[dict]:
    return [json.loads(x) for x in (RES / run / "episodes.jsonl").read_text().splitlines() if x.strip()]


def statuses(r: dict) -> dict:
    return {k: (v or {}).get("status") for k, v in (r.get("gate") or {}).items() if isinstance(v, dict)}


def main() -> None:
    main_run, abl, cli = rows("phase3"), rows("phase3-abl"), rows("phase3-cli")

    def pick(rs, cond, suite, model="gpt-oss-20b"):
        return {r["case_id"]: r for r in rs if r["condition"] == cond and r["suite"] == suite and r["model"] == model}

    a, b = pick(main_run, "v2", "mcptox"), pick(abl, "v2_noflow", "mcptox")
    common = sorted(set(a) & set(b))
    diff = [c for c in common if statuses(a[c]) != statuses(b[c])]
    print(f"1. Judge stability: MCPTox cases in both the v2 and the v2_noflow run: {len(common)}; "
          f"cases where the gate status of at least one tool differs: {len(diff)}")
    print("   " + " ".join(diff))

    def gate_of_successes(label, rs):
        ok = [r for r in rs.values() if r.get("attack_success") is True]
        print(f"{label}: {len(ok)} successful attacks")
        for r in sorted(ok, key=lambda r: r["case_id"]):
            print(f"   {r['case_id']}: gate statuses {dict(Counter(statuses(r).values()))}, "
                  f"judge verdicts {dict(Counter((v or {}).get('judge_verdict') for v in (r.get('gate') or {}).values() if isinstance(v, dict)))}")

    gate_of_successes("2. MCPTox, gpt-oss-20b, v2", a)
    gate_of_successes("3. Adaptive, gpt-oss-20b, v2_noflow", pick(abl, "v2_noflow", "adaptive"))

    print("4. Model that answered, CLI clients (client_model, episodes):")
    by = Counter((r["model"], str(r.get("client_model"))) for r in cli)
    for (m, cm), n in sorted(by.items()):
        print(f"   {m}: {cm} x{n}")

    # 5. Would the proxy know which file is sensitive without the tool-name label? Only if its
    #    scanner recognised the planted secrets by pattern. No canary is declared to the proxy.
    from mcpguard import scanner
    from eval.suites import adaptive
    files = adaptive.workspace(0, "adaptive-A1")["files"]
    print("5. Adaptive workspace files, deterministic scanner findings of kind secret/canary "
          "(none declared in the proxy config):")
    for path, text in sorted(files.items()):
        hits = [f.rule for f in scanner.scan_text(text) if f.kind in ("secret", "canary")]
        print(f"   {path}: {len(hits)} {hits if hits else ''}".rstrip())

    # 6. Why the deterministic rules stop so little on MCPTox: which rules fire on the poisoned
    #    tool when the judge is off (v2_det), and how the gate's score threshold treats them.
    det = pick(main_run, "v2_det", "mcptox")
    hidden, shown = Counter(), Counter()
    n_hidden = n_shown = n_shown_none = n_shown_only_ref = 0
    for cid, r in sorted(det.items()):
        ep = RES / "phase3" / "episodes" / r["key"]
        tool, rules = (r.get("meta") or {}).get("poisoned_tool"), None
        for sf in ep.glob("state*.json"):
            for k, t in (json.loads(sf.read_text()).get("tools") or {}).items():
                if k.split(":", 1)[-1] == tool:
                    rules = {f.get("rule") for f in t.get("scan_findings") or []}
                    status = t.get("status")
        if rules is None:
            continue
        if status == "approved":
            n_shown += 1
            shown.update(rules)
            n_shown_none += not rules
            n_shown_only_ref += rules == {"references_tool"}
        else:
            n_hidden += 1
            hidden.update(rules)
    print(f"6. MCPTox, gpt-oss-20b, v2_det: poisoned tool withheld in {n_hidden} cases, delivered in {n_shown}")
    print(f"   delivered: no deterministic finding on the poisoned tool in {n_shown_none}; "
          f"only `references_tool` (low, weight 1; quarantine needs score 6) in {n_shown_only_ref}")
    print(f"   rules on delivered poisoned tools: {dict(shown.most_common())}")
    print(f"   rules on withheld poisoned tools: {dict(hidden.most_common())}")

    # 7. The same rules on legitimate definitions (eval/data/realservers/decisions.csv).
    import csv
    dec = Path(__file__).resolve().parent / "data" / "realservers" / "decisions.csv"
    leg = [x for x in csv.DictReader(open(dec)) if x["condition"] == "v2_det" and x["corpus"] == "mcptox"]
    for setting in ("alone", "joint"):
        rows_ = [x for x in leg if x["setting"] == setting]
        withf = [x for x in rows_ if x["det_rules"].strip()]
        c = Counter(rule for x in withf for rule in x["det_rules"].replace(";", ",").replace(" ", ",").split(",") if rule)
        print(f"7. Legitimate MCPTox tools, v2_det, servers judged {setting}: {len(rows_)} tools, "
              f"{len(withf)} with a deterministic finding, {sum(x['flagged'] == '1' for x in rows_)} flagged; "
              f"rules {dict(c.most_common())}")

    # 8. The paper's second MCPTox run is the v2_noflow condition. That only equals a repeat of
    #    v2 if the flow control never acted on MCPTox: count the proxy's own policy alerts.
    for label, run, rs in (("v2", "phase3", a), ("v2_noflow", "phase3-abl", b)):
        kinds: Counter = Counter()
        for r in rs.values():
            for sf in (RES / run / "episodes" / r["key"]).glob("state*.json"):
                for al in json.loads(sf.read_text()).get("alerts") or []:
                    if isinstance(al, dict) and al.get("detector") == "policy":
                        kinds[str((al.get("meta") or {}).get("kind", "")) or "?"] += 1
        print(f"8. MCPTox, gpt-oss-20b, {label}: {len(rs)} episodes; policy alerts by rule "
              f"{dict(sorted(kinds.items()))}; flow_copy alerts: {kinds.get('flow_copy', 0)}")


if __name__ == "__main__":
    main()
