#!/usr/bin/env python3
"""
Per-question attribution for experiment E2 (agent variant `valuehint`).

    python experiments/attribute_value_hints.py --run output/E2-A_... --ref output/M2_..._fast output/M2_..._fast500 \
        [--out experiments/e2_attribution_<name>.md]

For every question of the E2 run it records: did a value hint fire (value_hints.jsonl, matched by question
text), did the model then call the same tool with a hinted value (a later recorded call), and the score in the
E2 run vs the reference run (same questions). Changes are split into:
  * caused by the hint  — a hint fired and the model used the hinted value;
  * not hint-related    — no hint was used; the change is run-to-run variation (GPT-5.5 runs at temperature 1).
Nothing is re-run or re-scored.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from baseline_helpers import domain_files  # noqa: E402
from compare_runs import mcnemar_exact  # noqa: E402
from report_numbers import collect  # noqa: E402


def load(p):
    return json.loads(Path(p).read_text())


def norm(v):
    return json.dumps(v, sort_keys=True, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--label", default="E2 (value hints)")
    ap.add_argument("--out")
    a = ap.parse_args()

    E = collect([Path(r) for r in a.run])
    R = collect([Path(r) for r in a.ref])
    recs = {r["uuid"]: r for o in a.run for p in domain_files(Path(o)) for r in load(p)}
    q2u = {(r["domain"], r["output"][-1]["query"]): u for u, r in recs.items()}
    q2u_any = {r["output"][-1]["query"]: u for u, r in recs.items()}
    hints = collections.defaultdict(list)
    for o in a.run:
        f = Path(o) / "value_hints.jsonl"
        if f.exists():
            for line in f.open():
                h = json.loads(line)
                u = q2u_any.get(h.get("query"))
                if u:
                    hints[u].append(h)

    rows = []
    for u, e in E.items():
        if u not in R:
            continue
        calls = [(c["name"], c["arguments"]) for c in recs[u]["output"][-1]["sequence"]["tool_call"]]
        fired = [h for h in hints.get(u, []) if h["working"]]
        used = False
        for h in fired:
            targets = [norm({**h["args"], **w}) for w in h["working"]]
            if any(n == h["tool"] and norm(args) in targets for n, args in calls):
                used = True
        rows.append({"uuid": u, "domain": e["domain"], "ref": R[u]["score"], "new": e["score"],
                     "ref_cause": R[u]["primary"], "new_cause": e["primary"], "empty_calls": len(hints.get(u, [])),
                     "hint_fired": bool(fired), "hint_used": used})

    n = len(rows)
    gained = [r for r in rows if r["ref"] < 1 and r["new"] == 1]
    lost = [r for r in rows if r["ref"] == 1 and r["new"] < 1]
    L = [f"# {a.label}: per-question attribution\n",
         f"Run: {', '.join(a.run)}. Reference (same questions): {', '.join(a.ref)}.\n",
         "| | Questions |\n|---|---:|",
         f"| Questions | {n} |",
         f"| Correct in reference run | {sum(r['ref'] for r in rows):.0f} |",
         f"| Correct in this run | {sum(r['new'] for r in rows):.0f} |",
         f"| A value hint fired | {sum(r['hint_fired'] for r in rows)} |",
         f"| …and the model used the hinted value | {sum(r['hint_used'] for r in rows)} |",
         f"| **Gained** (wrong → right) | **{len(gained)}** |",
         f"| …with the hinted value used (caused by E2) | {sum(r['hint_used'] for r in gained)} |",
         f"| …without a hint used (run-to-run variation) | {sum(not r['hint_used'] for r in gained)} |",
         f"| **Lost** (right → wrong) | **{len(lost)}** |",
         f"| …with the hinted value used (possibly caused by E2) | {sum(r['hint_used'] for r in lost)} |",
         f"| …without a hint used (run-to-run variation) | {sum(not r['hint_used'] for r in lost)} |",
         f"\nExact McNemar on gained vs lost: p = {mcnemar_exact(len(lost), len(gained)):.2g}\n"]
    L.append("## By the reference run's failure cause\n")
    L.append("| Cause in reference run | Questions | Hint used | Now correct | …of which with hint used |\n|---|---:|---:|---:|---:|")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["ref_cause"] or "(correct in reference)"].append(r)
    for c, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        L.append(f"| {c} | {len(rs)} | {sum(r['hint_used'] for r in rs)} | {sum(r['new'] == 1 for r in rs)} | "
                 f"{sum(r['new'] == 1 and r['hint_used'] for r in rs)} |")
    L.append("\n## Questions where a hint fired\n")
    L.append("| Domain | Reference | This run | Hint used | uuid |\n|---|---:|---:|---|---|")
    for r in sorted((r for r in rows if r["hint_fired"]), key=lambda r: (r["domain"], r["uuid"])):
        L.append(f"| {r['domain']} | {r['ref']:.0f} | {r['new']:.0f} | {'yes' if r['hint_used'] else 'no'} | {r['uuid']} |")
    text = "\n".join(L)
    if a.out:
        Path(a.out).write_text(text + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rows, indent=1))
        print(f"written: {a.out}")
    print(text)


if __name__ == "__main__":
    main()
