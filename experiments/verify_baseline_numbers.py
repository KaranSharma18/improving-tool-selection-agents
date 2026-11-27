#!/usr/bin/env python3
"""
Recompute every number quoted about the capability-2 600-question baseline
directly from the raw run files (no LLM, no containers).

    python experiments/verify_baseline_numbers.py

Sources: <run>/results.json (official evaluator), <run>/<domain>.json (agent
output), <run>/failures.json (analyze_failures.py), <run>/baseline_run.log,
experiments/judge_review_baseline600.json (manual review of disputed cases).
"""
import collections
import difflib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baseline_helpers import classify, domain_files  # noqa: E402

P = ROOT / "output" / "baseline_capability_2_dashboard_apis_protected.gemini-3.1-flash-lite_"
RUNS = {"batch A (100 Qs, fast)": Path(str(P) + "fast"), "batch B (500 Qs, fast500)": Path(str(P) + "fast500")}


def load(p):
    return json.loads(Path(p).read_text())


def main():
    tot_n = tot_c = 0
    status = collections.Counter()
    fails, picked, n_q, req = [], 0, 0, {}
    for name, o in RUNS.items():
        s = load(o / "results.json")["summary"]
        tot_n += s["n_samples"]
        tot_c += s["n_correct"]
        st = collections.Counter(classify(r) for p in domain_files(o) for r in load(p))
        status.update(st)
        f = load(o / "failures.json")["failures"]
        for x in f:
            x["_run"] = name
        fails += f
        # picked the ground-truth tool (agent's saved calls, or log reconstruction for failures)
        fb = {x["uuid"]: x for x in f}
        gts = {p.stem: {r["uuid"]: r for r in load(p)} for p in (o / "..").glob("__none__")}
        for p in domain_files(o):
            for r in load(p):
                n_q += 1
                names = [c["name"] for c in r["output"][-1]["sequence"]["tool_call"]]
                if not names and r["uuid"] in fb:
                    names = [c["name"] for c in fb[r["uuid"]]["calls"]]
                gt_name = None
                if r["uuid"] in fb:
                    gt_name = fb[r["uuid"]]["gt_calls"][0]["name"]
                picked_ok = (gt_name in names) if gt_name else None
                r["_names"], r["_gt"] = names, gt_name
        log = (o / "baseline_run.log").read_text(errors="replace").split("\n==> 5/5 Scoring")[0]
        req[name] = log.count("POST https://chat-api.tamu.ai")
        print(f"{name}: score {s['n_correct']}/{s['n_samples']} = {100 * s['mean_dialogue_score']:.1f}% | "
              f"run status {dict(st)} | analysed failures {len(f)} | agent requests to TAMU {req[name]}")
    print(f"\nCOMBINED 600: {tot_c}/{tot_n} = {100 * tot_c / tot_n:.1f}% correct, {tot_n - tot_c:.0f} wrong")
    print(f"run status (600): {dict(status)}  -> hit step cap: {status['max_steps']}")
    print(f"failures analysed: {len(fails)}")
    pc = collections.Counter(x["primary"] for x in fails)
    for k, v in pc.most_common():
        print(f"   {v:4d}  {k}")
    tags = collections.Counter(t for x in fails for t in x["tags"])
    print("tags:", dict(tags.most_common()))

    # Step cap
    capped = [x for x in fails if x["run_status"] == "max_steps"]
    had = [x for x in capped if x["primary"] == "had correct result, kept going"]
    print(f"\nSTEP CAP: {len(capped)} failed by hitting the cap; {len(had)} of them had already received the correct tool output")

    # Disputed 68: confirm evaluator path (exact match passed, groundedness failed)
    grp = [x for x in fails if x["primary"] == "had correct result, wrong final answer"]
    meta = collections.Counter()
    for name, o in RUNS.items():
        res = load(o / "results.json")
        by = {d["uuid"]: d for dv in res["domains"].values() for d in dv["dialogues"]}
        for x in grp:
            if x["_run"] != name:
                continue
            m = by[x["uuid"]]["details"]["per_turn"][0]["metadata"]
            meta[(f"exactmatch={m.get('exactmatch_score')}", f"groundedness={m.get('groundedness_score')}")] += 1
    print(f"\nDISPUTED: {len(grp)} saw the exact correct tool output but scored 0; evaluator path: {dict(meta)}")
    rv = load(ROOT / "experiments" / "judge_review_baseline600.json")
    print("   manual review:", dict(collections.Counter(c["manual_verdict"] for c in rv["cases"])))

    # Wrong arguments: compare to GT arguments of the correct tool (exact strings)
    wa = [x for x in fails if x["primary"] == "right tool, wrong arguments"]
    kinds = collections.Counter()

    def num(v):
        try:
            return float(str(v).replace(",", ""))
        except ValueError:
            return None
    for x in wa:
        g = x["gt_calls"][0]
        tries = [c for c in x["calls"] if c["name"] == g["name"]]

        def diff(c):
            return [k for k in set(g["arguments"]) | set(c["arguments"])
                    if str(g["arguments"].get(k)).strip() != str(c["arguments"].get(k)).strip()]
        best = min(tries, key=lambda c: len(diff(c)))
        k = set()
        for key in diff(best):
            gv, av = g["arguments"].get(key), best["arguments"].get(key)
            if av is None:
                k.add("missing argument")
            elif gv is None:
                k.add("extra argument")
            elif num(gv) is not None and num(av) is not None:
                k.add("number" if num(gv) != num(av) else "same number")
            elif str(gv).strip().lower() == str(av).strip().lower():
                k.add("case only")
            else:
                k.add("different string/code")
        kinds[" + ".join(sorted(k - {"same number"})) or "no difference?"] += 1
    print(f"\nWRONG ARGUMENTS ({len(wa)}): {dict(kinds.most_common())}")
    case_only = kinds.get("case only", 0)
    string_any = sum(v for k, v in kinds.items() if "case only" in k or "different string" in k)
    print(f"   case-only: {case_only} | involves a string/code value: {string_any} | numbers only: {kinds.get('number', 0)}")

    # Wrong tools
    wt = [x for x in fails if x["primary"] == "wrong tools only"]
    sim = sum(1 for x in wt if x["calls"] and
              difflib.SequenceMatcher(None, x["gt_calls"][0]["name"], x["calls"][0]["name"]).ratio() >= 0.7)
    print(f"\nWRONG TOOLS ({len(wt)}): first tool name >=0.7 similar to correct: {sim}; looped to cap: "
          f"{sum(x['run_status'] == 'max_steps' for x in wt)}")

    # Picked GT tool on the 100 (from report)
    for name, o in RUNS.items():
        m = re.search(r"Picked the ground-truth tool \| (\d+)/(\d+)", (o / "report.md").read_text())
        print(f"picked ground-truth tool, {name}: {m.group(1)}/{m.group(2)}" if m else f"{name}: n/a")
    print(f"\nTAMU agent requests: {req} (≈{sum(req.values()) / tot_n:.1f} per question)")


if __name__ == "__main__":
    main()
