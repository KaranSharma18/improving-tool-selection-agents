#!/usr/bin/env python3
"""
Paired comparison of two sets of runs on the questions they share.

    python experiments/compare_runs.py \
        --a output/<baseline run 1> output/<baseline run 2> --label-a "Baseline (Flash-Lite)" \
        --b output/<new run 1> output/<new run 2>           --label-b "GPT-5.5" \
        [--out experiments/comparison.md]

Reads each run's results.json (official evaluator), per-domain predictions, failures.json and,
when present, llm_usage.jsonl. Nothing is re-run or re-scored.

Reported: overall scores on the shared questions; paired outcome table (both right / gained /
lost / both wrong) with an exact McNemar test; what happened to each of A's failure causes;
run behaviour (step-cap hits, requests and time per question); per-domain changes.
"""
import argparse
import collections
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baseline_helpers import classify, domain_files  # noqa: E402


def load(p):
    return json.loads(Path(p).read_text())


def collect(run_dirs):
    """uuid -> {score, domain, status, duration, primary (failure cause or None)}; plus request counts."""
    q, requests = {}, 0
    for o in map(Path, run_dirs):
        res = load(o / "results.json")
        fail = {x["uuid"]: x for x in load(o / "failures.json")["failures"]} if (o / "failures.json").exists() else {}
        recs = {r["uuid"]: r for p in domain_files(o) for r in load(p)}
        for d, dv in res["domains"].items():
            for dl in dv["dialogues"]:
                u = dl["uuid"]
                r = recs.get(u, {})
                q[u] = {"score": float(dl["score"]), "domain": d, "status": classify(r) if r else "missing",
                        "duration": r.get("duration_s"), "primary": fail.get(u, {}).get("primary")}
        usage = o / "llm_usage.jsonl"
        if usage.exists():
            requests += sum(1 for _ in usage.open())
        else:
            log = o / "baseline_run.log"
            if log.exists():
                requests += log.read_text(errors="replace").split("\n==> 5/5 Scoring")[0].count("POST https://chat-api.tamu.ai")
    return q, requests


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for b (A right, B wrong) vs c (A wrong, B right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    A, req_a = collect(args.a)
    B, req_b = collect(args.b)
    shared = sorted(set(A) & set(B))
    n = len(shared)
    L = []
    p = L.append
    p(f"# {args.label_b} vs {args.label_a}\n")
    p(f"Shared questions: **{n}** (A has {len(A)}, B has {len(B)}). Runs A: {', '.join(args.a)}. Runs B: {', '.join(args.b)}.\n")
    sa = sum(A[u]["score"] for u in shared)
    sb = sum(B[u]["score"] for u in shared)
    p("| | " + args.label_a + " | " + args.label_b + " | Change |\n|---|---:|---:|---:|")
    p(f"| Correct | {sa:.0f}/{n} ({100 * sa / n:.1f}%) | {sb:.0f}/{n} ({100 * sb / n:.1f}%) | {sb - sa:+.0f} ({100 * (sb - sa) / n:+.1f} pts) |")
    cap_a = sum(A[u]["status"] == "max_steps" for u in shared)
    cap_b = sum(B[u]["status"] == "max_steps" for u in shared)
    p(f"| Stopped by step cap | {cap_a} | {cap_b} | {cap_b - cap_a:+d} |")
    other_a = collections.Counter(A[u]["status"] for u in shared if A[u]["status"] not in ("ok", "max_steps"))
    other_b = collections.Counter(B[u]["status"] for u in shared if B[u]["status"] not in ("ok", "max_steps"))
    p(f"| Other run errors | {sum(other_a.values())} {dict(other_a) or ''} | {sum(other_b.values())} {dict(other_b) or ''} | |")
    if len(A) == n and len(B) == n:
        p(f"| Model requests per question | {req_a / n:.1f} | {req_b / n:.1f} | |")
    da = [A[u]["duration"] for u in shared if A[u]["duration"]]
    db = [B[u]["duration"] for u in shared if B[u]["duration"]]
    if da and db:
        p(f"| Median time per question | {statistics.median(da):.1f} s | {statistics.median(db):.1f} s | |")
    p("")

    both = sum(A[u]["score"] == 1 and B[u]["score"] == 1 for u in shared)
    gained = [u for u in shared if A[u]["score"] < 1 and B[u]["score"] == 1]
    lost = [u for u in shared if A[u]["score"] == 1 and B[u]["score"] < 1]
    neither = n - both - len(gained) - len(lost)
    pv = mcnemar_exact(len(lost), len(gained))
    p("## Paired outcomes\n")
    p("| | Questions |\n|---|---:|")
    p(f"| Correct in both | {both} |\n| **Gained** (wrong in A, correct in B) | **{len(gained)}** |"
      f"\n| **Lost** (correct in A, wrong in B) | **{len(lost)}** |\n| Wrong in both | {neither} |")
    p(f"\nExact McNemar test on gained vs lost: p = {pv:.2g} "
      + ("(difference unlikely to be chance at the 5% level)" if pv < 0.05 else "(not significant at the 5% level)") + "\n")

    p(f"## What happened to {args.label_a}'s failures\n")
    p("| Failure cause in A | Questions | Correct in B |\n|---|---:|---:|")
    by = collections.defaultdict(list)
    for u in shared:
        if A[u]["score"] < 1:
            by[A[u]["primary"] or f"(no analysis; status {A[u]['status']})"].append(u)
    for cause, us in sorted(by.items(), key=lambda kv: -len(kv[1])):
        fixed = sum(B[u]["score"] == 1 for u in us)
        p(f"| {cause} | {len(us)} | {fixed} ({100 * fixed / len(us):.0f}%) |")
    p("")
    p(f"## {args.label_b}'s failures by cause\n")
    p("| Failure cause in B | Questions | …of which correct in A |\n|---|---:|---:|")
    byb = collections.defaultdict(list)
    for u in shared:
        if B[u]["score"] < 1:
            byb[B[u]["primary"] or f"(no analysis; status {B[u]['status']})"].append(u)
    for cause, us in sorted(byb.items(), key=lambda kv: -len(kv[1])):
        p(f"| {cause} | {len(us)} | {sum(A[u]['score'] == 1 for u in us)} |")
    p("")

    p("## Per domain\n")
    p(f"| Domain | Questions | {args.label_a} | {args.label_b} | Change |\n|---|---:|---:|---:|---:|")
    doms = collections.defaultdict(list)
    for u in shared:
        doms[A[u]["domain"]].append(u)
    rows = []
    for d, us in doms.items():
        a = sum(A[u]["score"] for u in us)
        b = sum(B[u]["score"] for u in us)
        rows.append((b - a, d, len(us), a, b))
    for delta, d, k, a, b in sorted(rows, key=lambda r: (-r[0], r[1])):
        p(f"| {d} | {k} | {a:.0f} | {b:.0f} | {delta:+.0f} |")

    text = "\n".join(L)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"written: {args.out}")
    print(text)


if __name__ == "__main__":
    main()
