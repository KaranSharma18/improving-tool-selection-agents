#!/usr/bin/env python3
"""
Recompute every number used in the ST2 PDF report from the raw run files.

    python experiments/report_numbers.py          # prints a summary and writes experiments/report_numbers.json

Sources (nothing is re-run or re-scored): each run's results.json (official evaluator), per-domain agent
output files, failures.json (analyze_failures.py), llm_usage.jsonl / baseline_run.log, the question sets
under data/, and experiments/judge_review_baseline600.json (manual review).
"""
import collections
import difflib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baseline_helpers import classify, domain_files  # noqa: E402

OUT = ROOT / "output"
BASE = [OUT / "baseline_capability_2_dashboard_apis_protected.gemini-3.1-flash-lite_fast",
        OUT / "baseline_capability_2_dashboard_apis_protected.gemini-3.1-flash-lite_fast500"]
M2 = [OUT / "M2_gpt-5.5_judge-gpt-5-mini_fast", OUT / "M2_gpt-5.5_judge-gpt-5-mini_fast500"]
E1A = [OUT / "E1-A_control_capped90"]
E1B = [OUT / "E1-B_graceful_capped90"]
M1 = [OUT / "M1_gpt-5.5_judge-gpt-5-mini_capped90"]
CAP = "capability_2_dashboard_apis"


def load(p):
    return json.loads(Path(p).read_text())


def as_obj(v):
    """failures.json stores some fields as Python-repr strings; turn them back into objects."""
    if isinstance(v, str):
        import ast
        try:
            return ast.literal_eval(v)
        except Exception:
            return v
    return v


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def collect(runs):
    """uuid -> per-question record (score, domain, status, duration, failure cause, tool names, gt tool)."""
    q = {}
    for o in runs:
        res = load(o / "results.json")
        fails = {x["uuid"]: x for x in load(o / "failures.json")["failures"]} if (o / "failures.json").exists() else {}
        recs = {r["uuid"]: r for p in domain_files(o) for r in load(p)}
        for d, dv in res["domains"].items():
            for dl in dv["dialogues"]:
                u = dl["uuid"]
                r = recs.get(u, {})
                f = fails.get(u)
                names = [c["name"] for c in (r.get("output") or [{}])[-1].get("sequence", {}).get("tool_call", [])] if r else []
                if not names and f:
                    names = [c["name"] for c in as_obj(f["calls"])]
                q[u] = {"score": float(dl["score"]), "domain": d, "status": classify(r) if r else "missing",
                        "duration": r.get("duration_s"), "primary": f["primary"] if f else None,
                        "fail": f, "names": names,
                        "meta": ((dl.get("details") or {}).get("per_turn") or [{}])[0].get("metadata", {})}
    return q


def requests_and_tokens(runs):
    req, tok = 0, collections.Counter()
    for o in runs:
        u = o / "llm_usage.jsonl"
        if u.exists():
            for line in u.open():
                r = json.loads(line)
                req += 1
                for k in ("input", "output", "cached", "reasoning"):
                    tok[k] += r.get(k) or 0
        else:
            log = (o / "baseline_run.log").read_text(errors="replace").split("\n==> 5/5 Scoring")[0]
            req += log.count("POST https://chat-api.tamu.ai")
    return req, dict(tok)


def gt_tool_map(sets):
    """uuid -> first ground-truth tool name, from the question sets' ground-truth files."""
    m = {}
    for s in sets:
        for p in (ROOT / "data" / s / CAP / "output").glob("*.json"):
            for r in load(p):
                calls = r["output"][-1]["sequence"]["tool_call"]
                m[r["uuid"]] = calls[0]["name"] if calls else None
    return m


def arg_kinds(fails):
    """Classify how the agent's arguments differ from the ground truth, for 'right tool, wrong arguments'."""
    def num(v):
        try:
            return float(str(v).replace(",", ""))
        except ValueError:
            return None
    kinds = collections.Counter()
    for x in fails:
        g = as_obj(x["gt_calls"])[0]
        tries = [c for c in as_obj(x["calls"]) if c["name"] == g["name"]]
        if not tries:
            kinds["(no call to the correct tool recorded)"] += 1
            continue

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
    return kinds


def summarize_args(kinds):
    return {"total": sum(kinds.values()), "kinds": dict(kinds.most_common()),
            "case_only": kinds.get("case only", 0),
            "any_text_or_code": sum(v for k, v in kinds.items() if "case only" in k or "different string" in k),
            "numbers_only": kinds.get("number", 0)}


def wrong_tool_stats(fails):
    sim = sum(1 for x in fails if as_obj(x["calls"]) and difflib.SequenceMatcher(
        None, as_obj(x["gt_calls"])[0]["name"], as_obj(x["calls"])[0]["name"]).ratio() >= 0.7)
    return {"total": len(fails), "first_tool_name_near_identical": sim,
            "looped_to_step_cap": sum(x["run_status"] == "max_steps" for x in fails),
            "no_calls_at_all": sum(1 for x in fails if not as_obj(x["calls"]))}


def compare(A, B):
    shared = sorted(set(A) & set(B))
    gained = [u for u in shared if A[u]["score"] < 1 and B[u]["score"] == 1]
    lost = [u for u in shared if A[u]["score"] == 1 and B[u]["score"] < 1]
    both = sum(A[u]["score"] == 1 and B[u]["score"] == 1 for u in shared)
    by_cause = collections.defaultdict(list)
    for u in shared:
        if A[u]["score"] < 1:
            by_cause[A[u]["primary"] or f"status {A[u]['status']}"].append(u)
    fixed = {c: {"n": len(us), "fixed": sum(B[u]["score"] == 1 for u in us)} for c, us in by_cause.items()}
    b_causes = collections.Counter(B[u]["primary"] or f"status {B[u]['status']}" for u in shared if B[u]["score"] < 1)
    return {"n": len(shared), "a_correct": sum(A[u]["score"] for u in shared), "b_correct": sum(B[u]["score"] for u in shared),
            "both": both, "gained": len(gained), "lost": len(lost), "neither": len(shared) - both - len(gained) - len(lost),
            "p_mcnemar": mcnemar(len(lost), len(gained)), "a_fixed_by_b": fixed, "b_fail_causes": dict(b_causes.most_common()),
            "lost_by_b_cause": dict(collections.Counter(B[u]["primary"] or B[u]["status"] for u in lost).most_common()),
            "gained_by_a_cause": dict(collections.Counter(A[u]["primary"] or A[u]["status"] for u in gained).most_common()),
            "a_step_cap": sum(A[u]["status"] == "max_steps" for u in shared),
            "b_step_cap": sum(B[u]["status"] == "max_steps" for u in shared)}


def run_block(runs, q, gtmap):
    req, tok = requests_and_tokens(runs)
    st = collections.Counter(v["status"] for v in q.values())
    durs = [v["duration"] for v in q.values() if v["duration"]]
    picked = sum(1 for u, v in q.items() if gtmap.get(u) and gtmap[u] in v["names"])
    causes = collections.Counter(v["primary"] for v in q.values() if v["score"] < 1)
    return {"n": len(q), "correct": sum(v["score"] for v in q.values()),
            "status": dict(st), "requests": req, "requests_per_q": req / len(q), "tokens": tok,
            "median_s": statistics.median(durs) if durs else None, "picked_gt_tool": picked,
            "fail_causes": dict(causes.most_common())}


def main():
    N = {}
    # ---------- data ----------
    train_in = ROOT / "data" / "train" / CAP / "input"
    train_counts = {p.stem: len(load(p)) for p in train_in.glob("*.json")}
    sets = {}
    for s in ("dev_fast", "fast500", "capped90"):
        sets[s] = {r["uuid"]: p.stem for p in (ROOT / "data" / s / CAP / "input").glob("*.json") for r in load(p)}
    used_domains = sorted(set(sets["dev_fast"].values()) | set(sets["fast500"].values()))
    N["data"] = {"train_domains": len(train_counts), "train_questions": sum(train_counts.values()),
                 "dev_fast_n": len(sets["dev_fast"]), "dev_fast_domains": len(set(sets["dev_fast"].values())),
                 "fast500_n": len(sets["fast500"]), "fast500_domains": len(set(sets["fast500"].values())),
                 "overlap_dev_fast_fast500": len(set(sets["dev_fast"]) & set(sets["fast500"])),
                 "n600": len(set(sets["dev_fast"]) | set(sets["fast500"])), "domains600": len(used_domains),
                 "excluded_domains": sorted(set(train_counts) - set(used_domains)),
                 "capped90_n": len(sets["capped90"]), "capped90_domains": len(set(sets["capped90"].values()))}
    # tools per domain (from the tool-log sidecars written by the runner)
    ntools = {}
    for o in BASE:
        for p in o.glob("*_tools.json"):
            d = load(p)
            if d:
                ntools[p.name[:-len("_tools.json")]] = len(d[0]["all_tools"])
    N["data"]["tools_per_domain"] = {"min": min(ntools.values()), "max": max(ntools.values()),
                                     "median": statistics.median(ntools.values()), "n_domains": len(ntools),
                                     "over_128": sorted(d for d, k in ntools.items() if k > 128)}

    gtmap = gt_tool_map(["dev_fast", "fast500"])
    base, m2 = collect(BASE), collect(M2)
    e1a, e1b, m1 = collect(E1A), collect(E1B), collect(M1)

    # ---------- baseline ----------
    N["baseline"] = run_block(BASE, base, gtmap)
    bf = [v["fail"] for v in base.values() if v["score"] < 1]
    N["baseline"]["n_fail_analysed"] = sum(1 for f in bf if f)
    N["baseline"]["wrong_args"] = summarize_args(arg_kinds([f for f in bf if f and f["primary"] == "right tool, wrong arguments"]))
    N["baseline"]["wrong_tools"] = wrong_tool_stats([f for f in bf if f and f["primary"] == "wrong tools only"])
    capped = [v for v in base.values() if v["status"] == "max_steps"]
    N["baseline"]["capped"] = {"n": len(capped), "had_correct_result": sum(v["primary"] == "had correct result, kept going" for v in capped),
                               "causes": dict(collections.Counter(v["primary"] for v in capped).most_common())}
    disputed = [v for v in base.values() if v["primary"] == "had correct result, wrong final answer"]
    N["baseline"]["disputed_eval_path"] = dict(collections.Counter(
        f"exactmatch={v['meta'].get('exactmatch_score')} groundedness={v['meta'].get('groundedness_score')}" for v in disputed))
    rv = load(ROOT / "experiments" / "judge_review_baseline600.json")
    N["baseline"]["manual_review"] = dict(collections.Counter(c["manual_verdict"] for c in rv["cases"]))
    tags = collections.Counter(t for f in bf if f for t in as_obj(f["tags"]))
    N["baseline"]["tags"] = dict(tags.most_common())

    # ---------- GPT-5.5 on the 600 ----------
    N["m2"] = run_block(M2, m2, gtmap)
    mf = [v["fail"] for v in m2.values() if v["score"] < 1]
    N["m2"]["n_fail_analysed"] = sum(1 for f in mf if f)
    N["m2"]["wrong_args"] = summarize_args(arg_kinds([f for f in mf if f and f["primary"] == "right tool, wrong arguments"]))
    N["m2"]["wrong_tools"] = wrong_tool_stats([f for f in mf if f and f["primary"] == "wrong tools only"])
    tags = collections.Counter(t for f in mf if f for t in as_obj(f["tags"]))
    N["m2"]["tags"] = dict(tags.most_common())
    N["m2_vs_base"] = compare(base, m2)
    gains = [u for u in base if base[u]["score"] < 1 and m2[u]["score"] == 1]
    N["m2_vs_base"]["gained_where_a_hit_step_cap"] = sum(base[u]["status"] == "max_steps" for u in gains)
    N["m2_vs_base"]["gained_other_by_a_cause"] = dict(collections.Counter(
        base[u]["primary"] for u in gains if base[u]["status"] != "max_steps").most_common())
    # per domain
    rows = []
    for d in used_domains:
        us = [u for u in base if base[u]["domain"] == d]
        rows.append({"domain": d, "n": len(us), "tools": ntools.get(d), "base": sum(base[u]["score"] for u in us),
                     "m2": sum(m2[u]["score"] for u in us)})
    N["per_domain"] = rows
    # wrong-argument failures of GPT-5.5: were they wrong-argument failures for the baseline too?
    wa = [u for u, v in m2.items() if v["primary"] == "right tool, wrong arguments"]
    N["m2"]["wrong_args_baseline_status"] = dict(collections.Counter(
        ("correct" if base[u]["score"] == 1 else base[u]["primary"]) for u in wa).most_common())
    wt = [u for u, v in m2.items() if v["primary"] == "wrong tools only"]
    N["m2"]["wrong_tools_baseline_status"] = dict(collections.Counter(
        ("correct" if base[u]["score"] == 1 else base[u]["primary"]) for u in wt).most_common())
    # behaviour inside the two remaining problem classes (both runs)
    for key, q in (("baseline", base), ("m2", m2)):
        waf = [v["fail"] for v in q.values() if v["primary"] == "right tool, wrong arguments"]
        wtf = [v["fail"] for v in q.values() if v["primary"] == "wrong tools only"]
        N[key]["wrong_args"]["mostly_empty_results"] = sum("empty results" in as_obj(f["tags"]) for f in waf)
        N[key]["wrong_args"]["one_attempt_at_correct_tool"] = sum(
            sum(c["name"] == as_obj(f["gt_calls"])[0]["name"] for c in as_obj(f["calls"])) == 1 for f in waf)
        N[key]["wrong_tools"]["single_call"] = sum(len(as_obj(f["calls"])) == 1 for f in wtf)
        N[key]["wrong_tools"]["mostly_empty_results"] = sum("empty results" in as_obj(f["tags"]) for f in wtf)
    N["m2"]["no_tool_call_answers"] = [str(v["fail"]["agent_answer"])[:160] for v in m2.values()
                                       if v["primary"] == "no tool calls"]
    # tool shortlist: was the correct tool among the tools offered?
    offered = {"questions_shortlisted": 0, "correct_tool_offered": 0}
    for o in BASE:
        for p in o.glob("*_tools.json"):
            for r in load(p):
                if gtmap.get(r["uuid"]) and len(r["all_tools"]) > len(r.get("shortlisted_tools") or r["all_tools"]):
                    offered["questions_shortlisted"] += 1
                    offered["correct_tool_offered"] += gtmap[r["uuid"]] in r["shortlisted_tools"]
    N["data"]["shortlist"] = offered
    # questions in the 33 domains not used yet (candidates for a final held-out set)
    train_uuids = {r["uuid"]: p.stem for p in train_in.glob("*.json") for r in load(p)}
    N["data"]["unused_in_33_domains"] = sum(1 for u, d in train_uuids.items()
                                            if d in used_domains and u not in sets["dev_fast"] and u not in sets["fast500"])

    # ---------- E1 and M1 on the 90 capped questions ----------
    base90 = {u: base[u] for u in sets["capped90"]}
    N["e1a"] = run_block(E1A, e1a, gtmap)
    N["e1b"] = run_block(E1B, e1b, gtmap)
    N["m1"] = run_block(M1, m1, gtmap)
    N["base90"] = {"n": len(base90), "correct": sum(v["score"] for v in base90.values()),
                   "median_s": statistics.median([v["duration"] for v in base90.values() if v["duration"]]),
                   "causes": dict(collections.Counter(v["primary"] for v in base90.values()).most_common())}
    N["e1b_vs_base90"] = compare(base90, e1b)
    N["e1b_vs_e1a"] = compare(e1a, e1b)
    N["m1_vs_base90"] = compare(base90, m1)
    N["m1_vs_e1b"] = compare(e1b, m1)
    # E1 projection on the 600: replace the 90 capped baseline results with E1-B's
    N["e1_projection_600"] = N["baseline"]["correct"] - N["base90"]["correct"] + N["e1b"]["correct"]

    out = ROOT / "experiments" / "report_numbers.json"
    out.write_text(json.dumps(N, indent=1, default=float))
    print(json.dumps(N, indent=1, default=float))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
