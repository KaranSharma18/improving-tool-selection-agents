#!/usr/bin/env python3
"""
Offline estimate for experiment E2 (agent variant `valuehint`) — no LLM calls; needs the capability-2 container.

    python experiments/simulate_value_hints.py [RUN_DIR ...]      # default: the two GPT-5.5 (M2) run folders

For every question, the agent's recorded tool calls and the reference call are replayed. For each call that
returns an empty result, the same alternative values the variant would probe (agents.agent_variants.value_variants)
are tried. Reported:
  * failing questions: how many would get a hint, and how many would get a hint whose value reproduces the
    reference tool output exactly (an upper bound of what E2 can fix, if the model follows the hint);
  * correct questions: how many would get a hint at all (exposure: the only questions E2 could break).
Writes experiments/value_hint_simulation.json.
"""
import asyncio
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluator"))
sys.path.insert(0, str(ROOT / "experiments"))
from agents.agent_variants import is_empty_result, value_variants  # noqa: E402
from baseline_helpers import domain_files  # noqa: E402
from report_numbers import M2, as_obj, collect  # noqa: E402

CAP = "capability_2_dashboard_apis"


def load(p):
    return json.loads(Path(p).read_text())


def gt_calls():
    out = {}
    for s in ("dev_fast", "fast500", "capped90"):
        for p in (ROOT / "data" / s / CAP / "output").glob("*.json"):
            for r in load(p):
                out[r["uuid"]] = [(c["name"], c["arguments"]) for c in r["output"][-1]["sequence"]["tool_call"]]
    return out


async def run_domain(domain, items):
    """items: list of (uuid, agent_calls, gt_calls). Returns {uuid: info}."""
    from benchmark.mcp_client import create_client_and_connect, load_mcp_config
    from mcp_tools import _coerce_args_to_schema

    cfg = load_mcp_config(str(ROOT / "benchmark" / "mcp_connection_config.yaml"))[2]
    out = {}
    async with create_client_and_connect(cfg, domain) as s:
        schemas = {t.name: t.inputSchema for t in (await s.list_tools()).tools}

        async def call(name, args):
            if name not in schemas:
                return None
            try:
                r = await asyncio.wait_for(s.call_tool(name, _coerce_args_to_schema(args or {}, schemas[name])), 15)
                return "".join(getattr(c, "text", "") for c in r.content)
            except Exception:
                return None

        for uuid, calls, gts in items:
            gt_text = {await call(n, a) for n, a in gts}
            gt_names = {n for n, _ in gts}
            info = {"empty_calls": 0, "hints": [], "fixable": False}
            for name, args in calls:
                res = await call(name, args)
                if res is None or not is_empty_result(res):
                    continue
                info["empty_calls"] += 1
                working = []
                for alt in value_variants(args or {}):
                    r = await call(name, alt)
                    if r is not None and not is_empty_result(r) and not r.startswith(("Input validation error", "Error")):
                        working.append(alt)
                        if name in gt_names and r in gt_text:
                            info["fixable"] = True
                        if len(working) == 3:
                            break
                if working:
                    info["hints"].append({"tool": name, "args": args,
                                          "working": [{k: w[k] for k in w if w[k] != (args or {}).get(k)} for w in working]})
            out[uuid] = info
    return out


async def main(run_dirs):
    q = collect([Path(r) for r in run_dirs])
    gts = gt_calls()
    recs = {r["uuid"]: r for o in run_dirs for p in domain_files(Path(o)) for r in load(p)}
    by_dom = collections.defaultdict(list)
    for u, v in q.items():
        seq = (recs.get(u, {}).get("output") or [{}])[-1].get("sequence", {}).get("tool_call", [])
        calls = [(c["name"], c["arguments"]) for c in seq]
        if not calls and v["fail"]:
            calls = [(c["name"], c["arguments"]) for c in as_obj(v["fail"]["calls"])]
        by_dom[v["domain"]].append((u, calls, gts.get(u, [])))
    res = {}
    for d, items in sorted(by_dom.items()):
        res.update(await run_domain(d, items))
        print(f"  {d}: {len(items)} questions", file=sys.stderr)

    summ = {"failing": collections.Counter(), "correct": collections.Counter(), "by_cause": {}}
    cause = collections.defaultdict(collections.Counter)
    for u, v in q.items():
        i = res[u]
        grp = "correct" if v["score"] == 1 else "failing"
        summ[grp]["questions"] += 1
        summ[grp]["with_empty_call"] += i["empty_calls"] > 0
        summ[grp]["hint_would_fire"] += bool(i["hints"])
        summ[grp]["hint_reproduces_reference_output"] += i["fixable"]
        if grp == "failing":
            c = cause[v["primary"]]
            c["questions"] += 1
            c["hint_would_fire"] += bool(i["hints"])
            c["hint_reproduces_reference_output"] += i["fixable"]
    summ = {"failing": dict(summ["failing"]), "correct": dict(summ["correct"]),
            "failing_by_cause": {k: dict(c) for k, c in cause.items()}}
    out = {"runs": [str(r) for r in run_dirs], "summary": summ,
           "questions": {u: {**res[u], "score": q[u]["score"], "cause": q[u]["primary"], "domain": q[u]["domain"]}
                         for u in q}}
    (ROOT / "experiments" / "value_hint_simulation.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or [str(p) for p in M2]))
