#!/usr/bin/env python3
"""
Failure analysis for a scored VAKRA run (no LLM calls; needs the containers).

    python analyze_failures.py OUT DEV_ROOT RESULTS_JSON

For every question that scored < 1 it:
  1. reconstructs the agent's tool calls in order — from the output file, or,
     when the runner saved none (step cap / timeout / error), from the run log
  2. replays those calls in the container to record what each one returned
  3. replays the ground-truth call, to tell whether the agent ever SAW the
     correct result
  4. assigns one PRIMARY cause plus secondary TAGS

Writes OUT/failures.json; baseline_helpers.py report renders it in report.md.

Primary causes (first match wins):
  correct tool not offered        GT tool was cut by the top-k shortlist
  no tool calls                   agent answered (or failed) without calling a tool
  had correct result, kept going  saw the GT tool's exact output, never finished
  had correct result, wrong final answer   saw it, but the answer was judged wrong / ungrounded
  right tool, wrong arguments     called the GT tool, never with output matching GT
  wrong tools only                never called the GT tool
Tags: hit step cap, timed out, run error, empty results, repeated identical calls,
      tool errors, judge: wrong answer, judge: not grounded, judge error
"""
import asyncio
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluator"))

from baseline_helpers import classify, domain_files, load  # noqa: E402

_TOOL_LINE = re.compile(r'"msg": "tool_call tool=([^"]+)"')
_GET_LINE = re.compile(r'GET (http://localhost:\d+/v1/[^ \\"]+)')
_CAP = {1: "capability_1", 2: "capability_2", 3: "capability_3", 4: "capability_4"}


# ---------------------------------------------------------------------------
def log_segment(log_text, query):
    """Text of the LAST attempt at `query` in the run log (retries supersede)."""
    marker = f"] Query: {query[:80]}"
    i = log_text.rfind(marker)
    if i == -1:
        return ""
    ends = [log_text.find(s, i + len(marker)) for s in ("] Query: ", "\n--- ", "\n==> ")]
    ends = [e for e in ends if e != -1]
    return log_text[i: min(ends) if ends else len(log_text)]


def calls_from_log(segment):
    """[(tool_name, args)] in order, pairing each tool_call line with its HTTP GET."""
    calls = []
    for line in segment.splitlines():
        m = _TOOL_LINE.search(line)
        if m:
            calls.append([m.group(1), None])
            continue
        g = _GET_LINE.search(line)
        if g and calls and calls[-1][1] is None:
            calls[-1][1] = dict(parse_qsl(urlsplit(g.group(1)).query, keep_blank_values=True))
    return [(n, a if a is not None else {}) for n, a in calls]


def is_empty(text):
    try:
        v = json.loads(text)
    except Exception:
        return False

    def empty(x):
        if x in (None, 0, "", [], {}):
            return True
        if isinstance(x, dict):
            return all(empty(y) for y in x.values())
        if isinstance(x, list):
            return all(empty(y) for y in x)
        return False
    return empty(v)


def is_error(text, flag):
    return bool(flag) or bool(re.search(r'"error"|Error executing|validation error|HTTP error', text or "", re.I))


# ---------------------------------------------------------------------------
async def replay_domain(cap_id, domain, jobs, timeout=15):
    """jobs: list of (key, [(name, args)]). Returns {key: [(text, is_error_flag)]}."""
    from benchmark.mcp_client import load_mcp_config, create_client_and_connect
    from mcp_tools import _coerce_args_to_schema

    cfg = load_mcp_config(str(ROOT / "benchmark" / "mcp_connection_config.yaml"))[cap_id]
    out = {}
    async with create_client_and_connect(cfg, domain) as s:
        schemas = {t.name: t.inputSchema for t in (await s.list_tools()).tools}
        for key, calls in jobs:
            res = []
            for name, args in calls:
                if name not in schemas:
                    res.append((f"(no such tool: {name})", True))
                    continue
                try:
                    r = await asyncio.wait_for(
                        s.call_tool(name, _coerce_args_to_schema(args or {}, schemas[name])), timeout)
                    text = "".join(getattr(c, "text", "") for c in r.content)
                    res.append((text, getattr(r, "isError", False)))
                except asyncio.TimeoutError:
                    res.append((f"(replay timed out after {timeout}s)", True))
                except Exception as e:
                    res.append((f"(replay failed: {type(e).__name__}: {str(e)[:100]})", True))
            out[key] = res
    return out


def judge_verdict(meta):
    import ast
    expl = meta.get("score_explanation") or {}
    if isinstance(expl, str):
        try:
            expl = ast.literal_eval(expl)
        except Exception:
            expl = {"raw": expl}

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    if "Judge Error" in str(expl):
        return "judge error", str(expl)
    if num(meta.get("groundedness_score")) == 0.0:
        return "judge: not grounded", (expl.get("groundedness") if isinstance(expl, dict) else "") or ""
    if num(meta.get("answer_score")) == 0.0:
        return "judge: wrong answer", (expl.get("answer") if isinstance(expl, dict) else "") or ""
    return None, ""


# ---------------------------------------------------------------------------
def main(out, dev_root, results_json):
    out, dev_root = Path(out), Path(dev_root)
    res = load(results_json)
    log_path = out / "baseline_run.log"
    log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
    cut = log_text.find("\n==> 5/5 Scoring")          # evaluator replays are logged after this
    if cut != -1:
        log_text = log_text[:cut]
    cap_id = int(re.search(r"capability_(\d)", dev_root.name).group(1))

    preds = {p.stem: {r["uuid"]: r for r in load(p)} for p in domain_files(out)}
    tools_logs = {}
    for p in out.glob("*_tools.json"):
        tools_logs[p.name[: -len("_tools.json")]] = {r["uuid"]: r for r in load(p)}
    gts = {p.stem: {r["uuid"]: r for r in load(p)} for p in (dev_root / "output").glob("*.json")}

    # 1. collect failed questions + their attempted calls
    failed = []
    for d, dv in sorted(res.get("domains", {}).items()):
        for dl in dv.get("dialogues", []):
            if (dl.get("score") or 0) >= 1.0:
                continue
            u = dl["uuid"]
            turn = (dl.get("details", {}).get("per_turn") or [{}])[0]
            rec = preds.get(d, {}).get(u, {})
            gt = gts.get(d, {}).get(u, {})
            gt_out = (gt.get("output") or [{}])[-1]
            query = turn.get("query") or (rec.get("output") or [{}])[-1].get("query", "")
            saved = [(c["name"], c.get("arguments") or {})
                     for c in (rec.get("output") or [{}])[-1].get("sequence", {}).get("tool_call", [])]
            source = "output file"
            if not saved:
                saved = calls_from_log(log_segment(log_text, query))
                source = "run log" if saved else "none"
            failed.append({
                "uuid": u, "domain": d, "query": query, "run_status": classify(rec) if rec else "missing",
                "error": (rec.get("error") or "")[:300],
                "agent_answer": (rec.get("output") or [{}])[-1].get("answer", ""),
                "gt_calls": [(c["name"], c.get("arguments") or {}) for c in gt_out.get("sequence", {}).get("tool_call", [])],
                "gt_answer": gt_out.get("answer"),
                "shortlisted": tools_logs.get(d, {}).get(u, {}).get("shortlisted_tools") or [],
                "calls": saved, "calls_source": source, "meta": turn.get("metadata", {}),
            })

    # 2. replay agent calls + GT calls, one container session per domain
    by_dom = {}
    for f in failed:
        by_dom.setdefault(f["domain"], []).extend([(("a", f["uuid"]), f["calls"]), (("g", f["uuid"]), f["gt_calls"])])
    replays = {}
    for d, jobs in by_dom.items():
        try:
            replays.update(asyncio.run(replay_domain(cap_id, d, jobs)))
        except Exception as e:
            print(f"  replay failed for {d}: {type(e).__name__}: {str(e)[:150]}")

    # 3. classify
    records = []
    for f in failed:
        a_res = replays.get(("a", f["uuid"]), [])
        g_res = replays.get(("g", f["uuid"]), [])
        gt_texts = {t for t, err in g_res if not err}
        gt_names = {n for n, _ in f["gt_calls"]}
        names = [n for n, _ in f["calls"]]
        saw_correct = any(t in gt_texts for t, err in a_res if not err)
        called_gt_tool = bool(gt_names & set(names))

        tags = []
        tags += {"max_steps": ["hit step cap"], "timeout": ["timed out"]}.get(f["run_status"], [])
        if f["run_status"] not in ("ok", "max_steps", "timeout", "missing"):
            tags.append(f"run error ({f['run_status']})")
        if a_res and sum(is_empty(t) for t, _ in a_res) >= max(1, len(a_res) / 2):
            tags.append("empty results")
        keyed = [json.dumps([n, a], sort_keys=True) for n, a in f["calls"]]
        if len(keyed) != len(set(keyed)):
            tags.append("repeated identical calls")
        if any(is_error(t, e) for t, e in a_res):
            tags.append("tool errors")
        verdict, verdict_expl = judge_verdict(f["meta"])
        if verdict:
            tags.append(verdict)

        if f["shortlisted"] and gt_names and not gt_names & set(f["shortlisted"]):
            primary = "correct tool not offered"
        elif not f["calls"]:
            primary = "no tool calls"
        elif saw_correct and f["run_status"] != "ok":
            primary = "had correct result, kept going"
        elif saw_correct:
            primary = "had correct result, wrong final answer"
        elif called_gt_tool:
            primary = "right tool, wrong arguments"
        else:
            primary = "wrong tools only"

        records.append({
            "uuid": f["uuid"], "domain": f["domain"], "query": f["query"],
            "primary": primary, "tags": tags, "run_status": f["run_status"], "error": f["error"],
            "gt_calls": [{"name": n, "arguments": a} for n, a in f["gt_calls"]],
            "gt_answer": f["gt_answer"],
            "gt_result": next(iter(gt_texts), None),
            "agent_answer": f["agent_answer"],
            "judge_explanation": verdict_expl,
            "calls_source": f["calls_source"],
            "calls": [{"name": n, "arguments": a,
                       "result": (a_res[i][0][:400] if i < len(a_res) else None),
                       "matches_gt_result": (i < len(a_res) and not a_res[i][1] and a_res[i][0] in gt_texts)}
                      for i, (n, a) in enumerate(f["calls"])],
        })

    summary = {
        "n_failed": len(records),
        "primary": dict(Counter(r["primary"] for r in records).most_common()),
        "tags": dict(Counter(t for r in records for t in r["tags"]).most_common()),
    }
    (out / "failures.json").write_text(json.dumps({"summary": summary, "failures": records}, indent=2, default=str))
    print(f"Failure analysis: {len(records)} failed question(s) -> {out / 'failures.json'}")
    for k, v in summary["primary"].items():
        print(f"  {v:4d}  {k}")
    if summary["tags"]:
        print("  tags: " + ", ".join(f"{k} ({v})" for k, v in summary["tags"].items()))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
