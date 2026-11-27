#!/usr/bin/env python3
"""
For GPT-5.5's "right tool, wrong arguments" failures: does the tool's own description tell the agent
how the data writes the value it got wrong?  (Needs the capability-2 container; no LLM calls.)

    python experiments/param_hint_check.py      # writes experiments/param_hints.json

For every failure whose differing argument is a text value (not a plain number), the correct value is
searched (case-insensitive, whole word) in the tool description and the argument's schema, and the
schema is checked for an enum or example/format wording. A case counts as "possible hint" if any
check fires; those are listed so they can be read by hand (keyword matches can be false positives).
"""
import asyncio
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from benchmark.mcp_client import create_client_and_connect, load_mcp_config  # noqa: E402
from report_numbers import M2, as_obj, collect  # noqa: E402

HINT_WORDS = r"e\.g\.|for example|such as|format|lower ?case|upper ?case|one of|code"


def num(v):
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


async def main():
    m2 = collect(M2)
    cases = [v["fail"] for v in m2.values() if v["primary"] == "right tool, wrong arguments"]
    cfg = load_mcp_config(str(ROOT / "benchmark" / "mcp_connection_config.yaml"))[2]
    schemas = {}
    for d in sorted({c["domain"] for c in cases}):
        async with create_client_and_connect(cfg, d) as s:
            schemas[d] = {t.name: (t.description or "", t.inputSchema or {}) for t in (await s.list_tools()).tools}
    counts, rows = collections.Counter(), []
    for c in cases:
        g = as_obj(c["gt_calls"])[0]
        tries = [x for x in as_obj(c["calls"]) if x["name"] == g["name"]]
        if not tries:
            counts["no call to the correct tool"] += 1
            continue
        best = min(tries, key=lambda x: sum(str(g["arguments"].get(k)).strip() != str(x["arguments"].get(k)).strip()
                                            for k in set(g["arguments"]) | set(x["arguments"])))
        diff = [k for k in g["arguments"] if str(g["arguments"].get(k)).strip() != str(best["arguments"].get(k)).strip()]
        tdesc, schema = schemas[c["domain"]].get(g["name"], ("", {}))
        props = schema.get("properties", {})
        text_diffs = [k for k in diff if not (num(g["arguments"][k]) is not None and best["arguments"].get(k) is not None
                                              and num(best["arguments"].get(k)) is not None)]
        if not text_diffs:
            counts["numbers only (not checked)"] += 1
            continue
        flags = []
        for k in text_diffs:
            pjson = json.dumps(props.get(k, {})).lower()
            gv = str(g["arguments"][k]).lower()
            f = {"enum": "enum" in props.get(k, {}),
                 "value_in_text": bool(re.search(r"(?<![a-z0-9])" + re.escape(gv) + r"(?![a-z0-9])", pjson + " " + tdesc.lower())),
                 "example_words": bool(re.search(HINT_WORDS, pjson))}
            flags.append(any(f.values()))
            rows.append({"domain": c["domain"], "tool": g["name"], "argument": k, "correct": g["arguments"][k],
                         "agent": best["arguments"].get(k), "argument_description": props.get(k, {}).get("description", ""),
                         **f})
        counts["possible hint (read by hand)" if any(flags) else "no hint"] += 1
    out = {"counts": dict(counts), "rows": rows}
    (ROOT / "experiments" / "param_hints.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["counts"]))
    for r in rows:
        if r["enum"] or r["value_in_text"] or r["example_words"]:
            print("possible hint:", r)


if __name__ == "__main__":
    asyncio.run(main())
