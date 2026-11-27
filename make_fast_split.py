#!/usr/bin/env python3
"""
Build a FAST dev split (and a tiny QUICK smoke-test split) from the train split.

Same idea as make_dev_split.py (fixed seed, spread evenly over domains), but a
question is only accepted if it is cheap to run and to score:

  * its domain database is under --max-db-mb       (huge DBs -> slow SQL)
  * its ground-truth answer is under --max-answer-chars (small judge prompts)
  * its ground-truth tool call(s) actually execute in under --max-call-s
    seconds in the running container (timed live; no LLM involved)

This makes the split NOT representative of the full benchmark: it is biased
toward quick, small-answer questions. Use it for fast iteration; report the
representative split (make_dev_split.py) for real numbers.

Outputs (same layout the runner/evaluator expect):
    data/<name>/<capability_dir>/{input,output}/<domain>.json
    data/<name>/manifest_<capability_dir>.json        (uuids, timings, filters)
    data/<quick_name>/...                             (QUICK split, one question per domain)

Usage (containers must be running):
    python make_fast_split.py --capability 2 --n 100 --quick-n 6
"""
import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

from make_dev_split import CAP_DIRS, DEFAULT_EXCLUDE, LazyGT

DB_ROOT = Path("data/databases")
# Domains with endpoints observed to be very slow when the agent explores
# (not caught by timing the ground-truth call alone).
SLOW_DOMAINS = {2: ["hockey"]}


def dir_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6 if p.exists() else 0.0


def gt_calls(rec):
    return rec["output"][-1]["sequence"].get("tool_call", [])


def gt_answer_chars(rec):
    return len(json.dumps(rec["output"][-1].get("answer")))


async def time_candidates(cap_id, domain, candidates, need, max_call_s, log):
    """Time GT calls for candidates (in order) until `need` pass. Returns accepted [(item, gt, secs)]."""
    from benchmark.mcp_client import load_mcp_config, create_client_and_connect

    # Ground-truth arguments are often stored as strings ("2008" for an integer);
    # the evaluator coerces them to each tool's schema before replaying, so do the same.
    sys.path.insert(0, str(Path(__file__).parent / "evaluator"))
    from mcp_tools import _coerce_args_to_schema

    cfg = load_mcp_config("benchmark/mcp_connection_config.yaml")[cap_id]
    accepted, i = [], 0
    while i < len(candidates) and len(accepted) < need:
        try:
            async with create_client_and_connect(cfg, domain) as session:
                schemas = {t.name: t.inputSchema for t in (await session.list_tools()).tools}
                while i < len(candidates) and len(accepted) < need:
                    item, gt = candidates[i]
                    i += 1
                    t0, err = time.perf_counter(), None
                    for c in gt_calls(gt):
                        args = _coerce_args_to_schema(c.get("arguments") or {}, schemas.get(c["name"]))
                        res = await asyncio.wait_for(session.call_tool(c["name"], args), timeout=max_call_s)
                        if getattr(res, "isError", False):
                            err = res.content[0].text[:80] if res.content else "tool error"
                            break
                    secs = time.perf_counter() - t0
                    if err is None and secs <= max_call_s:
                        accepted.append((item, gt, round(secs, 3)))
                    else:
                        log(f"    reject …{item['uuid'][-12:]} ({err or f'{secs:.1f}s'})")
        except (asyncio.TimeoutError, TimeoutError):
            log(f"    reject …{candidates[i - 1][0]['uuid'][-12:]} (> {max_call_s}s)")
        except Exception as e:  # session died (e.g. after a timeout) — reopen and continue
            log(f"    session error in {domain}: {type(e).__name__}: {str(e)[:120]} — reopening")
    return accepted, i  # i = number of candidates examined (accepted or rejected)


def write_split(root, name, cap, picked, meta):
    dst = root / "data" / name / cap
    for sub in ("input", "output"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
        for f in (dst / sub).glob("*.json"):
            f.unlink()
    uuids, timings = {}, {}
    for d, rows in sorted(picked.items()):
        if not rows:
            continue
        (dst / "input" / f"{d}.json").write_text(json.dumps([r[0] for r in rows], indent=2))
        (dst / "output" / f"{d}.json").write_text(json.dumps([r[1] for r in rows], indent=2))
        uuids[d] = [r[0]["uuid"] for r in rows]
        timings.update({r[0]["uuid"]: r[2] for r in rows})
    n = sum(len(v) for v in uuids.values())
    (root / "data" / name / f"manifest_{cap}.json").write_text(json.dumps(
        {**meta, "n": n, "domains": len(uuids), "uuids": uuids, "gt_call_seconds": timings}, indent=2))
    return n, len(uuids), dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capability", type=int, required=True, choices=CAP_DIRS)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--quick-n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="dev_fast")
    ap.add_argument("--quick-name", default="quick")
    ap.add_argument("--max-db-mb", type=float, default=1000)
    ap.add_argument("--max-answer-chars", type=int, default=2000)
    ap.add_argument("--max-call-s", type=float, default=3.0)
    ap.add_argument("--exclude", nargs="*", default=None,
                    help="extra domains to leave out (default for cap 2: hockey — has a ~30 s "
                         "endpoint the agent tends to call while exploring)")
    ap.add_argument("--exclude-manifest", nargs="*", default=[],
                    help="manifest.json files of other splits whose questions must NOT be reused "
                         "(keeps e.g. a held-out set disjoint from the dev set)")
    ap.add_argument("--root", default=".")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root, cap = Path(args.root), CAP_DIRS[args.capability]
    manifest = root / "data" / args.name / f"manifest_{cap}.json"
    if manifest.exists() and not args.force:
        m = json.loads(manifest.read_text())
        print(f"Fast split already exists ({m['n']} questions, {m['domains']} domains) — reusing it. Use --force to rebuild.")
        return

    src = root / "data" / "train" / cap
    exclude = set(DEFAULT_EXCLUDE.get(args.capability, []))
    exclude |= set(args.exclude if args.exclude is not None else SLOW_DOMAINS.get(args.capability, []))
    log = print

    # 1. Domains: skip excluded and huge-DB domains.
    domains, skipped = [], {}
    for f in sorted((src / "input").glob("*.json")):
        d = f.stem
        mb = dir_mb(root / DB_ROOT / d)
        if d in exclude:
            skipped[d] = "excluded"
        elif mb > args.max_db_mb:
            skipped[d] = f"db {mb:.0f} MB"
        elif not (src / "output" / f.name).exists():
            skipped[d] = "no ground truth"
        else:
            domains.append(d)
    log(f"Domains: {len(domains)} kept, {len(skipped)} skipped: " + ", ".join(f"{d} ({r})" for d, r in skipped.items()))

    # Questions already used by other splits (kept disjoint).
    taken = set()
    for mp in args.exclude_manifest:
        m = json.loads(Path(mp).read_text())
        taken |= {u for us in m.get("uuids", {}).values() for u in us}
    if taken:
        log(f"Excluding {len(taken)} questions already used by: {', '.join(args.exclude_manifest)}")

    # 2. Candidates per domain: in both input and GT, small answer; seeded shuffle.
    rng = random.Random(args.seed)
    cands = {}
    for d in domains:
        inputs = json.loads((src / "input" / f"{d}.json").read_text())
        lazy = LazyGT(src / "output" / f"{d}.json")
        items = [it for it in inputs if it.get("uuid") in lazy and it.get("uuid") not in taken]
        gts = lazy.fetch(it["uuid"] for it in items)
        rows = [(it, gts[it["uuid"]]) for it in items
                if gt_calls(gts[it["uuid"]]) and gt_answer_chars(gts[it["uuid"]]) <= args.max_answer_chars]
        rng.shuffle(rows)
        if rows:
            cands[d] = rows
    order = sorted(cands)
    rng.shuffle(order)
    log(f"Candidates after answer-size filter: {sum(len(v) for v in cands.values())} in {len(cands)} domains")

    # 3. Round-robin quotas, timing lazily; redistribute any shortfall.
    picked = {d: [] for d in order}
    cursor = {d: 0 for d in order}
    target = min(args.n, sum(len(v) for v in cands.values()))
    t_start = time.time()
    while sum(len(v) for v in picked.values()) < target:
        need = {d: 0 for d in order}
        remaining = target - sum(len(v) for v in picked.values())
        progressed = True
        while remaining and progressed:
            progressed = False
            for d in order:
                if remaining and cursor[d] + need[d] < len(cands[d]):
                    need[d] += 1
                    remaining -= 1
                    progressed = True
        if not any(need.values()):
            break
        for d in order:
            if not need[d]:
                continue
            todo = cands[d][cursor[d]:]
            got, examined = asyncio.run(time_candidates(args.capability, d, todo, need[d], args.max_call_s, log))
            cursor[d] += examined
            picked[d].extend(got)
            log(f"  {d:30s} +{len(got)}/{need[d]}  (total {sum(len(v) for v in picked.values())}/{target}, {time.time() - t_start:.0f}s)")

    meta = {"capability": args.capability, "source": str(src), "seed": args.seed,
            "filters": {"max_db_mb": args.max_db_mb, "max_answer_chars": args.max_answer_chars,
                        "max_call_s": args.max_call_s},
            "skipped_domains": skipped,
            "excluded_question_sets": args.exclude_manifest, "n_excluded_questions": len(taken),
            "note": "FAST subset: biased toward quick, small-answer questions; not representative."
                    + (" Disjoint from the excluded question sets (held-out)." if taken else "")}
    n, nd, dst = write_split(root, args.name, cap, picked, meta)
    log(f"\nFast split: {n} questions across {nd} domains -> {dst}")
    if n < args.n:
        log(f"WARNING: only {n} questions met the filters (asked for {args.n}).")

    # 4. QUICK split: the fastest accepted question from each of the first quick-n domains.
    if args.quick_n <= 0:
        return
    quick = {}
    for d in order:
        if len(quick) >= args.quick_n:
            break
        if picked.get(d):
            quick[d] = [min(picked[d], key=lambda r: r[2])]
    qn, qd, qdst = write_split(root, args.quick_name, cap, quick, {**meta, "note": "QUICK smoke-test subset of the fast split."})
    log(f"Quick split: {qn} questions across {qd} domains -> {qdst}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
