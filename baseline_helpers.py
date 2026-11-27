#!/usr/bin/env python3
"""
Helpers for run_baseline.sh (kept out of the official VAKRA code on purpose).

    python baseline_helpers.py todo         OUT DEV_INPUT [DOMAINS...]
    python baseline_helpers.py domain-stat  OUT DOMAIN
    python baseline_helpers.py quota-hit    OUT DOMAIN
    python baseline_helpers.py prep-retry   OUT DEV_INPUT RETRY_ROOT [DOMAINS...]
    python baseline_helpers.py merge-retry  OUT RETRY_OUT PASS DOMAIN
    python baseline_helpers.py summary      OUT DEV_INPUT [DOMAINS...]
    python baseline_helpers.py judge-errors RESULTS_JSON [--drop]
    python baseline_helpers.py status       OUT          <- check a run from another terminal
    python baseline_helpers.py report       OUT DEV_ROOT RESULTS_JSON

Failure classes (from the runner's per-question `error` string):
    quota    429 / RESOURCE_EXHAUSTED / quota / rate limit       -> retried
    server   5xx / UNAVAILABLE / overloaded / connection / MCP    -> retried
    timeout  agent hit AGENT_TIMEOUT_SECONDS                      -> counted, not retried
    max_steps agent hit the --max-iterations step cap             -> counted, not retried
    too_big  request too large for the model (huge tool output)   -> counted, not retried
    other    anything else (bad request, tool error, ...)         -> counted, not retried
Wrong answers are never retried: they are status "success" and simply score 0.
"""
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

RETRYABLE = {"quota", "server"}

# Order matters. Error strings can quote the request payload (numbers like 429
# or 500 inside tool data), so patterns anchor on the error wording itself, and
# a 400 / INVALID_ARGUMENT is classified before quota/server.
_PATTERNS = [
    ("timeout", re.compile(r"^Agent timed out after")),
    ("max_steps", re.compile(r"GraphRecursionError|Recursion limit of \d+ reached")),
    ("too_big", re.compile(r"exceeds the maximum number of tokens|input token count|"
                           r"request payload size exceeds|context.?length.?exceeded", re.I)),
    ("other",   re.compile(r"INVALID_ARGUMENT|Error code: 400|\b400 Bad Request")),
    ("quota",   re.compile(r"RESOURCE_EXHAUSTED|RateLimitError|Error code: 429|Error code: 402|"
                           r"exceeded your current quota|rate.?limit|budget|allowance", re.I)),
    ("server",  re.compile(r"Error code: 50[0234]|\b50[0234] (UNAVAILABLE|INTERNAL)|UNAVAILABLE|"
                           r"overloaded|DEADLINE_EXCEEDED|InternalServerError|ServerError|"
                           r"ReadError|ReadTimeout|RemoteProtocolError|ConnectError|"
                           r"MCPError|Connection closed", re.I)),
]
# Gemini puts the violated quota id in the error, e.g.
# "GenerateRequestsPerDayPerProjectPerModel-FreeTier".
_DAILY = re.compile(r"PerDay", re.I)
_TAMU_DAILY = re.compile(r"Error code: 402|budget|allowance", re.I)


def classify(rec):
    if rec.get("status") == "success":
        return "ok"
    err = str(rec.get("error", ""))
    for name, pat in _PATTERNS:
        if pat.search(err):
            return name
    return "other"


def domain_files(out):
    return sorted(p for p in Path(out).glob("*.json")
                  if not p.name.endswith("_tools.json") and p.name not in NON_DOMAIN_FILES
                  and not p.name.startswith("."))  # pathlib glob also matches dotfiles (.session.json)


# Run artifacts that live next to the per-domain prediction files.
NON_DOMAIN_FILES = {"results.json", "failures.json"}


def load(p):
    return json.loads(Path(p).read_text())


def dev_domains(dev_input, only):
    ds = sorted(p.stem for p in Path(dev_input).glob("*.json"))
    return [d for d in ds if d in only] if only else ds


# ---------------------------------------------------------------------------
def cmd_todo(out, dev_input, *only):
    """Domains in the dev split with no output file yet."""
    for d in dev_domains(dev_input, set(only)):
        if not (Path(out) / f"{d}.json").exists():
            print(d)


def cmd_domain_stat(out, domain):
    p = Path(out) / f"{domain}.json"
    if not p.exists():
        print("    no output file written")
        return
    c = Counter(classify(r) for r in load(p))
    rest = ", ".join(f"{k}={v}" for k, v in sorted(c.items()) if k != "ok")
    print(f"    {c.get('ok', 0)}/{sum(c.values())} ran OK" + (f"  ({rest})" if rest else ""))


def cmd_quota_hit(out, domain):
    """Exit 0 (= stop the run) only if Gemini says a *daily* quota was hit.

    Gemini names the violated quota in the error ('quotaId': '...PerDay...' vs
    '...PerMinute...'). Per-minute 429s are not a reason to stop: those
    questions are simply retried in the next pass, after a wait.
    """
    p = Path(out) / f"{domain}.json"
    if not p.exists():
        sys.exit(1)
    for r in load(p):
        if classify(r) != "quota":
            continue
        if any(_DAILY.search(q) for q in _quota_ids(r)):
            sys.exit(0)
        # TAMU AI: a daily $ allowance per user. Its exact error text is not
        # documented, so treat payment/budget/allowance wording as "daily".
        if _TAMU_DAILY.search(str(r.get("error", ""))):
            sys.exit(0)
    # TAMU has no per-minute limit (none observed) but does not document its
    # out-of-allowance error either: if EVERY question of a domain got a 429,
    # assume the daily allowance is gone rather than burning through the run.
    recs = load(p)
    if os.environ.get("PROVIDER") == "tamu" and len(recs) >= 2 and all(classify(r) == "quota" for r in recs):
        sys.exit(0)
    sys.exit(1)


def _quota_ids(rec):
    return re.findall(r"'quotaId': '([^']+)'", str(rec.get("error", "")))


def cmd_prep_retry(out, dev_input, retry_root, *only):
    """Write RETRY_ROOT/input/<domain>.json with only the retryable failed questions."""
    inp_dir = Path(retry_root) / "input"
    inp_dir.mkdir(parents=True, exist_ok=True)
    for f in inp_dir.glob("*.json"):
        f.unlink()
    for p in domain_files(out):
        if only and p.stem not in only:
            continue
        failed = {r["uuid"] for r in load(p) if classify(r) in RETRYABLE}
        if not failed:
            continue
        src = Path(dev_input) / p.name
        items = [it for it in load(src) if it.get("uuid") in failed]
        if items:
            (inp_dir / p.name).write_text(json.dumps(items, indent=2))
            print(p.stem)


def _merge_file(target, retry_file, archive):
    """Replace records in `target` by uuid with those from `retry_file`."""
    new = {r["uuid"]: r for r in load(retry_file)}
    old = load(target)
    replaced = [r for r in old if r["uuid"] in new]
    merged = [new.get(r["uuid"], r) for r in old]
    target.write_text(json.dumps(merged, indent=2))
    if archive is not None and replaced:
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_text(json.dumps(replaced, indent=2))
    return len(replaced)


def cmd_merge_retry(out, retry_out, pass_no, domain):
    out, retry_out = Path(out), Path(retry_out)
    rf = retry_out / f"{domain}.json"
    if not rf.exists():
        print(f"    retry produced no output for {domain}")
        return
    n = _merge_file(out / f"{domain}.json", rf,
                    out / "_failed_attempts" / f"pass{pass_no}" / f"{domain}.json")
    tf = retry_out / f"{domain}_tools.json"
    if tf.exists() and (out / f"{domain}_tools.json").exists():
        _merge_file(out / f"{domain}_tools.json", tf, None)
    print(f"    merged {n} retried question(s) into {domain}.json")
    # Predictions changed: drop the domain's old score so the evaluator (which
    # skips already-scored domains on resume) scores it again.
    res_path = out / "results.json"
    if n and res_path.exists():
        res = load(res_path)
        if res.get("domains", {}).pop(domain, None) is not None:
            res_path.write_text(json.dumps(res, indent=2))
            print(f"    dropped stale score for {domain} from results.json (will be re-scored)")


def cmd_summary(out, dev_input, *only):
    doms = dev_domains(dev_input, set(only))
    expected = sum(len(load(Path(dev_input) / f"{d}.json")) for d in doms)
    cls, errs, dur = Counter(), {}, []
    for p in domain_files(out):
        if p.stem not in doms:
            continue
        for r in load(p):
            c = classify(r)
            cls[c] += 1
            if c != "ok":
                key = str(r.get("error", ""))[:110]
                if c == "quota" and _quota_ids(r):
                    key = "quota hit: " + ", ".join(sorted(set(_quota_ids(r))))
                errs.setdefault(c, Counter())[key] += 1
            if r.get("status") == "success" and r.get("duration_s"):
                dur.append(r["duration_s"])
    done = sum(cls.values())
    print(f"Questions with output: {done}/{expected}")
    print(f"Ran OK: {cls.get('ok', 0)}   (correctness is decided by the evaluator, not here)")
    for c in ("quota", "server", "timeout", "max_steps", "too_big", "other"):
        if cls.get(c):
            tag = "will be retried on re-run" if c in RETRYABLE else "counts as a failure"
            print(f"  {c:8s} {cls[c]:4d}  ({tag})")
            for e, n in errs[c].most_common(2):
                print(f"           {n}x {e}")
    if dur:
        dur.sort()
        print(f"Time per OK question: median {dur[len(dur)//2]:.1f}s, max {dur[-1]:.1f}s")
    if done < expected:
        print("Not finished — some questions have no output yet. Re-run the same command to continue.")
        sys.exit(3)
    n = sum(cls.get(c, 0) for c in RETRYABLE)
    if n > max(2, 0.05 * expected):
        print(f"{n} question(s) ({100 * n / expected:.0f}%) still failing for infrastructure reasons"
              " (quota / server) — too many to score as real failures. Re-run the same command later"
              " (e.g. after the daily allowance resets).")
        sys.exit(3)
    if n:
        print(f"{n} question(s) still failing for infrastructure reasons after the retry passes —"
              " they will be scored as failures. (Re-running the same command later retries them again"
              " and re-scores their domains.)")
        sys.exit(4)


def cmd_judge_errors(results_json, *flags):
    """List domains whose scores contain judge errors (scored 0 by the evaluator).

    With --drop, remove those domains from results.json so the evaluator's
    resume logic re-scores them on the next run.
    """
    p = Path(results_json)
    if not p.exists():
        return
    res = load(p)
    bad = {d: json.dumps(v).count("Judge Error") for d, v in res.get("domains", {}).items()}
    bad = {d: n for d, n in bad.items() if n}
    for d, n in sorted(bad.items()):
        print(f"{d}\t{n}")
    if "--drop" in flags and bad:
        for d in bad:
            res["domains"].pop(d, None)
        p.write_text(json.dumps(res, indent=2))


# ---------------------------------------------------------------------------
# Progress / status
# ---------------------------------------------------------------------------
_STATUS_LINE = re.compile(r"^\[capability_\d\]\s+Status: (\w+)", re.M)


def _fmt_dur(s):
    if s is None:
        return "?"
    s = int(s)
    h, m = divmod(s, 3600)
    m, s = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def _tail(path, nbytes=4_000_000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - nbytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def cmd_session_start(out, dev_input, log_path, *only):
    """Record the start of a run session (for elapsed time / ETA)."""
    doms = dev_domains(dev_input, set(only))
    done = sum(len(load(Path(out) / f"{d}.json")) for d in doms if (Path(out) / f"{d}.json").exists())
    (Path(out) / ".session.json").write_text(json.dumps({
        "start": time.time(), "done_at_start": done, "dev_input": str(dev_input),
        "log": str(log_path), "only": list(only)}))
    (Path(out) / ".phase").write_text("starting")


def _progress(out):
    out = Path(out)
    sess = json.loads((out / ".session.json").read_text())
    dev_input, only = sess["dev_input"], set(sess.get("only") or [])
    phase = (out / ".phase").read_text().strip() if (out / ".phase").exists() else "?"
    doms = dev_domains(dev_input, only)
    total = sum(len(load(Path(dev_input) / f"{d}.json")) for d in doms)

    cls, durs, done_doms = Counter(), [], 0
    for d in doms:
        p = out / f"{d}.json"
        if p.exists():
            done_doms += 1
            for r in load(p):
                cls[classify(r)] += 1
                if r.get("duration_s"):
                    durs.append(r["duration_s"])
    done = sum(cls.values())

    # In-flight domain: questions finished since the last "--- <domain>" marker.
    tail = _tail(sess["log"])
    cur, inflight = None, 0
    idx = tail.rfind("\n--- ")
    if idx != -1 and phase == "running":
        cur = tail[idx + 5:].split("\n", 1)[0].strip()
        if not (out / f"{cur}.json").exists():
            inflight = len(_STATUS_LINE.findall(tail[idx:]))
        else:
            cur = None

    elapsed = time.time() - sess["start"]
    session_done = done + inflight - sess["done_at_start"]
    if session_done > 0:
        per_q = elapsed / session_done
    else:
        per_q = (sum(durs) / len(durs)) if durs else None
    remaining = total - done - inflight
    eta = remaining * per_q if (per_q and phase == "running") else None
    failed = done - cls.get("ok", 0)
    fails = ", ".join(f"{k} {v}" for k, v in sorted(cls.items()) if k != "ok")

    lines = [
        f"phase      : {phase}",
        f"questions  : {done + inflight}/{total} done ({100 * (done + inflight) / max(total, 1):.0f}%)"
        f" — {cls.get('ok', 0)} ran OK, {failed} failed" + (f" ({fails})" if fails else ""),
        f"domains    : {done_doms}/{len(doms)} finished" + (f" — now: {cur} ({inflight} done)" if cur else ""),
        f"elapsed    : {_fmt_dur(elapsed)} this session"
        + (f" — {per_q:.0f}s per question" if per_q else ""),
        f"time left  : ~{_fmt_dur(eta)}" if eta is not None else "time left  : —",
    ]
    if phase.startswith("scoring") and (out / "results.json").exists():
        try:
            n_scored = len(load(out / "results.json").get("domains", {}))
            lines.append(f"scoring    : {n_scored}/{len(doms)} domains scored")
        except Exception:
            pass
    one_line = (f"[progress] {done + inflight}/{total} questions | {cls.get('ok', 0)} ok, {failed} failed | "
                f"elapsed {_fmt_dur(elapsed)} | " + (f"{per_q:.0f}s/q | " if per_q else "")
                + (f"ETA ~{_fmt_dur(eta)} | " if eta is not None else "") + phase
                + (f" | {cur}" if cur else ""))
    return one_line, "\n".join(lines)


def cmd_progress(out):
    """Print a one-line progress update and refresh OUT/status.txt."""
    try:
        one, full = _progress(out)
    except Exception as e:  # never let progress reporting break a run
        print(f"[progress] unavailable ({type(e).__name__})")
        return
    (Path(out) / "status.txt").write_text(full + f"\nupdated    : {time.strftime('%H:%M:%S')}\n")
    print(one, flush=True)


def cmd_status(out):
    """Full status for a run folder (usable from another terminal)."""
    _, full = _progress(out)
    print(full)


# ---------------------------------------------------------------------------
# Final report
# ---------------------------------------------------------------------------
def _md(s, n=None):
    s = str(s).replace("|", "\\|").replace("\n", " ")
    return (s[: n - 1] + "…") if n and len(s) > n else s


def _why(meta, rec):
    import ast
    if rec is not None and classify(rec) != "ok":
        return f"run failed ({classify(rec)})"
    expl = meta.get("score_explanation") or {}
    if isinstance(expl, str):
        try:
            expl = ast.literal_eval(expl)
        except Exception:
            expl = {"raw": expl}
    if not isinstance(expl, dict):
        expl = {"raw": str(expl)}

    def num(v):  # evaluator stores floats (or their string form); None when a check was skipped
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    em, ans, gr = (num(meta.get(k)) for k in ("exactmatch_score", "answer_score", "groundedness_score"))
    if "Judge Error" in str(expl):
        return "JUDGE ERROR"
    if gr == 1.0:
        return "correct" + (" (tool output matched)" if em == 1.0 else " (judge: answer matches)")
    if gr == 0.0:
        return "not grounded: " + _md(expl.get("groundedness") or "", 90)
    if ans == 0.0:
        return "wrong answer: " + _md(expl.get("answer") or "", 90)
    return "unknown (see results.json)"


def cmd_report(out, dev_root, results_json):
    out, dev_root = Path(out), Path(dev_root)
    res = load(results_json)
    sess = json.loads((out / ".session.json").read_text()) if (out / ".session.json").exists() else {}
    env = os.environ
    s = res.get("summary", {})
    preds = {p.stem: {r["uuid"]: r for r in load(p)} for p in domain_files(out)}
    gts = {p.stem: {r["uuid"]: r for r in load(p)} for p in (dev_root / "output").glob("*.json")}
    manifest = next(iter(dev_root.parent.glob(f"manifest_{dev_root.name}.json")), None)
    man = load(manifest) if manifest else {}

    fpath = out / "failures.json"
    fail = load(fpath) if fpath.exists() else {"summary": {}, "failures": []}
    fail_by_uuid = {f["uuid"]: f for f in fail.get("failures", [])}

    rows, cls, why_c, durs = [], Counter(), Counter(), []
    for d, dv in sorted(res.get("domains", {}).items()):
        for dl in dv.get("dialogues", []):
            u = dl["uuid"]
            turn = (dl.get("details", {}).get("per_turn") or [{}])[0]
            meta = turn.get("metadata", {})
            rec = preds.get(d, {}).get(u)
            gt = gts.get(d, {}).get(u)
            c = classify(rec) if rec else "missing"
            cls[c] += 1
            why = _why(meta, rec)
            why_c[why.split(":")[0].split(" (")[0]] += 1
            if rec and rec.get("duration_s"):
                durs.append(rec["duration_s"])
            agent_tools = ", ".join(c2["name"] for c2 in (rec or {}).get("output", [{}])[-1].get("sequence", {}).get("tool_call", []))
            if not agent_tools and u in fail_by_uuid:   # runner saved no calls (step cap / timeout): use the log reconstruction
                agent_tools = ", ".join(c2["name"] for c2 in fail_by_uuid[u]["calls"])
            if u in fail_by_uuid:
                why = f"{fail_by_uuid[u]['primary']} — {why}"
            rows.append({
                "domain": d, "q": turn.get("query", ""), "score": dl.get("score"),
                "gt_tool": ", ".join(c2["name"] for c2 in (gt or {}).get("output", [{}])[-1].get("sequence", {}).get("tool_call", [])),
                "agent_tools": agent_tools,
                "answer": (rec or {}).get("output", [{}])[-1].get("answer", ""),
                "gt_answer": json.dumps((gt or {}).get("output", [{}])[-1].get("answer", "")),
                "why": why, "secs": (rec or {}).get("duration_s"),
            })

    n = s.get("n_samples") or len(rows)
    mean = s.get("mean_dialogue_score")
    right_tool = sum(1 for r in rows if r["gt_tool"] and r["gt_tool"].split(", ")[0] in r["agent_tools"].split(", "))
    L = []
    L.append(f"# VAKRA baseline — capability {env.get('CAP', '?')} ({res.get('capability_name', '')})\n")
    L.append(f"**Score: {100 * mean:.1f}%** ({s.get('n_correct')}/{n} dialogues correct)\n" if mean is not None else "**Score: n/a**\n")
    L.append("| | |\n|---|---|")
    variant = env.get("AGENT_VARIANT") or ""
    L.append(f"| Agent | `{env.get('PROVIDER', '?')}` / `{env.get('MODEL', '?')}` — "
             + (f"ReAct agent + **variant `{variant}`**" if variant else "official ReAct agent")
             + f", max steps {env.get('MAX_ITERATIONS') or 'none'}, top-k tools {env.get('TOP_K_TOOLS', '128 (default)')}, timeout {env.get('AGENT_TIMEOUT_SECONDS', '300')} s |")
    judge_model = env.get("JUDGE_MODEL", "protected.gpt-4.1-mini") if env.get("JUDGE_BACKEND") == "tamu" else "openai/gpt-oss-120b"
    L.append(f"| Judge | `{env.get('JUDGE_BACKEND', '?')}` / `{judge_model}`"
             + (" — not the official judge model; scores are not directly comparable to official numbers" if env.get("JUDGE_BACKEND") == "tamu" else "") + " |")
    L.append(f"| Split | `{env.get('SPLIT', '?')}` — {man.get('n', n)} questions, {man.get('domains', '?')} domains, seed {man.get('seed', '?')}"
             + (f". {man['note']}" if man.get("note") else "") + " |")
    L.append(f"| Run | {time.strftime('%Y-%m-%d %H:%M')}; agent time {_fmt_dur(sum(durs))} total, median {sorted(durs)[len(durs) // 2]:.1f} s/question |" if durs else "| Run | — |")
    L.append(f"| Run status | " + ", ".join(f"{k}: {v}" for k, v in sorted(cls.items())) + " |")
    L.append(f"| Picked the ground-truth tool | {right_tool}/{len(rows)} |")
    L.append("")
    L.append("## Outcome breakdown\n")
    L.append("| Outcome | Questions |\n|---|---:|")
    for k, v in why_c.most_common():
        L.append(f"| {_md(k)} | {v} |")
    L.append("")
    if fail.get("failures"):
        fs = fail["summary"]
        L.append(f"## Failure analysis ({fs.get('n_failed')} failed questions)\n")
        L.append("Main cause per failed question (from replaying the agent's calls and the correct call; see `failures.json`):\n")
        L.append("| Main cause | Questions | Domains |\n|---|---:|---|")
        for k, v in fs.get("primary", {}).items():
            doms = sorted({f["domain"] for f in fail["failures"] if f["primary"] == k})
            L.append(f"| {_md(k)} | {v} | {_md(', '.join(doms), 120)} |")
        L.append("")
        if fs.get("tags"):
            L.append("| Contributing pattern | Questions |\n|---|---:|")
            for k, v in fs["tags"].items():
                L.append(f"| {_md(k)} | {v} |")
            L.append("")
        L.append("### Failed questions, step by step\n")
        for i, f in enumerate(fail["failures"], 1):
            gtc = "; ".join(f"{c['name']}({json.dumps(c['arguments'])})" for c in f["gt_calls"])
            L.append(f"**F{i}. [{f['domain']}] {_md(f['query'])}**  ")
            L.append(f"- Main cause: **{f['primary']}**" + (f" — {', '.join(f['tags'])}" if f["tags"] else ""))
            L.append(f"- Correct call: `{_md(gtc, 200)}` → `{_md(f.get('gt_result'), 150)}`")
            L.append(f"- Agent's calls ({len(f['calls'])}, from {f['calls_source']}):")
            for j, c in enumerate(f["calls"][:15], 1):
                mark = " ✅ correct result" if c.get("matches_gt_result") else ""
                L.append(f"    {j}. `{_md(c['name'])}({_md(json.dumps(c['arguments']), 120)})` → `{_md(c.get('result'), 110)}`{mark}")
            if len(f["calls"]) > 15:
                L.append(f"    … {len(f['calls']) - 15} more")
            L.append(f"- Agent's answer: {_md(f.get('agent_answer') or '(none)', 250)}")
            if f.get("judge_explanation"):
                L.append(f"- Judge: {_md(f['judge_explanation'], 250)}")
            L.append("")
    L.append("## Per domain\n")
    L.append("| Domain | Questions | Score |\n|---|---:|---:|")
    for d, dv in sorted(res.get("domains", {}).items()):
        ds = dv.get("summary", {})
        L.append(f"| {d} | {ds.get('num_samples')} | {100 * (ds.get('mean_dialogue_score') or 0):.0f}% |")
    L.append("")
    L.append("## Per question\n")
    L.append("| # | Domain | Question | Score | Ground-truth tool | Agent's tools | Why | Time |\n|---:|---|---|---:|---|---|---|---:|")
    for i, r in enumerate(rows, 1):
        L.append(f"| {i} | {r['domain']} | {_md(r['q'], 80)} | {r['score']} | `{_md(r['gt_tool'], 45)}` | "
                 f"`{_md(r['agent_tools'], 60)}` | {_md(r['why'], 110)} | {r['secs'] or 0:.0f}s |")
    L.append("")
    L.append("## Answers\n")
    for i, r in enumerate(rows, 1):
        L.append(f"**{i}. {_md(r['q'])}**  \n- Agent: {_md(r['answer'], 300)}  \n- Ground truth: {_md(r['gt_answer'], 300)}  \n- Verdict: {_md(r['why'], 200)}\n")
    (out / "report.md").write_text("\n".join(L))
    print(f"Report written: {out / 'report.md'}")
    if mean is not None:
        print(f"SCORE: {100 * mean:.1f}% ({s.get('n_correct')}/{n})  |  picked ground-truth tool: {right_tool}/{len(rows)}")
    for k, v in why_c.most_common():
        print(f"  {v:4d}  {k}")


if __name__ == "__main__":
    cmds = {
        "todo": cmd_todo, "domain-stat": cmd_domain_stat, "quota-hit": cmd_quota_hit,
        "prep-retry": cmd_prep_retry, "merge-retry": cmd_merge_retry,
        "summary": cmd_summary, "judge-errors": cmd_judge_errors,
        "session-start": cmd_session_start, "progress": cmd_progress,
        "status": cmd_status, "report": cmd_report,
    }
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]](*sys.argv[2:])
