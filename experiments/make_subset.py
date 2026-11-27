#!/usr/bin/env python3
"""
Build a fixed question subset (input + ground truth) from existing question sets, for targeted re-runs.

    python experiments/make_subset.py --name m2fail --from-failures output/M2_..._fast output/M2_..._fast500 \
        --note "GPT-5.5 (M2) failures"
    python experiments/make_subset.py --name e2smoke --uuids ee275d64dafc-d2bcf3a6faee --note "smoke test"

Writes data/<name>/capability_2_dashboard_apis/{input,output}/<domain>.json and a manifest; run it with
SPLIT=<name> bash run_baseline.sh 2 ...
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAP = "capability_2_dashboard_apis"
SOURCES = ["dev_fast", "fast500"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--uuids", nargs="*", default=[])
    ap.add_argument("--from-failures", nargs="*", default=[], help="run folders: take every question with score < 1")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    want = set(a.uuids)
    origin = {}
    for o in a.from_failures:
        res = json.loads((Path(o) / "results.json").read_text())
        for d in res["domains"].values():
            for dl in d["dialogues"]:
                if float(dl["score"]) < 1:
                    want.add(dl["uuid"])
                    origin[dl["uuid"]] = str(o)
    base = ROOT / "data" / a.name / CAP
    found, domains = 0, {}
    for part in ("input", "output"):
        recs = {}
        for s in SOURCES:
            for p in (ROOT / "data" / s / CAP / part).glob("*.json"):
                for r in json.loads(p.read_text()):
                    if r["uuid"] in want:
                        recs.setdefault(p.stem, []).append(r)
        (base / part).mkdir(parents=True, exist_ok=True)
        for d, rs in recs.items():
            (base / part / f"{d}.json").write_text(json.dumps(rs, indent=1))
        if part == "input":
            found = sum(len(v) for v in recs.values())
            domains = {d: [r["uuid"] for r in rs] for d, rs in recs.items()}
    assert found == len(want), f"found {found} of {len(want)} questions"
    man = {"capability": 2, "n": found, "domains": len(domains), "seed": None, "note": a.note,
           "origin_run": origin, "uuids": domains}
    (ROOT / "data" / a.name / f"manifest_{CAP}.json").write_text(json.dumps(man, indent=1))
    print(f"data/{a.name}: {found} questions in {len(domains)} domains")


if __name__ == "__main__":
    main()
