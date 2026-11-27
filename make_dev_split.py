#!/usr/bin/env python3
"""
Build a FIXED held-out dev set from VAKRA's public train split.

For one capability, samples N dialogues spread evenly across domains
(round-robin over shuffled domains, fixed seed) and writes them in the same
layout the benchmark runner and evaluator expect:

    data/dev/<capability_dir>/input/<domain>.json    questions (runner input)
    data/dev/<capability_dir>/output/<domain>.json   ground truth (evaluator)
    data/dev/manifest_<capability_dir>.json          which uuids, seed, N

The split is created once and then reused: re-running does nothing unless you
pass --force. Keep it fixed so every system is compared on the same questions,
and don't look at these questions while tuning (use the rest of train for that).

Usage (from ~/vakra):
    python make_dev_split.py --capability 1 --n 100
    python make_dev_split.py --capability 2 --n 100
"""
import argparse
import json
import random
import sys
from pathlib import Path

CAP_DIRS = {
    1: "capability_1_bi_apis",
    2: "capability_2_dashboard_apis",
    3: "capability_3_multihop_reasoning",
    4: "capability_4_multiturn",
}
# Domains that failed MCP validation on this machine (capability 1). Excluded
# from the dev set so infra failures don't count as agent failures.
DEFAULT_EXCLUDE = {1: ["airline", "coinmarketcap", "talkingdata"]}

# Ground-truth files above this size are streamed (ijson) instead of loaded
# whole: capability 2 has GT files of 0.3-2.2 GB that would exhaust RAM.
STREAM_THRESHOLD_BYTES = 200 * 1024 * 1024


class LazyGT:
    """uuid -> GT record, without holding a huge GT file in memory.

    Small files: plain json.load (identical to the original behaviour).
    Large files: one streaming pass collects uuids; records are fetched later,
    in a second streaming pass, only for the uuids that were actually picked.
    """

    def __init__(self, path):
        self.path = path
        self.streamed = path.stat().st_size > STREAM_THRESHOLD_BYTES
        if self.streamed:
            import ijson
            with open(path, "rb") as fh:
                self._uuids = set(ijson.items(fh, "item.uuid"))
            self._records = None
        else:
            self._records = {r["uuid"]: r for r in json.loads(path.read_text())}
            self._uuids = set(self._records)

    def __contains__(self, uuid):
        return uuid in self._uuids

    def fetch(self, uuids):
        """Return {uuid: record} for the given uuids (last occurrence wins, as with a dict)."""
        wanted = set(uuids)
        if not self.streamed:
            return {u: self._records[u] for u in wanted}
        import ijson
        found = {}
        with open(self.path, "rb") as fh:
            for rec in ijson.items(fh, "item", use_float=True):
                if rec.get("uuid") in wanted:
                    found[rec["uuid"]] = rec
        return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capability", type=int, required=True, choices=CAP_DIRS)
    ap.add_argument("--n", type=int, default=100, help="dev-set size (default 100)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude", nargs="*", default=None,
                    help="domains to leave out (default: known-bad ones)")
    ap.add_argument("--root", default=".", help="VAKRA repo root (default: .)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = ap.parse_args()

    root = Path(args.root)
    cap = CAP_DIRS[args.capability]
    src = root / "data" / "train" / cap
    dst = root / "data" / "dev" / cap
    manifest = root / "data" / "dev" / f"manifest_{cap}.json"

    if manifest.exists() and not args.force:
        m = json.loads(manifest.read_text())
        print(f"Dev split already exists ({m['n']} dialogues, seed {m['seed']}) — reusing it.")
        print(f"  {manifest}\nUse --force only if you really want a different split.")
        return

    if not (src / "input").is_dir() or not (src / "output").is_dir():
        sys.exit(f"Missing {src}/input or {src}/output — is the train split downloaded?")

    exclude = set(args.exclude if args.exclude is not None else DEFAULT_EXCLUDE.get(args.capability, []))

    # Load inputs and ground truth per domain, keeping only uuids present in both.
    by_domain = {}
    gt_by_domain = {}
    for f in sorted((src / "input").glob("*.json")):
        domain = f.stem
        if domain in exclude:
            continue
        gt_file = src / "output" / f.name
        if not gt_file.exists():
            print(f"  skip {domain}: no ground-truth file")
            continue
        inputs = json.loads(f.read_text())
        if gt_file.stat().st_size > STREAM_THRESHOLD_BYTES:
            print(f"  streaming large ground truth: {gt_file.name} "
                  f"({gt_file.stat().st_size / 1e9:.1f} GB)")
        gts = LazyGT(gt_file)
        items = [r for r in inputs if r.get("uuid") in gts]
        if items:
            by_domain[domain] = items
            gt_by_domain[domain] = gts

    if not by_domain:
        sys.exit("No usable domains found.")

    total = sum(len(v) for v in by_domain.values())
    n = min(args.n, total)
    rng = random.Random(args.seed)
    for d in by_domain:
        rng.shuffle(by_domain[d])
    domains = sorted(by_domain)
    rng.shuffle(domains)

    # Round-robin across domains so coverage is as even as possible.
    picked = {d: [] for d in domains}
    cursor = {d: 0 for d in domains}
    count = 0
    while count < n:
        progressed = False
        for d in domains:
            if count >= n:
                break
            if cursor[d] < len(by_domain[d]):
                picked[d].append(by_domain[d][cursor[d]])
                cursor[d] += 1
                count += 1
                progressed = True
        if not progressed:
            break

    if dst.exists() and args.force:
        for sub in ("input", "output"):
            for f in (dst / sub).glob("*.json"):
                f.unlink()
    (dst / "input").mkdir(parents=True, exist_ok=True)
    (dst / "output").mkdir(parents=True, exist_ok=True)

    uuids = {}
    for d, items in picked.items():
        if not items:
            continue
        (dst / "input" / f"{d}.json").write_text(json.dumps(items, indent=2))
        recs = gt_by_domain[d].fetch(r["uuid"] for r in items)
        gt = [recs[r["uuid"]] for r in items]
        (dst / "output" / f"{d}.json").write_text(json.dumps(gt, indent=2))
        uuids[d] = [r["uuid"] for r in items]

    manifest.write_text(json.dumps({
        "capability": args.capability,
        "source": str(src),
        "n": count,
        "seed": args.seed,
        "excluded_domains": sorted(exclude),
        "domains": len(uuids),
        "uuids": uuids,
    }, indent=2))

    print(f"Dev split for {cap}: {count} dialogues across {len(uuids)} domains "
          f"(from {total} available, seed {args.seed}).")
    print(f"  questions:    {dst / 'input'}")
    print(f"  ground truth: {dst / 'output'}")
    print(f"  manifest:     {manifest}")


if __name__ == "__main__":
    main()
