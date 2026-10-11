#!/usr/bin/env python3
"""Audit HF lichess evals for the 1M-row MultiPV5 plan (isolated, s1s2-owned).

Streams N parquet rows, groups by (fen,depth,knodes) like lichess_to_chains,
reports: group-size histogram (are 5-PV groups real?), knodes bands (is there
a dominant band for fixed-node filtering?), depth mix, overlap with lich1m.
Usage: python3 audit_mp.py [--rows 500000]
"""
import argparse
import collections
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=500000)
    a = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("Lichess/chess-position-evaluations", split="train",
                      streaming=True)
    groups = collections.defaultdict(list)
    kn = collections.Counter()
    depth = collections.Counter()
    n = 0
    for r in ds:
        groups[(r["fen"], r["depth"], r["knodes"])].append(1)
        kn[r["knodes"]] += 1
        depth[r["depth"]] += 1
        n += 1
        if n >= a.rows:
            break
    print(f"parquet rows {n} -> groups {len(groups)}", flush=True)
    sizes = collections.Counter(len(v) for v in groups.values())
    print("group-size histogram (PVs per group):", flush=True)
    for s in sorted(sizes):
        print(f"  size {s}: {sizes[s]} groups", flush=True)
    ge = {k: sum(v for s, v in sizes.items() if s >= k) for k in (2, 3, 4, 5)}
    print("groups with >=k PVs: " + " ".join(f">={k}={v}" for k, v in ge.items()),
          flush=True)
    print("top knodes bands:", kn.most_common(8), flush=True)
    ds_ = sorted(depth.items())
    import statistics
    print(f"depth: min={ds_[0][0]} max={ds_[-1][0]} median~{statistics.median([d for d, _ in ds_ for _ in range(1)])}",
          flush=True)
    # overlap with lich1m
    lich = set()
    with open(os.path.join(HERE, "..", "sf-chain-distill", "out", "lich1m.jsonl")) as f:
        import json
        for line in f:
            lich.add(json.loads(line)["fen"])
    sample_fens = {g[0] for g in groups}
    print(f"lich1m fens {len(lich)}, overlap with sample {len(sample_fens & lich)} "
          f"({len(sample_fens & lich)/max(1,len(sample_fens))*100:.1f}% of sample)", flush=True)


if __name__ == "__main__":
    main()
