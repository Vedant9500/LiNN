#!/usr/bin/env python3
"""Scale query: 10k fens x depths 4,6,8,10, MultiPV 3 (isolated probe).

Sharded + parallel: --shards N --shard i lets N processes each run one
SF instance on its own fen slice (SF Threads=2 each). 10k fens x 4 depths
= 40k rows. At ~4ms/query/d4-scale (~2-3x at d10), expect ~10-20 min
with 8 shards on the 4060-laptop CPU (SF is CPU-bound, GPU untouched).

Usage:
  for i in $(seq 0 7); do python3 query_scale.py --shards 8 --shard $i & done; wait
  cat out/scale_chains.*.jsonl > out/scale_chains.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from query_sf import SF, DEF_SF

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fens", default="out/scale_positions.fen")
    ap.add_argument("--depths", default="4,6,8,10")
    ap.add_argument("--multipv", type=int, default=3)
    ap.add_argument("--sf", default=DEF_SF)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--out", default="out/scale_chains.jsonl")
    a = ap.parse_args()
    depths = [int(d) for d in a.depths.split(",")]
    fens = [l.strip() for l in open(a.fens) if l.strip()]
    mine = [f for i, f in enumerate(fens) if i % a.shards == a.shard]
    out = a.out if a.shards == 1 else f"{a.out}.{a.shard}"
    sf = SF(a.sf, threads=a.threads, multipv=a.multipv)
    n = 0
    with open(out, "w") as fo:
        for i, fen in enumerate(mine):
            for d in depths:
                moves = sf.query(fen, d)
                fo.write(json.dumps({"fen": fen, "depth": d, "moves": moves}) + "\n")
                n += 1
            if (i + 1) % 100 == 0:
                print(f"shard {a.shard}: [{i+1}/{len(mine)}]", flush=True)
    sf.close()
    print(f"shard {a.shard}: wrote {n} rows ({len(mine)} fens x {len(depths)}) -> {out}")

if __name__ == "__main__":
    main()
