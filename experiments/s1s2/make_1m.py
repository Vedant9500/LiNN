#!/usr/bin/env python3
"""Shard-0001 -> MultiPV5 chains for the 1M-row plan (s1s2-owned).

Reads a LOCAL parquet shard with pyarrow (no network flakiness), reuses
lichess_to_chains.convert() by import (shared file untouched), then applies
the 1M-spec filters as a local second pass:
  - min-pvs 5 (MultiPV5: groups with >=5 sibling PVs; convert() keeps top-5)
  - lich1m-FEN dedup (109k known FENs dropped — novelty guaranteed even if
    shard ranges overlapped; same-FEN-different-depth also dropped: strict)
  - NO knodes filter here: knodes is recorded per row, band slicing is a
    trivial instant post-process (band ablation: same rows, different bands)
Writes chains JSONL + stats (group-size/knodes/depth histograms, drop reasons).
Usage: python3 make_1m.py [--parquet /tmp/opencode/shard01.parquet]
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SF = os.path.join(HERE, "..", "sf-chain-distill")
sys.path.insert(0, SF)

from lichess_to_chains import convert  # noqa: E402 (import, never edit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="/tmp/opencode/shard01.parquet")
    ap.add_argument("--out", default="out/lichB-mpv5.jsonl")
    ap.add_argument("--min-depth", type=int, default=20)
    ap.add_argument("--min-pvs", type=int, default=5)
    ap.add_argument("--chunk-rows", type=int, default=500000)
    a = ap.parse_args()

    import pyarrow.parquet as pq
    pf = pq.ParquetFile(a.parquet)
    print(f"rows={pf.metadata.num_rows} row-groups={pf.num_row_groups}", flush=True)

    lich = set()
    with open(os.path.join(SF, "out", "lich1m.jsonl")) as f:
        for line in f:
            lich.add(json.loads(line)["fen"])
    print(f"lich1m fens {len(lich)}", flush=True)

    out_path = os.path.join(HERE, a.out)
    mode = "w"
    n_in = n_out = n_dedup = n_thinpvs = 0
    kn_all = collections.Counter()   # knodes of KEPT rows
    kn_drop = collections.Counter()  # knodes bands of thin groups (sampled)
    depth = collections.Counter()
    sizes = collections.Counter()
    for bg in pf.iter_batches(batch_size=a.chunk_rows,
                              columns=["fen", "line", "depth", "knodes", "cp", "mate"]):
        d = bg.to_pydict()
        rows = [{"fen": d["fen"][i], "line": d["line"][i], "depth": d["depth"][i],
                 "knodes": d["knodes"][i], "cp": d["cp"][i], "mate": d["mate"][i]}
                for i in range(bg.num_rows)]
        n_in += len(rows)
        # pre-stats: raw group sizes (before convert drops)
        g = collections.defaultdict(int)
        for r in rows:
            if r["depth"] >= a.min_depth:
                g[(r["fen"], r["depth"], r["knodes"])] += 1
        for s in g.values():
            sizes[s] += 1
        out, dropped = convert(rows, a.min_depth)
        kept = []
        for row in out:
            if len(row["moves"]) < a.min_pvs:
                n_thinpvs += 1
                continue
            if row["fen"] in lich:
                n_dedup += 1
                continue
            kept.append(row)
            kn_all[row["moves"][0]["nodes"]] += 1
            depth[row["depth"]] += 1
        with open(out_path, mode) as f:
            for row in kept:
                f.write(json.dumps(row) + "\n")
        mode = "a"
        n_out += len(kept)
        print(f"in={n_in} kept={n_out} dedup={n_dedup} thinpv={n_thinpvs} "
              f"dropped={dict(dropped)}", flush=True)
    print(f"DONE in={n_in} kept={n_out} -> {a.out}", flush=True)
    print("kept group-size>=min (all kept have >=5 by construction)", flush=True)
    print("raw group sizes:", dict(sorted(sizes.items())[:12]), flush=True)
    big = {s: c for s, c in sizes.items() if s >= 5}
    print(f"raw groups>=5: {sum(big.values())} of {sum(sizes.values())}", flush=True)
    print("knodes of kept (top 15):", kn_all.most_common(15), flush=True)
    ds = sorted(depth.items())
    print(f"kept depths {ds[0][0]}..{ds[-1][0]}, n_depths={len(ds)}", flush=True)


if __name__ == "__main__":
    main()
