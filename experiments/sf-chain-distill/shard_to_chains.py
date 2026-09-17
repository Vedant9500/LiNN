#!/usr/bin/env python3
"""Local parquet shard -> chains.jsonl (incremental, crash-safe).

Streams ONE local shard row-group by row-group (54M rows ~2GB fits nowhere
in RAM whole; one RG ~1M rows is fine), converts via lichess_to_chains, and
APPENDS chains rows per group. A kill loses one RG, not the shard.

Shard 0: 54,372,489 rows x depth>=20 x >=2-PV groups -> expect ~10M chains.

Usage: python3 shard_to_chains.py /mnt/windows_d/lichess_data/data/data_0000.parquet out/lichS0.jsonl [--limit-groups N]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lichess_to_chains import convert


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("out")
    ap.add_argument("--min-depth", type=int, default=20)
    ap.add_argument("--limit-groups", type=int, default=0)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(a.parquet)
    total_groups = done_rows = done_chains = 0
    drop_tot = {}
    mode = "w"
    for rg in range(pf.num_row_groups):
        batch = pf.read_row_group(rg).to_pylist()
        rows = [{"fen": r["fen"], "line": r["line"], "depth": r["depth"],
                 "knodes": r["knodes"], "cp": r["cp"], "mate": r["mate"]}
                for r in batch]
        del batch
        out, dropped = convert(rows, a.min_depth)
        del rows
        for k, v in dropped.items():
            drop_tot[k] = drop_tot.get(k, 0) + v
        with open(a.out, mode) as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        mode = "a"
        total_groups += 1
        done_rows += pf.metadata.row_group(rg).num_rows
        done_chains += len(out)
        print(f"rg {rg+1}/{pf.num_row_groups}: rows={done_rows} chains={done_chains} dropped={dict(drop_tot)}", flush=True)
        if a.limit_groups and total_groups >= a.limit_groups:
            break
    print(f"DONE rows={done_rows} chains={done_chains} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
