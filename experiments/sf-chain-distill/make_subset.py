#!/usr/bin/env python3
"""Stratified subset from shard chains files (crash-safe, low-RAM).

Problem: raw buckets are d20-heavy (77%); feed raw and the d20 head drowns
the rest. Fix: per-bucket caps + FEN-disjoint train/val split, streamed so
17.6M rows never sit in RAM.

Strat plan (default): d20 400k / d30 400k / d40 300k / d50 200k / d60 300k
= 1.6M train rows (+mirror in train_depth.py -> ~3.2M). Val: 10% per bucket.

Two passes: (1) reservoir-sample per bucket per file while collecting FENs;
(2) assign FENs to train/val (hash-based, deterministic, no FEN store), then
second stream writes train/val files. Hash split avoids holding 17.6M FENs.

Usage: python3 make_subset.py /mnt/games/lichess_data/lichS0.jsonl,/mnt/games/lichess_data/lichS1.jsonl out/sub2m --train-per-bucket 400000,400000,300000,200000,300000 --val-frac 0.1 --seed 7
"""
import argparse
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_depth import bucket_depth
from depth_nano import LICH_DEPTHS

BUCKETS = list(LICH_DEPTHS)


def bucket_of(depth):
    if depth >= BUCKETS[-1]:
        return BUCKETS[-1]
    return min(BUCKETS, key=lambda b: abs(b - depth))


def fen_to_val(fen, val_frac, seed):
    h = hashlib.md5(f"{seed}:{fen}".encode()).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF) < val_frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("out_prefix")
    ap.add_argument("--train-per-bucket", default="400000,400000,300000,200000,300000")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    caps = dict(zip(BUCKETS, [int(x) for x in a.train_per_bucket.split(",")]))
    print(f"caps: {caps} val_frac={a.val_frac}", flush=True)
    files = a.inputs.split(",")
    rng = random.Random(a.seed)
    # Pass 1: reservoir per bucket (train candidates) + count val pool.
    res = {b: [] for b in BUCKETS}
    seen = {b: 0 for b in BUCKETS}
    val_seen = {b: 0 for b in BUCKETS}
    for path in files:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                b = bucket_of(r["depth"])
                if fen_to_val(r["fen"], a.val_frac, a.seed):
                    val_seen[b] += 1
                    continue
                seen[b] += 1
                cap = caps[b] * 2  # oversample: dedup by FEN later
                if len(res[b]) < cap:
                    res[b].append(line)
                elif rng.random() < cap / seen[b]:
                    res[b][rng.randrange(cap)] = line
    print(f"pass1 seen: {seen} val_pool: {val_seen}", flush=True)
    # Dedup by FEN within bucket, trim to cap, then split val from pool.
    train_out = a.out_prefix + ".train.jsonl"
    val_out = a.out_prefix + ".val.jsonl"
    with open(train_out, "w") as ft, open(val_out, "w") as fv:
        ntr = nva = 0
        for b in BUCKETS:
            by_fen = {}
            for line in res[b]:
                r = json.loads(line)
                by_fen.setdefault(r["fen"], line)
            rows = list(by_fen.values())[:caps[b]]
            for line in rows:
                ft.write(line)
                ntr += 1
            print(f"bucket {b}: {len(by_fen)} unique -> {len(rows)} train", flush=True)
        # Pass 2: val sample (stream again, keep val-fens up to 10% of train cap)
        want = {b: max(1000, caps[b] // 10) for b in BUCKETS}
        got = {b: 0 for b in BUCKETS}
        val_fens = {b: set() for b in BUCKETS}
        for path in files:
            done = all(got[b] >= want[b] for b in BUCKETS)
            if done:
                break
            with open(path) as f:
                for line in f:
                    r = json.loads(line)
                    b = bucket_of(r["depth"])
                    if got[b] >= want[b] or r["fen"] in val_fens[b]:
                        continue
                    if not fen_to_val(r["fen"], a.val_frac, a.seed):
                        continue
                    val_fens[b].add(r["fen"])
                    fv.write(line)
                    got[b] += 1
                    nva += 1
        print(f"val: {got}", flush=True)
    print(f"DONE train={ntr} val={nva} -> {train_out} {val_out}", flush=True)


if __name__ == "__main__":
    main()
