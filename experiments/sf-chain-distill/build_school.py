#!/usr/bin/env python3
"""School mix: skill-stratified finetune data for the four basics (isolated).

Classes (reservoirs, FEN-disjoint val by hash seed):
  mate   — mate-in-1/2/3, only-rank1-mates (mined). Teaches finishing.
  evade  — stm king in check (mined). Teaches king safety / evasion ranking.
  hang   — own piece hanging undefended (mined). Teaches exchange pricing.
  kqk    — synthetic KQK mates (SF depth 30). Teaches the simplest won ending.
  anchor — random rows (anti-forgetting).
Caps default: 60k/60k/60k/2k/100k. KQK is the slow part (SF queries).

Usage: python3 build_school.py /mnt/windows_d/lichess_data/lichS0.jsonl /mnt/windows_d/lichess_data/school
"""
import argparse
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from threat import threat_planes_stm


def fen_to_val(fen, val_frac, seed):
    h = hashlib.md5(f"{seed}:{fen}".encode()).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF) < val_frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chains")
    ap.add_argument("out_prefix")
    ap.add_argument("--mate-cap", type=int, default=60000)
    ap.add_argument("--evade-cap", type=int, default=60000)
    ap.add_argument("--hang-cap", type=int, default=60000)
    ap.add_argument("--kqk", type=int, default=2000)
    ap.add_argument("--anchor-cap", type=int, default=100000)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()
    import chess
    rng = random.Random(a.seed)
    pools = {c: ([], []) for c in ("mate", "evade", "hang", "anchor")}
    seen = {c: 0 for c in pools}
    dedup = set()
    caps = {"mate": a.mate_cap, "evade": a.evade_cap, "hang": a.hang_cap,
            "anchor": a.anchor_cap}
    with open(a.chains) as f:
        for line in f:
            r = json.loads(line)
            key = (r["fen"], r["depth"])
            if key in dedup:
                continue
            ms = r["moves"]
            m0 = ms[0].get("mate_stm")
            if m0 is not None and abs(m0) <= 3 and all(
                    m.get("mate_stm") != m0 for m in ms[1:3]):
                cls = "mate"
            else:
                try:
                    b = chess.Board(r["fen"])
                except Exception:
                    continue
                if b.is_check():
                    cls = "evade"
                elif threat_planes_stm(r["fen"])[4].sum() > 0:
                    cls = "hang"
                else:
                    cls = "anchor"
            dedup.add(key)
            seen[cls] += 1
            is_val = fen_to_val(r["fen"], a.val_frac, a.seed)
            pool = pools[cls][1 if is_val else 0]
            cap = caps[cls]
            cap = max(500, cap // 10) if is_val else cap
            denom = seen[cls] // 10 + 1 if is_val else seen[cls]
            if len(pool) < cap:
                pool.append(line)
            elif rng.random() < cap / denom:
                pool[rng.randrange(cap)] = line
            if all(len(pools[c][0]) >= caps[c] for c in ("mate", "evade", "hang", "anchor")):
                break
    print(f"seen: {seen}", flush=True)
    if a.kqk > 0:
        sys.path.insert(0, HERE)
        from gen_probes import gen_kqk
        krows = gen_kqk(a.kqk, random.Random(a.seed + 1))
        kpool, kval = [], []
        for line in krows:
            r = json.loads(line)
            (kval if fen_to_val(r["fen"], a.val_frac, a.seed) else kpool).append(line)
        pools["kqk"] = (kpool, kval)
        print(f"kqk: train={len(kpool)} val={len(kval)}", flush=True)
    ntr = nva = 0
    with open(a.out_prefix + ".train.jsonl", "w") as ft, \
         open(a.out_prefix + ".val.jsonl", "w") as fv:
        for cls, (tr, va) in pools.items():
            for line in tr:
                ft.write(line)
                ntr += 1
            for line in va:
                fv.write(line)
                nva += 1
            print(f"{cls}: train={len(tr)} val={len(va)}", flush=True)
    print(f"DONE train={ntr} val={nva}", flush=True)


if __name__ == "__main__":
    main()
