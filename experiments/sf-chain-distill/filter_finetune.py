#!/usr/bin/env python3
"""Endgame/mate finetune split (isolated probe).

Problem: Lichess analysis of pure-policy games shows dominant middlegame but
collapsed endgames (missed mates, thrown wins). Root causes: (1) sub5m splits
stratify by DEPTH, not phase — endgames/mates drown; (2) mate value target
tanh(99600/800)~1.0 == +15 pawns, no urgency gradient (see --mate-value).

Builds a mate/endgame-heavy mix with a random anchor against forgetting:
  train: MATE_CAP mate rows + END_CAP <=8-piece non-mate rows + RAND_CAP other
  val: same mix via hash split (seed differs from sub5m seed 7 -> set 99),
  FEN-disjoint within this split. Overlap with sub5m-big val is possible but
  harmless (finetune eval is separate; final judgment stays H2H + WAC).

Usage: python3 filter_finetune.py /mnt/windows_d/lichess_data/lichS0.jsonl /mnt/windows_d/lichess_data/endfin
"""
import argparse
import hashlib
import json
import random


def fen_to_val(fen, val_frac, seed):
    h = hashlib.md5(f"{seed}:{fen}".encode()).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF) < val_frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out_prefix")
    ap.add_argument("--mate-cap", type=int, default=250000)
    ap.add_argument("--end-cap", type=int, default=250000)
    ap.add_argument("--rand-cap", type=int, default=200000)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=99)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    # reservoirs: (train pool, val pool) per class
    pools = {"mate": ([], []), "end": ([], []), "rand": ([], [])}
    seen = {"mate": 0, "end": 0, "rand": 0}
    dedup = {"mate": set(), "end": set(), "rand": set()}
    with open(a.inp) as f:
        for line in f:
            r = json.loads(line)
            m = any(x["mate_stm"] is not None for x in r["moves"])
            pieces = sum(1 for ch in r["fen"].split()[0] if ch.isalpha())
            cls = "mate" if m else ("end" if pieces <= 8 else "rand")
            key = (r["fen"], r["depth"])  # same FEN at other depths is a
            if key in dedup[cls]:         # different (FiLM) row — keep it
                continue
            dedup[cls].add(key)
            seen[cls] += 1
            is_val = fen_to_val(r["fen"], a.val_frac, a.seed)
            pool = pools[cls][1 if is_val else 0]
            cap = {"mate": a.mate_cap, "end": a.end_cap, "rand": a.rand_cap}[cls]
            cap = max(1000, cap // 10) if is_val else cap
            if len(pool) < cap:
                pool.append(line)
            elif rng.random() < cap / (seen[cls] // 10 + 1 if is_val else seen[cls]):
                pool[rng.randrange(cap)] = line
    print(f"seen: {seen} unique: { {k: len(v) for k, v in dedup.items()} }", flush=True)
    ntr = nva = 0
    with open(a.out_prefix + ".train.jsonl", "w") as ft, \
         open(a.out_prefix + ".val.jsonl", "w") as fv:
        for cls in ("mate", "end", "rand"):
            for line in pools[cls][0]:
                ft.write(line)
                ntr += 1
            for line in pools[cls][1]:
                fv.write(line)
                nva += 1
            print(f"{cls}: train={len(pools[cls][0])} val={len(pools[cls][1])}", flush=True)
    print(f"DONE train={ntr} val={nva}", flush=True)


if __name__ == "__main__":
    main()
