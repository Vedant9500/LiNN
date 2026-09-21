#!/usr/bin/env python3
"""P3b independent second pass: recompute held-out EXACT metrics from scratch.

Independent of tune.py's log: pure-stdlib reimplementation (no numpy),
reads only K.txt / val_sf.txt / val_q0.txt + exact tuned scores on stdin
(one per val fen, same order, from the score_with binary). Prints RESCORE
lines and asserts tuned beats init on val sigma-MSE (exit 1 otherwise).

Usage: rescore.py <outdir> < tuned_scores.txt
"""
import math
import sys


def main():
    outdir = sys.argv[1]
    K = float(open(f"{outdir}/K.txt").read().strip())
    sf = [int(x) for x in open(f"{outdir}/val_sf.txt")]
    q0 = [int(x) for x in open(f"{outdir}/val_q0.txt")]
    qt = [int(line.strip()) for line in sys.stdin if line.strip()]
    assert len(qt) == len(sf) == len(q0), f"{len(qt)} vs {len(sf)} vs {len(q0)}"
    n = len(sf)

    def sig(q):
        return 1.0 / (1.0 + math.pow(10.0, -K * q / 400.0))

    def target(s):
        return 1.0 / (1.0 + math.pow(10.0, -s / 400.0))

    out = {}
    for name, qs in (("init", q0), ("tuned", qt)):
        se = sum((target(s) - sig(q)) ** 2 for s, q in zip(sf, qs)) / n
        mae = sum(abs(max(-1000, min(1000, q)) - s) for s, q in zip(sf, qs)) / n
        out[name] = (se, mae)
        print(f"RESCORE val {name}: sigma-MSE={se:.6f} clip-MAE={mae:.2f}cp n={n}",
              flush=True)
    if not (out["tuned"][0] < out["init"][0]):
        print("RESCORE FAIL: tuned val sigma-MSE did not beat init", flush=True)
        sys.exit(1)
    print("RESCORE: PASS (tuned val sigma-MSE < init val sigma-MSE)", flush=True)


main()
