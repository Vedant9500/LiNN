#!/usr/bin/env python3
"""Exact val metrics from score_with output (no linear approximation).

Usage: metrics_exact.py <outdir>   # reads tuned_params.txt, K.txt,
# val_fens.txt, val_sf.txt + expects score lines on stdin (one exact q per
# val fen, same order). Prints init==? no: tuned EXACT val sigma-MSE +
# clip-MAE, plus init baseline recomputed from candidates (q0) for the
# same val set: pass val q0 via val_q0.txt. Also prints phase-split
# clip-MAE (OP/MG/EG buckets from val_phase.txt) init vs tuned.
"""
import math
import sys

L10 = math.log(10)


def main():
    outdir = sys.argv[1]
    K = float(open(f"{outdir}/K.txt").read().strip())
    sf = [int(x) for x in open(f"{outdir}/val_sf.txt")]
    q0 = [int(x) for x in open(f"{outdir}/val_q0.txt")]
    qt = [int(line.strip()) for line in sys.stdin if line.strip()]
    assert len(qt) == len(sf), f"{len(qt)} vs {len(sf)}"

    def sig(q):
        return 1.0 / (1.0 + 10.0 ** (-K * q / 400.0))

    for name, qs in (("init ", q0), ("tuned", qt)):
        mse = sum((1.0 / (1.0 + 10.0 ** (-s / 400.0)) - sig(q)) ** 2
                  for s, q in zip(sf, qs)) / len(sf)
        mae = sum(abs(max(-1000, min(1000, q)) - s)
                  for s, q in zip(sf, qs)) / len(sf)
        print(f"EXACT val {name}: sigma-MSE={mse:.6f} clip-MAE={mae:.2f}cp",
              flush=True)

    # Phase-split clip-MAE: OP = phase 17-24, MG = 9-16, EG = 0-8.
    try:
        with open(f"{outdir}/val_phase.txt") as f:
            ph = [int(line.strip()) for line in f if line.strip()]
    except FileNotFoundError:
        ph = None
    if ph is not None and len(ph) == len(sf):
        for bname, lo, hi in (("EG", 0, 8), ("MG", 9, 16), ("OP", 17, 24)):
            idx = [i for i, p in enumerate(ph) if lo <= p <= hi]
            n = len(idx)
            if n == 0:
                print(f"EXACT phase {bname}: n=0", flush=True)
                continue
            mi = sum(abs(max(-1000, min(1000, q0[i])) - sf[i]) for i in idx) / n
            mt = sum(abs(max(-1000, min(1000, qt[i])) - sf[i]) for i in idx) / n
            print(f"EXACT phase {bname}[{lo}-{hi}]: n={n} "
                  f"init-MAE={mi:.2f}cp tuned-MAE={mt:.2f}cp "
                  f"delta={mt - mi:+.2f}cp", flush=True)
    else:
        print("EXACT phase split: no val_phase.txt, skipped", flush=True)


main()
