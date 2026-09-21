#!/usr/bin/env python3
"""Exact val metrics from score_with output (no linear approximation).

Usage: metrics_exact.py <outdir>   # reads tuned_params.txt, K.txt,
# val_fens.txt, val_sf.txt + expects score lines on stdin (one exact q per
# val fen, same order). Prints init==? no: tuned EXACT val sigma-MSE +
# clip-MAE, plus init baseline recomputed from candidates (q0) for the
# same val set: pass val q0 via val_q0.txt.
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


main()
