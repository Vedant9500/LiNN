#!/usr/bin/env python3
"""P3b calibration: predicted-vs-actual deciles on held-out val (EXACT scores).

Reads K.txt / val_sf.txt / val_q0.txt + exact tuned scores on stdin.
Bins val positions into deciles by predicted sigma (separately for init q0
and tuned qt), reporting per-decile n, mean predicted R, mean actual R, gap.
Also prints ECE (n-weighted mean |gap|) for init vs tuned.

Usage: calibrate.py <outdir> < tuned_scores.txt
"""
import math
import sys


def main():
    outdir = sys.argv[1]
    K = float(open(f"{outdir}/K.txt").read().strip())
    sf = [int(x) for x in open(f"{outdir}/val_sf.txt")]
    q0 = [int(x) for x in open(f"{outdir}/val_q0.txt")]
    qt = [int(line.strip()) for line in sys.stdin if line.strip()]
    assert len(qt) == len(sf) == len(q0)
    n = len(sf)
    actual = [1.0 / (1.0 + math.pow(10.0, -s / 400.0)) for s in sf]

    def sig(q):
        return 1.0 / (1.0 + math.pow(10.0, -K * q / 400.0))

    for name, qs in (("init", q0), ("tuned", qt)):
        pred = [sig(q) for q in qs]
        order = sorted(range(n), key=lambda i: pred[i])
        ece_num, ece_den = 0.0, 0
        print(f"CALIB {name}: decile n mean_pred mean_actual gap", flush=True)
        for b in range(10):
            idx = order[b * n // 10:(b + 1) * n // 10]
            mp = sum(pred[i] for i in idx) / len(idx)
            ma = sum(actual[i] for i in idx) / len(idx)
            print(f"CALIB {name}: d{b} {len(idx)} {mp:.4f} {ma:.4f} {mp - ma:+.4f}",
                  flush=True)
            ece_num += len(idx) * abs(mp - ma)
            ece_den += len(idx)
        print(f"CALIB {name}: ECE={ece_num / ece_den:.4f}", flush=True)


main()
