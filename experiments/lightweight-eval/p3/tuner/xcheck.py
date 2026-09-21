#!/usr/bin/env python3
"""P3b cross-check: chain labels vs fresh SF19@depth10 on a 5k sample.

Reads chain label file (fen, label_STM, phase) + SF19 re-annotation of the
same FENs (fen, sf_stm, phase, from annotate.py). Both are stm-relative, so
they compare directly; white-relative conversion (via FEN side-to-move) is
used only for the sign-agreement report. Prints agreement: n, sign-agree %,
bias mean(sf-chain), MAE, Pearson corr, P(|diff|<=25/50cp).
Informational: systematic bias is noted, never blocks.
Usage: xcheck.py <annotated_chain> <sf_reann> 
"""
import math
import sys


def main():
    chain_path, sf_path = sys.argv[1], sys.argv[2]
    chain = {}
    with open(chain_path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            fen, lab, phase = line.split("\t")
            stm = fen.split(" ")[1]
            labw = int(lab) if stm == "w" else -int(lab)
            chain[fen] = (int(lab), labw)
    pairs = []
    with open(sf_path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            fen, cp, phase = line.split("\t")
            if fen not in chain:
                continue
            lab_stm, labw = chain[fen]
            stm = fen.split(" ")[1]
            sfw = int(cp) if stm == "w" else -int(cp)
            pairs.append((lab_stm, int(cp), labw, sfw))
    n = len(pairs)
    assert n > 0
    agree = sum(1 for _, _, c, s in pairs if (c > 0) == (s > 0) or c == s == 0)
    diffs = [s - c for c, s, _, _ in pairs]
    bias = sum(diffs) / n
    mae = sum(map(abs, diffs)) / n
    mc = sum(c for c, _, _, _ in pairs) / n
    ms = sum(s for _, s, _, _ in pairs) / n
    cov = sum((c - mc) * (s - ms) for c, s, _, _ in pairs) / n
    vc = sum((c - mc) ** 2 for c, _, _, _ in pairs) / n
    vs = sum((s - ms) ** 2 for _, s, _, _ in pairs) / n
    corr = cov / math.sqrt(vc * vs)
    p25 = sum(1 for d in diffs if abs(d) <= 25) / n
    p50 = sum(1 for d in diffs if abs(d) <= 50) / n
    print(f"xcheck: n={n} sign_agree={100.0 * agree / n:.2f}% "
          f"bias(sf-chain)={bias:+.1f}cp MAE={mae:.1f}cp corr={corr:.4f} "
          f"P(<=25)={100.0 * p25:.1f}% P(<=50)={100.0 * p50:.1f}%", flush=True)


main()
