#!/usr/bin/env python3
"""P3b chain selection (step 2): 200k sample preferring depth>=30.

Reads chain_quiet_all.tsv (gid, fen, phase, q0, label, depth), seeded shuffle
(seed 20260921), stable-partitions depth>=30 first, takes first 200k.
Writes candidates_chain_200k.tsv (gid, fen, phase, q0) for feats +
annotated_chain_200k.tsv (fen, label, phase) as the label file (chain cp
used DIRECTLY, zero annotation heat). Prints selection stats + depth
histogram + bucket balance + clip-boundary rate. Deterministic.
Usage: select_chain.py <quiet_all> <candidates_out> <annotated_out> [--n N]
"""
import random
import sys
from collections import Counter

SEED = 20260921


def main():
    quiet, cand_out, ann_out = sys.argv[1], sys.argv[2], sys.argv[3]
    n = 200000
    for i, a in enumerate(sys.argv[4:]):
        if a == "--n":
            n = int(sys.argv[5 + i])
    rows = []
    with open(quiet) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            g, fen, phase, q0, label, depth = line.split("\t")
            rows.append((int(g), fen, int(phase), int(q0), int(label), int(depth)))
    rng = random.Random(SEED)
    rng.shuffle(rows)
    rows.sort(key=lambda r: 0 if r[5] >= 30 else 1)  # stable: deep first
    sel = rows[:n]
    assert len(sel) == n, f"only {len(sel)} keepers, need {n}"
    with open(cand_out, "w") as fc, open(ann_out, "w") as fa:
        for g, fen, phase, q0, label, depth in sel:
            fc.write(f"{g}\t{fen}\t{phase}\t{q0}\n")
            # Tuner protocol is stm-relative throughout (q0/F are stm-relative;
            # pilot labels from annotate.py are stm-relative). Chain pool labels
            # are white-relative, so convert back here.
            stm = label if fen.split(" ")[1] == "w" else -label
            fa.write(f"{fen}\t{stm}\t{phase}\n")
    ds = [r[5] for r in sel]
    deep = sum(1 for d in ds if d >= 30)
    labs = [r[4] for r in sel]
    bound = sum(1 for l in labs if abs(l) == 1000)
    h = Counter((d // 10) * 10 for d in ds)
    b = Counter(r[0] for r in sel)
    tr = sum(c for g, c in b.items() if g < 85)
    print(f"select: n={n} deep>=30={deep} ({100.0 * deep / n:.1f}%) "
          f"depth_min/med/max={min(ds)}/{sorted(ds)[n // 2]}/{max(ds)}", flush=True)
    print("select: depth_hist(decade)=" + " ".join(f"{k}:{h[k]}" for k in sorted(h)),
          flush=True)
    print(f"select: label mean|cp|={sum(map(abs, labs)) / n:.1f} "
          f"clip_boundary={bound} ({100.0 * bound / n:.2f}%) "
          f"mean={sum(labs) / n:.1f}", flush=True)
    print(f"select: buckets train(gid<85)={tr} val={n - tr} "
          f"({100.0 * tr / n:.1f}/{100.0 * (n - tr) / n:.1f})", flush=True)


main()
