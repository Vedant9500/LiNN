#!/usr/bin/env python3
"""Balance game rows to equal result thirds (champ posS-balance, moves kept).

Input:  policy rows (any width, parsed by dataset.split_row). Game rows
(TAG empty/game) group by RESULT (1.0/0.5/0.0); each class downsampled to
the minority size with a seeded RNG (reproducible). Puzzle rows
(TAG==puzzle) pass through UNTOUCHED in stable order (never downsample
the tactics pressure). Draw-heavy LTC shrinks most.

Usage: python3 balance_policy.py IN OUT [--seed 12345]
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import split_row


def cls_of(res_s):
    r = float(res_s)
    return "1.0" if r == 1.0 else ("0.0" if r == 0.0 else "0.5")


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    seed = 12345
    for t in sys.argv[3:]:
        if t.startswith("--seed="):
            seed = int(t.split("=", 1)[1])
    game, puz, bad = [], [], 0
    with open(inp) as fh:
        for line in fh:
            if not line.strip():
                continue
            row = split_row(line)
            if row is None:
                bad += 1
                continue
            _, _, _, res_s, tag, _game = row
            try:
                c = cls_of(res_s)
            except Exception:
                bad += 1
                continue
            (puz if tag == "puzzle" else game).append((c, line))
    rng = random.Random(seed)
    rng.shuffle(game)
    by = {"1.0": [], "0.5": [], "0.0": []}
    for c, line in game:
        by[c].append(line)
    before = {k: len(v) for k, v in by.items()}
    m = min(before.values())
    if m == 0:
        # A missing class would wipe the file — keep everything, loudly.
        print(f"balance WARNING: empty class {before}, keeping all rows unbalanced",
              flush=True)
        out = [l for _, l in game]
    else:
        out = [l for k in ("1.0", "0.5", "0.0") for l in by[k][:m]]
        rng.shuffle(out)
    with open(outp, "w") as fout:
        fout.writelines(out)
        fout.writelines(l for _, l in puz)
    print(f"balance {inp} -> {outp}: game {before} -> {len(out)} rows "
          f"puzzles={len(puz)} bad={bad}", flush=True)


if __name__ == "__main__":
    main()
