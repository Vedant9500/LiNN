#!/usr/bin/env python3
"""Game-disjoint train/val split (R10 — the 2c 91.5% mirror-leakage lesson).

Input:  policy rows of any width, TAG+G preserved verbatim to outputs.
Grouping: rows sharing `G=<id>` never split (mirror-aug rows carry their
source id, so mirrors stay together). Rows WITHOUT a game id (legacy
supervised files predate IDs) group by canonical FEN instead — the same
position never lands on both sides even without tags.
Canonical FEN = stm-oriented (mirror black-stm, like dataset.py) epd
(no clocks): catches transpositions AND mirror pairs with no G tag.
Same-game grouping is always ENFORCED (this is the 2c fix). Cross-game
same-FEN rows are only REPORTED (`fen_overlap`) by default: at league
scale shared book exits collide across games by design, and moving them
all to train would bias val late-game. Pass --strict-fen to move
colliding val rows to train (for small curated sets).

Usage: python3 split_games.py IN.txt TRAIN.txt VAL.txt [--val-frac=0.1] [--seed=12345] [--strict-fen]
"""
import os
import random
import sys

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import split_row


def canonical(fen_s):
    try:
        b = chess.Board(fen_s)
    except Exception:
        return "BAD:" + fen_s
    if b.turn == chess.BLACK:
        b = b.mirror()
    return b.epd()


def main():
    inp, trainp, valp = sys.argv[1], sys.argv[2], sys.argv[3]
    frac, seed, strict = 0.1, 12345, False
    for t in sys.argv[4:]:
        if t.startswith("--val-frac="):
            frac = float(t.split("=", 1)[1])
        elif t.startswith("--seed="):
            seed = int(t.split("=", 1)[1])
        elif t == "--strict-fen":
            strict = True
    groups = {}  # key -> list of raw lines
    order = []   # first-seen key order (deterministic pre-shuffle base)
    bad = n = 0
    with open(inp) as fh:
        for line in fh:
            if not line.strip():
                continue
            n += 1
            row = split_row(line)
            if row is None:
                bad += 1
                continue
            fen_s, _mv, _cp, _res, _tag, game = row
            key = f"G:{game}" if game else f"F:{canonical(fen_s)}"
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(line if line.endswith("\n") else line + "\n")
    keys = sorted(order)
    random.Random(seed).shuffle(keys)
    val_keys, val_rows = set(), 0
    for k in keys:
        if val_rows / max(1, n) >= frac:
            break
        val_keys.add(k)
        val_rows += len(groups[k])
    train_canon = set()
    for k, lines in groups.items():
        if k in val_keys:
            continue
        for ln in lines:
            r = split_row(ln)
            train_canon.add(canonical(r[0]))
    # Cross-split report (default) or enforcement (--strict-fen): count
    # val rows whose canonical position also appears in train.
    moved = overlap = 0
    train_lines, val_lines = [], []
    for k, lines in groups.items():
        if k not in val_keys:
            train_lines.extend(lines)
            continue
        keep, kick = [], []
        for ln in lines:
            (kick if canonical(split_row(ln)[0]) in train_canon else keep).append(ln)
        overlap += len(kick)
        if strict:
            moved += len(kick)
            train_lines.extend(kick)
            val_lines.extend(keep)
        else:
            val_lines.extend(lines)
    if not val_lines:
        # Degenerate (tiny input): keep the smallest group as val anyway so
        # the val set is never empty; disjointness still holds by grouping.
        k = min(keys, key=lambda k: len(groups[k]))
        val_lines = groups[k]
        val_keys = {k}
        train_lines = [ln for kk, ls in groups.items() if kk != k for ln in ls]
    with open(trainp, "w") as f:
        f.writelines(train_lines)
    with open(valp, "w") as f:
        f.writelines(val_lines)
    print(f"split_games {inp} -> train {len(train_lines)} / val {len(val_lines)} "
          f"(groups={len(groups)} val_groups={len(val_keys)} fen_overlap={overlap} "
          f"moved_to_train={moved} strict={strict} bad={bad} seed={seed})")


if __name__ == "__main__":
    main()
