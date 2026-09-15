#!/usr/bin/env python3
"""Build league opening books from lichess-org/chess-openings TSVs.

Source: https://github.com/lichess-org/chess-openings (a-e.tsv:
eco, name, pgn). Same family as the Kaggle all-chess-openings mirror.
Regenerate: python3 training/make_book.py /path/to/tsv-dir
(default: downloads a-e.tsv to /tmp/openings via curl).

Output (tab-separated, one line per opening):
  ECO \\t Name \\t u1 u2 ...
- legality-verified via python-chess (fail fast on bad input)
- deduped by resulting board_fen (transpositional dupes removed)
- length filter: 4-16 plies (drops 1-ply stubs + deep theory)
- book_lichess.txt: full set (~3150 lines)
- book_dragon_scotch.txt: Dragon/Scotch subset (exploiter E-suite)
"""
import csv
import os
import re
import subprocess
import sys

SRC = "https://raw.githubusercontent.com/lichess-org/chess-openings/master/{}.tsv"
FILES = ["a", "b", "c", "d", "e"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fetch(d):
    os.makedirs(d, exist_ok=True)
    for f in FILES:
        p = os.path.join(d, f + ".tsv")
        if not os.path.exists(p):
            subprocess.run(["curl", "-sL", "--max-time", "60", "-o", p,
                            SRC.format(f)], check=True)
    return [os.path.join(d, f + ".tsv") for f in FILES]


def main():
    import chess
    d = sys.argv[1] if len(sys.argv) > 1 else "/tmp/openings"
    seen, full, sub = set(), [], []
    for path in fetch(d):
        with open(path) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                sans = [t for t in re.split(r"\s+", row["pgn"])
                        if t and not re.fullmatch(r"\d+\.+", t)]
                if not 4 <= len(sans) <= 16:
                    continue
                try:
                    b = chess.Board()
                    u = []
                    for s in sans:
                        m = b.parse_san(s)
                        u.append(m.uci())
                        b.push(m)
                except ValueError:
                    print(f"SKIP illegal: {row['eco']} {row['name']}",
                          flush=True)
                    continue
                if b.board_fen() in seen:
                    continue
                seen.add(b.board_fen())
                line = f"{row['eco']}\t{row['name']}\t{' '.join(u)}\n"
                full.append(line)
                if re.search(r"dragon|scotch", row["name"], re.I):
                    sub.append(line)
    full.sort()
    sub.sort()
    with open(os.path.join(ROOT, "training", "book_lichess.txt"), "w") as f:
        f.writelines(full)
    with open(os.path.join(ROOT, "training",
                           "book_dragon_scotch.txt"), "w") as f:
        f.writelines(sub)
    print(f"book_lichess.txt: {len(full)} lines; "
          f"book_dragon_scotch.txt: {len(sub)} lines")


if __name__ == "__main__":
    main()
