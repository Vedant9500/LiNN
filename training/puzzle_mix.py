#!/usr/bin/env python3
"""Puzzle rows -> policy training lines (the 10% tactics pressure in every batch).

Output: `FEN|MOVE|1.0|puzzle` — MOVE is a solver move (side-to-move plays it),
RESULT is 1.0 stm-relative (the solver converts the tactic). The TAG keeps
game results pure: dataset.py sets wdl-weight 0 for TAG==puzzle, so puzzles
train the POLICY head only, never the WDL head (see docs/03: no shaping).

Inputs:
- Lichess puzzle DB CSV (header must contain FEN and Moves; Moves = space-sep
  UCI solution from the FEN, solver moves first). Solver plies (0,2,4...) are
  replayed with python-chess and each emitted with its own FEN.
- EPD with `bm` (e.g. /mnt/data/lily/tactics/wac.epd, UCI bm): one row per
  position (proof/demo path; 300 WAC rows exercise the full chain).

Mix ratio is a data-volume concern, enforced when concatenating at scale
(9:1 game:puzzle lines); this script only emits tagged rows.

Usage: python3 puzzle_mix.py IN OUT [--fmt auto|csv|epd] [--max N]
"""
import csv
import re
import sys

import chess

TAG = "puzzle"


def emit_solver_line(board, uci, out, stats):
    try:
        mv = chess.Move.from_uci(uci)
    except Exception:
        try:
            mv = board.parse_san(uci)
            uci = mv.uci()
        except Exception:
            stats["drop_bad"] += 1
            return False
    if mv not in board.legal_moves:
        stats["drop_illegal"] += 1
        return False
    out.write(f"{board.fen()} | {uci} | 1.0 | {TAG}\n")
    stats["kept"] += 1
    board.push(mv)
    return True


def run_csv(inp, out, max_n):
    stats = {"puzzles": 0, "kept": 0, "drop_bad": 0, "drop_illegal": 0}
    with open(inp, newline="") as fh:
        sniff = fh.read(4096)
        fh.seek(0)
        dialect = csv.Sniffer().sniff(sniff) if sniff else csv.excel
        rd = csv.DictReader(fh, dialect=dialect)
        assert "FEN" in rd.fieldnames and "Moves" in rd.fieldnames, rd.fieldnames
        for row in rd:
            if max_n > 0 and stats["puzzles"] >= max_n:
                break
            try:
                board = chess.Board(row["FEN"])
            except Exception:
                stats["drop_bad"] += 1
                continue
            stats["puzzles"] += 1
            for i, uci in enumerate(row["Moves"].split()):
                if i % 2 == 1:
                    try:
                        board.push_uci(uci)
                    except Exception:
                        stats["drop_bad"] += 1
                        break
                    continue
                if not emit_solver_line(board, uci, out, stats):
                    break
    return stats


def run_epd(inp, out, max_n):
    stats = {"puzzles": 0, "kept": 0, "drop_bad": 0, "drop_illegal": 0}
    bm_re = re.compile(r"\bbm\s+([^;]+);")
    with open(inp) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if max_n > 0 and stats["puzzles"] >= max_n:
                break
            m = bm_re.search(line)
            if not m:
                stats["drop_bad"] += 1
                continue
            first = m.group(1).split(",")[0].strip().split()[0]
            fen = line[: line.index(" bm ")].strip() if " bm " in line else None
            if fen is None:
                stats["drop_bad"] += 1
                continue
            try:
                board = chess.Board(fen)
            except Exception:
                stats["drop_bad"] += 1
                continue
            stats["puzzles"] += 1
            emit_solver_line(board, first, out, stats)
    return stats


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    fmt, max_n = "auto", 0
    for t in sys.argv[3:]:
        if t.startswith("--fmt="):
            fmt = t.split("=", 1)[1]
        elif t.startswith("--max="):
            max_n = int(t.split("=", 1)[1])
    if fmt == "auto":
        fmt = "epd" if inp.endswith(".epd") else "csv"
    with open(outp, "w") as out:
        stats = run_epd(inp, out, max_n) if fmt == "epd" else run_csv(inp, out, max_n)
    print(f"puzzle_mix {inp} -> {outp} [{fmt}]: {stats}")


if __name__ == "__main__":
    main()
