#!/usr/bin/env python3
"""Quiet-filter POLICY rows (champ recipe, moves preserved).

Input:  `FEN|MOVE|[CP|]RESULT[|TAG]` (joined elite or LTC quads).
Drops: rows with missing/non-numeric cp, |cp| > max, side-to-move in check,
illegal moves (re-verified — never trust a join). Keeps MOVE + TAG columns.
LTC rows pre-filtered at parse should pass ~100% (proves filter parity).

Usage: python3 filter_policy.py IN OUT [--cp-max 1500] [--workers 8]
"""
import sys
import chess
from multiprocessing import Pool

CP_MAX = 1500


def keep(line, cp_max):
    try:
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 5:
            fen_s, move_s, cp_s, res_s, tag = parts
        elif len(parts) == 4:
            try:
                float(parts[3])
                fen_s, move_s, cp_s, res_s = parts
                tag = ""
            except ValueError:
                return None
        else:
            return None
        cp = float(cp_s)
        if abs(cp) > cp_max:
            return None
        b = chess.Board(fen_s)
        if b.is_check():
            return None
        mv = chess.Move.from_uci(move_s)
        if mv not in b.legal_moves:
            return None
        float(res_s)
        return line if line.endswith("\n") else line + "\n"
    except Exception:
        return None


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    cp_max, workers = CP_MAX, 8
    for t in sys.argv[3:]:
        if t.startswith("--cp-max="):
            cp_max = int(t.split("=", 1)[1])
        elif t.startswith("--workers="):
            workers = int(t.split("=", 1)[1])
    with open(inp) as fh:
        lines = fh.readlines()
    total = len(lines)
    print(f"filter {total} rows cp_max={cp_max} x{workers} ...", flush=True)
    kept = dropped = 0
    with Pool(workers) as pool, open(outp, "w") as fout:
        CH = 100_000
        for off in range(0, total, CH):
            res = pool.starmap(keep, [(l, cp_max) for l in lines[off:off + CH]])
            for l in res:
                if l is None:
                    dropped += 1
                else:
                    fout.write(l)
                    kept += 1
            print(f"  [{min(off + CH, total)}/{total}] kept={kept} dropped={dropped}",
                  flush=True)
    print(f"filter {inp} -> {outp}: kept {kept}/{total} "
          f"({100*kept/max(1,total):.2f}%)", flush=True)


if __name__ == "__main__":
    main()
