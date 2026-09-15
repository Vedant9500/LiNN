#!/usr/bin/env python3
"""Quiet-filter POLICY rows (champ recipe, moves preserved).

Input:  `FEN|MOVE|[CP|]RESULT[|TAG][|G=id]` (joined elite, LTC quads, or
league self-play rows). Drops: side-to-move in check, illegal moves
(re-verified — never trust a join). With cp present: also drops missing/
non-numeric cp and |cp| > max. League self-play rows carry no cp until the
R5 rescore — pass --allow-no-cp for those (cp checks skipped, TAG+G kept).
MOVE + TAG + G columns always survive (G keeps mirror/disjoint grouping).

Usage: python3 filter_policy.py IN OUT [--cp-max 1500] [--workers 8] [--allow-no-cp]
"""
import os
import sys
import chess
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import split_row

CP_MAX = 1500


def keep(line, cp_max, allow_no_cp):
    try:
        row = split_row(line)
        if row is None:
            return None
        fen_s, move_s, cp, res_s, _tag, _game = row
        if cp is None or cp != cp:  # missing cp
            if not allow_no_cp:
                return None
        elif abs(cp) > cp_max:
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
    cp_max, workers, allow_no_cp = CP_MAX, 8, False
    for t in sys.argv[3:]:
        if t.startswith("--cp-max="):
            cp_max = int(t.split("=", 1)[1])
        elif t.startswith("--workers="):
            workers = int(t.split("=", 1)[1])
        elif t == "--allow-no-cp":
            allow_no_cp = True
    with open(inp) as fh:
        lines = fh.readlines()
    total = len(lines)
    print(f"filter {total} rows cp_max={cp_max} x{workers} allow_no_cp={allow_no_cp} ...", flush=True)
    kept = dropped = 0
    with Pool(workers) as pool, open(outp, "w") as fout:
        CH = 100_000
        for off in range(0, total, CH):
            res = pool.starmap(keep, [(l, cp_max, allow_no_cp) for l in lines[off:off + CH]])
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
